"""One-attempt CPU harness around existing actor/producer coroutine seams.

The virtual receiver owns its input/effect/render log. The actor sees RGB
and a command stub, not receiver identities or oracle metadata.
"""

import asyncio
import hashlib
from copy import deepcopy
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from ..online.actor import Actor
from ..paired.bridge import PublicationScheduledEyes
from ..paired.record import BrowserLatest, Journal, Passive, RecordedVision
from ..relay import APPS, BUTTONS
from ..relay.model import View
from .causal_dispatch_audit import digest
from .streams import Mode

COLORS = {"A": (230, 20, 30), "B": (20, 230, 30)}
PIXELS = {rgb: name for name, rgb in COLORS.items()}
COORDS = ((16, 16), (48, 16))
CLOCK = "single_process_perf_counter_relative_ms"


class VirtualBoard:
    """Private receiver: only RGB and the input interface leave this object."""

    def __init__(self, run, layout, clock):
        self.run = run
        self.clock = clock
        self.events = []
        self.slots = list(layout)
        self.display = None
        self.layout_id = self.layout(self.slots)

    def event(self, kind, **data):
        row = {"kind": kind, "at": self.clock(), **data}
        self.events.append(row)
        return row

    def layout(self, slots):
        self.slots = list(slots)
        self.layout_id = f"{self.run}/layout/{len(self.events)}"
        self.event("layout", id=self.layout_id, slots=self.slots.copy())
        return self.layout_id

    def swap(self):
        self.layout(self.slots[::-1])

    def sample(self, seq):
        # Opaque pixel-only encoding for a CPU reader stub. Foreground is a
        # separate visible pixel; no truth IDs or causal labels in the RGB.
        rgb = np.zeros((32, 64, 3), dtype=np.uint8)
        for i, target in enumerate(self.slots):
            rgb[:24, i * 32:(i+1)*32] = COLORS[target]
        if self.display is not None:
            rgb[30:, :4] = COLORS[self.display]
        self.event("sample", id=f"{self.run}/capture/{seq}", seq=seq,
                   layout=self.layout_id, display=self.display,
                   rgb=hashlib.sha256(rgb).hexdigest())
        return rgb

    def _effect(self, target, action, input_id, *, applied, acknowledge=True):
        effect_id = f"{self.run}/effect/{len(self.events)}"
        if applied:
            self.display = target
        self.event("effect", id=effect_id, input=input_id, action=action,
                   target=target, outcome="applied" if applied else "rejected")
        if applied and acknowledge:
            self.event("render", id=f"{self.run}/render/{len(self.events)}",
                       effect=effect_id, display=self.display)

    def receive(self, action, xy, phase):
        # This is the virtual receiver, not the time of command or return.
        slot = COORDS.index(tuple(xy))
        target = self.slots[slot]
        identity = f"{self.run}/input/{len(self.events)}"
        self.event("input", id=identity, action=action, xy=list(xy), slot=slot,
                   layout=self.layout_id, hit=target)
        self._effect(target, action, identity, applied=phase != "external_render",
                     acknowledge=phase != "missing_ack")
        if phase == "external_render":
            self._effect("A", None, None, applied=True)


class GatedCapture:
    def __init__(self, sample):
        self.sample = sample
        self.pending = asyncio.Queue()
        self.seq = 0

    async def acquire(self):
        gate = asyncio.Event()
        await self.pending.put(gate)
        await gate.wait()
        self.seq += 1
        return self.sample(self.seq)


class PixelsOnly:
    receipt = None

    def see(self, rgb):
        scores, cells = torch.zeros(29), torch.zeros(29, dtype=torch.long)
        for i, (x, y) in enumerate(COORDS):
            target = PIXELS.get(tuple(rgb[y, x]))
            if target is not None:
                scores[BUTTONS.index(target)] = 1
                cells[BUTTONS.index(target)] = i
        active = PIXELS.get(tuple(rgb[30, 0]))
        if active is not None:
            scores[len(BUTTONS) + APPS.index(active)] = 1
        return View(scores, cells)

    def judge(self, before, after, goal, kind):
        accepted = bool(after.scores[len(BUTTONS) + APPS.index(goal)] >= 0.5)
        return ("accept", [1., 0., 0.]) if accepted else ("retry", [0., 0., 1.])


class FixedCommand:
    def __call__(self, x, state):
        logits = torch.zeros((1, 1, len(APPS)+1))
        logits[0, 0, APPS.index("A")] = 1
        return logits, state


class GuardedTransport:
    def __init__(self, receive, action, phase):
        self.receive, self.action, self.phase = receive, action, phase
        self.entered, self.release = asyncio.Event(), asyncio.Event()

    async def __call__(self, kind, xy, valid, preview):
        early = self.phase == "early_guard_stop"
        permit = valid() if early else None
        self.entered.set()
        await self.release.wait()
        if not early:
            permit = valid()
        if permit:
            self.receive(self.action, xy, self.phase)


def frame_rows(journal, run):
    return [{"seq": f.seq, "start": journal.at(f.start), "end": journal.at(f.end),
             "id": f"{run}/capture/{f.seq}", "rgb": hashlib.sha256(f.rgb).hexdigest()}
            for f in journal.frames]


async def collect(item, layout, protocol_sha):
    run, phase = item["run"], item["phase"]
    j = Journal()
    board = VirtualBoard(run, layout, j.at)
    camera = GatedCapture(board.sample)
    source = BrowserLatest(camera.acquire, j)
    action_id = run + "/action/0"
    transport = GuardedTransport(board.receive, action_id, phase)
    models = SimpleNamespace(nets={"delta": FixedCommand(), "gate": None},
                             vision=SimpleNamespace(receipt=None))
    details = {"proposal": None, "guard": [], "accepted": None, "initial_read": None}
    errors = []
    tasks = []

    def task(coro):
        t = asyncio.create_task(coro)
        tasks.append(t)
        return t

    try:
        async with asyncio.timeout(8), source:
            eyes = PublicationScheduledEyes(Passive(source), RecordedVision(PixelsOnly(), j),
                Mode(name="naive_parallel", delta_gate=False, llm_pacing=False,
                     priority_vision=False, use_fast_planner=False, lookahead=False), journal=j)
            async with eyes:
                actor = Actor(run, eyes, transport, models)
                # First acquisition began before request. Do not pretend it
                # qualifies merely because it finishes after submission.
                pre = await camera.pending.get()
                owner = actor.submit("virtual_navigation")
                start = perf_counter()
                initial = task(eyes.get(start))
                pre.set()
                qualifying = await camera.pending.get()
                if phase == "crossing_capture":
                    board.swap()
                qualifying.set()
                obs = await initial
                details["initial_read"] = len(j.reads)-1
                command = actor.command(obs, 3, "virtual_navigation")
                if phase == "preissue_stop":
                    actor.submit("virtual_stop")
                if actor.eligible(owner, obs, "navigate"):
                    goal = APPS[command["proposal"]]
                    kind, xy = obs.view.locate(goal)
                    details["proposal"] = {"id": action_id, "at": j.at(), "version": owner,
                        "generation": obs.generation, "read": len(j.reads)-1,
                        "command": len(j.commands)-1, "goal": goal, "kind": kind, "xy": list(xy)}
                    # A capture is already waiting before transport; release
                    # it only after sent so verify must consume a later source.
                    stale = await camera.pending.get()
                    act, _ = actor.begin(owner, obs, kind, goal, list(xy))

                    def guard():
                        valid = owner == actor.version  # the actual query guard expression
                        details["guard"].append({"action": action_id, "at": j.at(), "owner": owner,
                            "current": actor.version, "result": valid})
                        return valid

                    async def send():
                        await actor.dispatch(kind, xy, guard, None)
                        return actor.stamp(act, "sent")

                    sending = task(send())
                    await transport.entered.wait()
                    if phase == "transport_swap":
                        board.swap()
                    if phase in ("late_guard_stop", "early_guard_stop"):
                        actor.submit("virtual_stop")
                    transport.release.set()
                    sent = await sending
                    if phase == "posteffect_stop":
                        actor.submit("virtual_stop")
                    verification = task(actor.verify(act, obs, sent))
                    stale.set()
                    fresh = await camera.pending.get()
                    fresh.set()
                    after = await verification
                    details["accepted"] = {"action": action_id, "read": len(j.reads)-1,
                        "seq": after.frame.seq, "generation": after.generation,
                        "version_at_return": actor.version, "verdict": act["checks"][-1]["verdict"],
                        "at": act["checks"][-1]["at"], "return_at": j.at()}
                    eyes.demand(owner, None)
    except Exception as exc:
        errors.append(type(exc).__name__)
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
    complete = not errors
    actor_log = {"run": run, "clock": CLOCK, "captures": frame_rows(j, run),
        **{k: deepcopy(getattr(j, k, [])) for k in ("requests", "commands", "attempts", "readings",
            "reads", "publications", "rejects", "actions", "boundaries", "demands", "effects")},
        "publication_audit": True, "publication_schema": getattr(j, "publication_schema", None),
        "publication_error": getattr(j, "publication_audit_error", None),
        "complete": complete, "end": j.at(), "errors": errors, **details}
    # The independent stream is frozen separately. The actor never sees this.
    board.event("complete", status="complete" if complete else "incomplete")
    oracle_log = {"run": run, "clock": CLOCK, "events": deepcopy(board.events)}
    return {"run": run, "protocol_sha256": protocol_sha, "actor": actor_log,
            "actor_sha256": digest(actor_log), "oracle": oracle_log, "oracle_sha256": digest(oracle_log)}


async def collect_batch():
    from .causal_live_audit import protocol, planned, PROTOCOL_SHA, SCHEMA

    p = protocol()
    rows = []
    for item in planned(p):
        # One attempt per frozen row. Errors are retained by collect().
        rows.append(await collect(item, p["layouts"][item["layout"]], PROTOCOL_SHA))
    return {"schema": SCHEMA, "protocol_sha256": PROTOCOL_SHA, "rows": rows}


def main():
    import argparse
    import gzip
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="new synthetic-only gzip output (never overwritten)")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists; preserve the original frozen run")
    rows = asyncio.run(collect_batch())
    raw = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode("utf-8")
    # No filesystem output occurs during measured coroutine execution.
    with args.output.open("xb") as file:
        file.write(gzip.compress(raw, compresslevel=9, mtime=0))
    print(f"planned/collected {len(rows['rows'])}; opaque virtual event archive only")


if __name__ == "__main__":
    main()
