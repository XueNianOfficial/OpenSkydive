"""Verify memory writes on isolated Edge saves and replay independent paired journals."""

import argparse
import asyncio
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import cv2
import torch
from torch import nn

from ..relay import APPS, CLASSES
from ..relay import OUT as RELAY
from ..relay.environment import desktop
from ..relay.model import Effect, View, Vision
from ..relay.receipt import Receipt
from ..studio.capture import browser_feed
from . import COMMANDS, OUT, Session, load_reader, observe
from .browser import execute
from .evaluate import models
from .train import digest
from .verified import VerifiedMemory

CONDITIONS = ("clean", "corrupt", "refuse", "delay", "supersede")


def load_policy():
    _, nets = models()
    gate = nn.Linear(CLASSES - 1, 2)
    gate.load_state_dict(
        torch.load(OUT / "gate.pt", map_location="cpu", weights_only=True)
    )
    return nets["hybrid"], gate.eval()


class Models:
    judge = Vision.judge

    def __init__(self, folder):
        observer = folder / "observer.pt"
        receipt = folder / "receipt.pt"
        meta = json.loads((OUT / "train.json").read_text(encoding="utf8"))
        if digest(observer) != meta["reader"]:
            raise ValueError("different Relay reader")
        self.reader = load_reader(observer)
        self.effect = Effect()
        self.effect.load_state_dict(
            torch.load(observer, map_location="cpu", weights_only=True)["effect"]
        )
        self.effect.eval()
        self.receipt = Receipt()
        self.receipt.load_state_dict(
            torch.load(receipt, map_location="cpu", weights_only=True)
        )
        self.receipt.eval()
        self.net, self.gate = load_policy()
        self.weights = {
            "reader": meta["reader"],
            "receipt": digest(receipt),
            "policy": meta["variants"]["hybrid"]["sha256"],
            "gate": digest(OUT / "gate.pt"),
        }


class Trace:
    """On-demand observations in the paired journal's millisecond clock."""

    def __init__(self, run, grab, reader, *, legacy=False):
        self.legacy = legacy
        self.images = []
        self.origin = perf_counter()
        self.grab = grab
        self.reader = reader
        self.row = {
            "run": run,
            "requests": [{"version": 1, "submitted_at": 0, "invalidated_at": None}],
            "readings": [],
            "reads": [],
            "captures": [],
            "actions": [],
            "receipts": [],
            "boundaries": [],
        }

    def now(self):
        return round((perf_counter() - self.origin) * 1000, 6)

    async def read(self, boundary=0, previous=0):
        start = self.now()
        rgb = await self.grab()
        end = self.now()
        scores, cells = (
            observe(self.reader, rgb)
            if self.legacy
            else await asyncio.to_thread(observe, self.reader, rgb)
        )
        if not self.legacy:
            self.images.append(rgb)
        seq = len(self.row["captures"]) + 1
        self.row["captures"].append({"seq": seq, "start": start, "end": end})
        self.row["readings"].append(
            {
                "seq": seq,
                "source": seq,
                "generation": 0,
                "source_start": start,
                "reason": "normal",
                "scores": scores.tolist(),
                "start": end,
                "end": self.now(),
            }
        )
        self.row["reads"].append(
            {
                "seq": seq,
                "source": seq,
                "generation": 0,
                "min_seq": previous,
                "after": boundary,
                "boundary": boundary,
                "start": start,
                "end": self.now(),
            }
        )
        return seq, rgb, View(scores, cells)

    def mark(self, action, phase):
        action[phase] = self.now()
        self.row["boundaries"].append(
            {
                "version": action["version"],
                "phase": phase,
                "at": action[phase],
                "generation": 0,
            }
        )


async def save(desk, trace, models, goal, seq, value, *, on_first_wait=None):
    version = trace.row["requests"][-1]["version"]
    action = {
        "seq": seq,
        "version": version,
        "goal": goal,
        "kind": "save",
        "checks": [],
    }
    trace.row["actions"].append(action)
    trace.mark(action, "issue")

    async def preview():
        nonlocal draft
        draft = await trace.read(trace.now())
        action.update(draft_seq=draft[0], draft_at=trace.now())

    draft = None
    await desk.dispatch("save", value, lambda: True, preview)
    trace.mark(action, "sent")
    previous, before, view = draft
    deadline = action["sent"] + 1200
    current = view
    while True:
        if trace.legacy:
            if len(action["checks"]) >= 8:
                break
            seq, after, current = await trace.read(action["sent"], previous)
        else:
            remaining = (deadline - trace.now()) / 1000
            if remaining <= 0:
                action["timed_out"] = True
                break
            try:
                async with asyncio.timeout(remaining):
                    seq, after, current = await trace.read(action["sent"], previous)
            except TimeoutError:
                action["timed_out"] = True
                break
        verdict, raw = models.judge(view, current, goal, "save")
        check = {"seq": seq, "verdict": verdict, "raw": raw}
        if verdict == "accept":
            start = trace.now()
            mismatch = models.receipt.changed(before, after)
            trace.row["receipts"].append(
                {"start": start, "end": trace.now(), "mismatch": mismatch}
            )
            check["mismatch"] = mismatch
            if mismatch >= 0.5:
                check["verdict"] = "retry"
        check["at"] = trace.now()
        action["checks"].append(check)
        if not trace.legacy and check["at"] > deadline:
            action["timed_out"] = True
            break
        if verdict != "wait":
            break
        if on_first_wait is not None:
            on_first_wait(seq, current.scores)
            on_first_wait = None
        previous = seq
    return current.scores if action["checks"] else None


async def trial(desk, grab, models, seed, condition, legacy):
    work, backup, new, neutral = random.Random(seed).sample(APPS, 4)
    faults = (
        [("save", condition)] if condition in ("corrupt", "delay", "refuse") else []
    )
    await desk.reset(seed, flipped=bool(seed % 2), faults=faults)
    trace = Trace(f"{seed}-{condition}", grab, models.reader, legacy=legacy)
    memory = VerifiedMemory(trace.row["run"], models.net, models.gate, trace.now)
    memory.submit(1)
    baseline = Session(models.net, readonly_idle=True, save_gate=models.gate)

    async def show(window):
        desk.scene = replace(
            desk.scene, window=window, status="ready", note="", tick=desk.scene.tick + 1
        )
        await desk.draw()
        return await trace.read()

    for app, cmd in ((work, 1), (backup, 2), (neutral, 3), (neutral, 5)):
        _, _, view = await show(app)
        baseline.advance(view.scores, COMMANDS[cmd])
        memory.command(view.scores, COMMANDS[cmd])
    seq, _, _ = await show(new)
    ticket = memory.expect(1, 0, new)
    text = f"项目计划{seed % 100:02d}完成"
    scores = await save(desk, trace, models, new, seq, text)
    await desk.settle()
    if condition == "supersede":
        now = trace.now()
        trace.row["requests"][0]["invalidated_at"] = now
        trace.row["requests"].append(
            {"version": 2, "submitted_at": now, "invalidated_at": None}
        )
        memory.submit(2)
    # Re-deliver exactly the same terminal observation. Compare changes to memory.
    if scores is not None:
        baseline.advance(scores, "")
    decision = await memory.consume(ticket, trace.row)
    if scores is not None:
        baseline.advance(scores, "")
    duplicate = await memory.consume(ticket, trace.row)
    expected = new if desk.notes.get(new) == text and condition != "supersede" else work
    result = {
        "trace": trace.row,
        "condition": condition,
        "expected": expected,
        "decision": decision,
        "duplicate": duplicate,
        "intact": desk.notes.get(new) == text,
        "arms": {},
    }
    await desk.reset(seed, flipped=bool(seed % 2))
    _, _, view = await show(neutral)
    for arm, session in (("visual", baseline), ("verified", memory.session)):
        logits = session.advance(view.scores, COMMANDS[6])
        proposal = logits.argmax().item()
        await desk.reset(seed, flipped=bool(seed % 2))
        desk.scene = replace(desk.scene, window=neutral, tick=1)
        await desk.draw()
        steps = await execute(desk, grab, models.reader, proposal)
        result["arms"][arm] = {
            "proposal": proposal,
            "logits": logits.tolist(),
            "steps": steps,
            "events": desk.log,
            "correct": desk.opens == [expected]
            and desk.scene.window == expected
            and all(e["outcome"] == "applied" for e in desk.log),
        }
    if not legacy:
        folder = OUT / "receipts" / trace.row["run"]
        folder.mkdir(parents=True, exist_ok=True)
        for seq, rgb in enumerate(trace.images, start=1):
            if not cv2.imwrite(str(folder / f"{seq}.jpg"), rgb[:, :, ::-1]):
                raise OSError("could not save replay frame")
    return result


async def probe(folder, count, legacy):
    if count < 1:
        raise ValueError("count must be positive")
    net = Models(folder)
    trials = []
    async with desktop() as (desk, cdp):
        grab = browser_feed(cdp).acquire
        for seed in range(122000, 122000 + count):
            conditions = list(CONDITIONS)
            random.Random(seed).shuffle(conditions)
            for condition in conditions:
                row = await trial(desk, grab, net, seed, condition, legacy)
                trials.append(row)
                print(
                    seed,
                    condition,
                    row["decision"],
                    [a["correct"] for a in row["arms"].values()],
                    flush=True,
                )
    summary = {}
    for condition in CONDITIONS:
        subset = [t for t in trials if t["condition"] == condition]
        summary[condition] = {
            arm: sum(t["arms"][arm]["correct"] for t in subset)
            for arm in ("visual", "verified")
        }
        summary[condition]["decisions"] = dict(Counter(t["decision"] for t in subset))
    print(summary)
    return {
        "per_condition": count,
        "limit": "8 reads" if legacy else "1200 ms",
        "summary": summary,
        "weights": net.weights,
        "trials": trials,
    }


def _folder_rows(folder, rounds):
    for path in sorted(folder.glob("r*-c*-*.json")):
        if rounds is not None and path.name.split("-")[0] not in {
            f"r{x:02d}" for x in rounds
        }:
            continue
        if path.name.endswith(".error.json"):
            raise ValueError("incomplete paired run")
        yield json.loads(path.read_text(encoding="utf8"))


async def audit(folder, rounds=None):
    return await audit_rows(_folder_rows(folder, rounds), rounds)


async def audit_rows(rows, rounds=None):
    """Consume journals one at a time. Only aggregate counts leave the auditor."""
    net, gate = load_policy()
    counts = Counter()
    decisions = Counter()
    groups = {}
    seen = set()
    waits = duplicates = 0
    for row in rows:
        key = (row["round"], row["case"], row["mode"])
        if key in seen:
            raise ValueError("duplicate paired run")
        seen.add(key)
        group = groups.setdefault(f"{key[0]}-{key[2]}", Counter())
        group["files"] += 1
        # Only offline evaluation sees simulator labels, after the commit decision.
        if len(row["actions"]) != len(row["received"]):
            raise ValueError("unaligned simulator receipts")
        clock = [0.0]
        memory = VerifiedMemory(row["run"], net, gate, lambda clock=clock: clock[0])
        for i, act in enumerate(row["actions"]):
            if act["kind"] != "save":
                continue
            if memory.version != act["version"]:
                memory.submit(act["version"])
            ticket = memory.expect(act["version"], i, act["goal"])
            clock[0] = act["checks"][-1]["at"] if act["checks"] else act["sent"]
            decision = await memory.consume(ticket, row)
            decisions[decision] += 1
            waits += sum(c["verdict"] == "wait" for c in act["checks"])
            actual = row["received"][i]
            if actual["event"] != "save" or actual["window"] != act["goal"]:
                raise ValueError("save event mismatch")
            truth = "truncated" if actual.get("truncated") else actual["outcome"]
            result = "written" if decision == "committed" else "blocked"
            counts[f"{truth}_{result}"] += 1
            group[result] += 1
            if await memory.consume(ticket, row) != "obsolete":
                raise RuntimeError("repeated terminal check was consumed twice")
            duplicates += 1
    if not seen:
        raise ValueError("no paired journals")
    if rounds is not None:
        expected = {
            (r, c, m)
            for r in rounds
            for c in range(28)
            for m in ("serial", "parallel", "paced", "priority")
        }
        if seen != expected:
            raise ValueError("missing or extra paired journals")
    print(len(seen), counts, decisions)
    return {
        "files": len(seen),
        "decisions": dict(decisions),
        "outcomes": dict(counts),
        "groups": groups,
        "wait_checks": waits,
        "duplicates_blocked": duplicates,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--relay", type=Path, default=RELAY)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--paired", type=Path)
    p.add_argument(
        "--rounds",
        nargs="+",
        type=int,
        help="Require each selected round to contain 28 cases x 4 modes",
    )
    p.add_argument(
        "--legacy-eight",
        action="store_true",
        help="Replay the original eight-read limit",
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.paired:
        result = asyncio.run(audit(args.paired, args.rounds))
        name = "paired-receipts"
    else:
        result = asyncio.run(probe(args.relay, args.count, args.legacy_eight))
        name = "receipt-eight" if args.legacy_eight else "receipt-probe"
    (OUT / f"{name}.json").write_text(
        json.dumps(result, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
