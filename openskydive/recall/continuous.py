"""Only Delta controls resumed clicks in these live multi-save Relay sessions."""

import argparse
import asyncio
import json
import random
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import cv2
import torch

from ..relay import APPS
from ..relay import OUT as RELAY
from ..relay.environment import desktop
from ..studio.capture import browser_feed
from . import COMMANDS, OUT, Session
from .browser import elapsed, execute
from .dense import ALPHABET, load_nets
from .receipt_probe import CONDITIONS, Models, Trace, save
from .verified import VerifiedMemory


def schedule(seed):
    """Each condition appears twice, once per initial role. Vary save targets."""
    rng = random.Random(seed)
    work, backup = rng.sample(APPS, 2)
    jobs = [(c, role) for c in CONDITIONS for role in range(2)]
    rng.shuffle(jobs)
    goals = [a for a in APPS if a not in (work, backup)]
    rng.shuffle(goals)
    return work, backup, list(zip(jobs, goals, strict=True))


async def episode(desk, grab, models, net, seed, mode):
    work, backup, jobs = schedule(seed)
    await desk.reset(seed, flipped=bool(seed % 2))
    trace = Trace(str(seed), grab, models.reader)
    journal = trace.row
    memory = VerifiedMemory(journal["run"], net, models.gate, trace.now)
    memory.submit(1)
    commands, rounds = [], []

    async def focus(app):
        desk.scene = replace(
            desk.scene,
            window=app,
            status="ready",
            note=desk.notes.get(app, ""),
            tick=desk.scene.tick + 1,
        )
        await desk.draw()
        return await trace.read()

    def command(seq, scores, event):
        start = perf_counter()
        logits = memory.command(scores, COMMANDS[event])
        proposal = int(logits.argmax())
        row = {
            "seq": seq,
            "event": event,
            "proposal": proposal,
            "ms": elapsed(start),
            "logits": logits.tolist(),
        }
        commands.append(row)
        return row

    async def query(event):
        start = perf_counter()
        seq, _, view = await trace.read()
        row = command(seq, view.scores, event)
        row["observe_policy_ms"] = elapsed(start)
        pos, opened = len(desk.log), len(desk.opens)
        row["steps"] = await execute(
            desk,
            grab,
            models.reader,
            row["proposal"],
            initial_view=view if mode == "reuse" else None,
        )
        row["observe_click_ms"] = elapsed(start)
        row["events"] = desk.log[pos:]
        row["opens"] = desk.opens[opened:]
        row["window"] = desk.scene.window
        return row

    for app, event in ((work, 1), (backup, 2), (work, 3)):
        seq, _, view = await focus(app)
        command(seq, view.scores, event)
    for ordinal, ((condition, role), goal) in enumerate(jobs):
        seq, _, view = await focus(goal)
        command(seq, view.scores, 5)
        command(seq, view.scores, 3 + role)
        ticket = memory.expect(memory.version, ordinal, goal)
        change = {}

        def revise(frame, scores, *, role=role, change=change):
            # Invalidate the pending write during WAIT. The save can still complete.
            at = trace.now()
            version = memory.version + 1
            journal["requests"][-1]["invalidated_at"] = at
            journal["requests"].append(
                {"version": version, "submitted_at": at, "invalidated_at": None}
            )
            memory.submit(version)
            command(frame, scores, 4 - role)
            change.update(seq=frame, at=at, processed=trace.now())

        fault = "delay" if condition == "supersede" else condition
        if fault != "clean":
            desk.faults["save"] = fault
        text = f"项目计划{ordinal:02d}完成"
        await save(
            desk,
            trace,
            models,
            goal,
            seq,
            text,
            on_first_wait=revise if condition == "supersede" else None,
        )
        await desk.settle()
        start = trace.now()
        decision = await memory.consume(ticket, journal)
        end = trace.now()
        duplicate = await memory.consume(ticket, journal)
        if decision == "committed":
            terminal = journal["actions"][-1]["checks"][-1]
            commands.append({"seq": terminal["seq"], "event": 1, "verified": True})
        selected = 1 - role if condition == "supersede" else role
        first = await query(6)
        second = await query(4 - selected)
        # Scorer only. A missed WAIT fails even if the resumed goal was correct.
        intact = desk.notes.get(goal) == text
        valid = intact and condition != "supersede"
        if valid:
            work = goal
        for i, row in enumerate((first, second)):
            row["expected"] = (work, backup)[selected ^ i]
        rounds.append(
            {
                "goal": goal,
                "condition": condition,
                "original_role": role,
                "revision": change,
                "intact": intact,
                "valid": valid,
                "decision": decision,
                "duplicate": duplicate,
                "start": start,
                "end": end,
                "queries": [first["seq"], second["seq"]],
            }
        )
    folder = OUT / report_name(mode) / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    for seq, rgb in enumerate(trace.images, start=1):
        if not cv2.imwrite(str(folder / f"{seq}.jpg"), rgb[:, :, ::-1]):
            raise OSError("could not save replay frame")
    return {"journal": journal, "commands": commands, "rounds": rounds}


def clicked(row):
    return (
        row["opens"] == [row["expected"]]
        and row["window"] == row["expected"]
        and bool(row["events"])
        and all(e["outcome"] == "applied" for e in row["events"])
    )


def revised(round_, action):
    change = round_["revision"]
    return bool(
        change
        and action["checks"]
        and not action.get("timed_out")
        and round_["intact"]
        and action["checks"][-1]["verdict"] == "accept"
        and action["checks"][0]["verdict"] == "wait"
        and action["checks"][0]["seq"] == change["seq"]
        and action["checks"][0]["at"]
        <= change["at"]
        <= change["processed"]
        < action["checks"][-1]["at"]
        and round_["decision"] == "obsolete"
    )


@torch.inference_mode()
def replay(run, nets):
    """Feed the captured trajectory and committed writes to the shadow policies."""
    scores = {v["seq"]: torch.tensor(v["scores"]) for v in run["journal"]["readings"]}
    results = {}
    for name, net in nets.items():
        s = Session(net, readonly_idle=True)
        correct = 0
        outputs = []
        for row in run["commands"]:
            logits = s.advance(scores[row["seq"]], COMMANDS[row["event"]])
            if name == "delta" and "logits" in row:
                torch.testing.assert_close(
                    logits, torch.tensor(row["logits"]), rtol=1e-5, atol=1e-5
                )
            if "expected" in row:
                symbol = ALPHABET[int(logits.argmax())]
                outputs.append(symbol)
                correct += int(symbol == row["expected"])
        results[name] = {"proposals": "".join(outputs), "correct": correct}
    return results


def check_save(r, action):
    checks = action["checks"]
    if not checks or action.get("timed_out"):
        return False
    key = r["condition"]
    if key == "supersede":
        return revised(r, action)
    if key in ("refuse", "corrupt"):
        return (
            not r["intact"]
            and checks[-1]["verdict"] == "retry"
            and r["decision"] == "not_accepted"
        )
    return (
        key in ("clean", "delay")
        and r["intact"]
        and r["decision"] == "committed"
        and checks[-1]["verdict"] == "accept"
        and (key != "delay" or checks[0]["verdict"] == "wait")
    )


def summarize(runs):
    queries = [c for t in runs for c in t["commands"] if "expected" in c]
    rounds = [r for t in runs for r in t["rounds"]]
    by_condition = {}
    complete = 0
    for t in runs:
        lookup = {c["seq"]: c for c in t["commands"] if "expected" in c}
        passed = True
        for r, a in zip(t["rounds"], t["journal"]["actions"], strict=True):
            key = r["condition"]
            b = by_condition.setdefault(
                key, {"count": 0, "committed": 0, "first": 0, "second": 0, "passed": 0}
            )
            b["count"] += 1
            b["committed"] += int(r["decision"] == "committed")
            first, second = [clicked(lookup[i]) for i in r["queries"]]
            b["first"] += int(first)
            b["second"] += int(second)
            ok = (
                first
                and second
                and (r["decision"] == "committed") == r["valid"]
                and r["duplicate"] == "obsolete"
                and check_save(r, a)
            )
            b["passed"] += int(ok)
            passed &= ok
        complete += int(passed)
    return {
        "sessions": len(runs),
        "complete": complete,
        "attempts": len(rounds),
        "duplicates_blocked": sum(r["duplicate"] == "obsolete" for r in rounds),
        "queries": len(queries),
        "clicks": sum(clicked(c) for c in queries),
        "mouse_clicks": sum(len(c["events"]) for c in queries),
        "page_clicks": sum(e["event"] == ">" for c in queries for e in c["events"]),
        "by_condition": by_condition,
        "proposals": {
            k: sum(t["shadow"][k]["correct"] for t in runs) for k in runs[0]["shadow"]
        },
    }


def report_name(mode):
    return "continuous" if mode == "pilot" else f"continuous-{mode}"


def modes(seed, paired):
    if not paired:
        return ("pilot",)
    return ("fresh", "reuse") if seed % 2 == 0 else ("reuse", "fresh")


async def run(folder, count, paired=False):
    if count < 1:
        raise ValueError("expected positive session count")
    models = Models(folder)
    meta, nets = load_nets()
    runs = {m: [] for m in modes(0, paired)}
    async with desktop() as (desk, cdp):
        grab = browser_feed(cdp).acquire
        for seed in range(141000, 141000 + count):
            for order, mode in enumerate(modes(seed, paired)):
                t = await episode(desk, grab, models, nets["delta"], seed, mode)
                t["order"] = order
                t["shadow"] = replay(t, nets)
                print(seed, mode, t["shadow"]["delta"]["correct"], flush=True)
                runs[mode].append(t)
    weights = {k: v for k, v in models.weights.items() if k != "policy"}
    weights.update({k: v["sha256"] for k, v in meta["variants"].items()})
    return {
        mode: {
            "mode": mode,
            "weights": weights,
            "summary": summarize(rows),
            "runs": rows,
        }
        for mode, rows in runs.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--relay", type=Path, default=RELAY)
    p.add_argument("--count", type=int, default=12)
    p.add_argument(
        "--paired", action="store_true", help="counterbalance recapture and reuse"
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    for mode, report in asyncio.run(run(args.relay, args.count, args.paired)).items():
        (OUT / f"{report_name(mode)}.json").write_text(
            json.dumps(report, allow_nan=False) + "\n", encoding="utf8"
        )
        print(mode, report["summary"])
