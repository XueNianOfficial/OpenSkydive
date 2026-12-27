"""Run and replay the paired asynchronous reader study. No external actions."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

from . import source_scene as scene
from .source_memory import HISTORY, MAX_AGE, MAX_GAP, Memory, Proposal
from .source_report import summarize

ARMS = ("hold", "fresh", "fast", "slow", "double", "reset", "linked")
LAG = 8
DEADLINE = 30


def infer(commands, callbacks, arm):
    """Feed chronological signals only. Keep every proposal, including errors."""
    if arm not in ARMS:
        raise ValueError("invalid arm")
    single = arm in ("fast", "slow")
    memory = Memory("fresh" if single else arm)
    outputs = []
    step = 0
    for i, event in enumerate(callbacks):
        while step < len(commands) and commands[step].at <= event.at:
            c = commands[step]
            memory.command(c.at, c.op, c.target)
            step += 1
        if single and arm != event.frame.channel:
            continue
        p = memory.observe(event.at, event.frame)
        if p is not None:
            outputs.append((i, p))
    return outputs


def score_first(layout, timing, condition, slot, callbacks, outputs):
    """Open the labels only after inference has returned the full stream."""
    start = timing.commands[4 + slot].at
    stop = timing.commands[5].at if slot == 0 else timing.end
    goal = timing.restored[slot]
    selected = [(i, p) for i, p in outputs if start <= callbacks[i].at < stop]
    if not selected:
        return {"first": "none", "dispatch": "none", "count": 0, "timely": False}
    i, p = selected[0]
    now = callbacks[i].at
    sent = now + LAG

    def correct(at):
        _, live = scene.state(layout, timing, condition, at)
        return p.target == goal and live.get(goal) == (p.x, p.y)

    issued = "cancel" if sent >= stop else ("right" if correct(sent) else "wrong")
    return {
        "count": len(selected),
        "row": i,
        "source": p.source,
        "capture_ms": p.start - start,
        "pre_command": p.start < start,
        "source_right": correct(p.start),
        "wrong_binding": p.target != goal,
        "first": "right" if correct(now) else "wrong",
        "first_ms": now - start,
        "dispatch": issued,
        "dispatch_ms": None if issued == "cancel" else sent - start,
        "timely": issued == "right" and sent - start < DEADLINE,
    }


def packet(event):
    f = event.frame
    return [
        event.at,
        f.source,
        f.start,
        f.channel,
        event.replay,
        [[h.target, h.x, h.y] for h in f.hits],
    ]


def decision(i: int, p: Proposal):
    return [i, p.target, p.x, p.y, p.source, p.start]


def run_episode(layout, timing, condition, link):
    events, rgb, dropped = scene.stream(layout, timing, condition, link)
    guesses = {arm: infer(timing.commands, events, arm) for arm in ARMS}
    windows = [
        {
            arm: score_first(layout, timing, condition, slot, events, outputs)
            for arm, outputs in guesses.items()
        }
        for slot in (0, 1)
    ]
    return {
        "split": layout.split,
        "index": layout.index,
        "link": link,
        "scene": condition,
        "rgb_sha256": rgb,
        "dropped": dropped,
        "callbacks": [packet(e) for e in events],
        "proposals": {
            arm: [decision(i, p) for i, p in rows] for arm, rows in guesses.items()
        },
        "windows": windows,
    }


def encode(data):
    return json.dumps(
        data, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def run():

    episodes, design = [], []
    for layout in scene.layouts():
        t = scene.clock(layout.index)
        design.append(
            {
                "split": layout.split,
                "index": layout.index,
                "seed": layout.seed,
                "centers": layout.centers,
                "end": t.end,
                "captures": t.captures,
                "commands": [[c.at, c.op, c.target] for c in t.commands],
                "restored": t.restored,
            }
        )
        for link in scene.LINKS:
            stable = None
            for condition in scene.SCENES:
                ep = run_episode(layout, t, condition, link)
                if condition == "steady":
                    stable = ep
                elif condition == scene.CONTROL:
                    for field in ("rgb_sha256", "callbacks", "proposals"):
                        if stable[field] != ep[field]:
                            raise ValueError(
                                f"indistinguishable histories differ in {field}"
                            )
                episodes.append(ep)
    return {
        "format": "openskydive.flow.source_study.v1",
        "bank_sha256": scene.BANK_SHA,
        "limits_ms": {
            "history": HISTORY,
            "age": MAX_AGE,
            "gap": MAX_GAP,
            "dispatch": LAG,
            "deadline": DEADLINE,
        },
        "arms": ARMS,
        "design": design,
        "episodes": episodes,
        "summary": summarize(episodes, ARMS),
    }


def check(path: Path, data: bytes):
    with gzip.open(path, "rb") as source:
        if source.read(len(data) + 1) != data:
            raise ValueError(
                "source study differs from the complete regenerated record"
            )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    paths = cli.add_mutually_exclusive_group(required=True)
    paths.add_argument("--output", type=Path)
    paths.add_argument("--verify", type=Path)
    args = cli.parse_args()
    report = run()
    data = encode(report)
    if args.output:
        with args.output.open("xb") as out:
            out.write(gzip.compress(data, compresslevel=9, mtime=0))
    check(args.verify or args.output, data)
    print("Uncompressed SHA-256", sha256(data).hexdigest())
    print(json.dumps(report["summary"]["primary"], indent=2))


if __name__ == "__main__":
    main()
