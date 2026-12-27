"""CPU-only paired veto study with transient changes and delayed arrivals."""

import argparse
import gzip
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from .instant_veto_design import SCENES, design
from .instant_veto_report import summarize
from .source_memory import TARGETS, Frame
from .source_scene import Callback, read, render
from .source_status import inspect_newer
from .source_status_scene import enabled
from .source_study import DEADLINE, LAG, check, encode, infer

PROTOCOL = "969b79d5c9965d6ce47b7e8ad98e2a393370138b"


def world(case, scene, at):
    """Produce rendered tiles and separately the dispatch scoring key."""
    if scene not in SCENES or type(at) is not int or not 0 <= at < case.timing.end:
        raise ValueError("invalid scene or clock")
    t = case.timing
    live = dict(zip(TARGETS, case.layout.centers, strict=True))
    tiles = {key: (key, point, True) for key, point in live.items()}
    if at >= t.commands[4].at:
        slot = int(at >= t.commands[5].at)
        goal = t.restored[slot]
        onset, duration = case.effects[slot]
        delta = at - t.commands[4 + slot].at - onset
        permanent = scene in ("move", "disable", "hide", "twin")
        changed = delta >= 0 and (permanent or delta < duration)
        if scene == "absent" or (changed and scene in ("hide", "return")):
            del live[goal], tiles[goal]
        elif changed and scene in ("move", "bounce"):
            live[goal] = case.spare
            tiles[goal] = (goal, case.spare, True)
        elif changed and scene in ("disable", "blink", "twin"):
            if scene != "twin":
                tiles[goal] = (goal, live[goal], False)
            del live[goal]
    return tuple(tiles.values()), live


def observe(case, scene):
    """Factor identical synthetic images within one scene only."""
    cache = {}
    samples = []
    for start, _, _ in case.timing.captures:
        tiles, _ = world(case, scene, start)
        if tiles not in cache:
            rgb = render(tiles)
            cache[tiles] = (
                sha256(rgb).hexdigest(),
                enabled(rgb, read(rgb, "fast")),
                read(rgb, "slow"),
            )
        samples.append(cache[tiles])
    return samples


def arrivals(timing, samples, loss):
    """Keep source IDs intact even when a whole capture was lost."""
    if type(loss) is not int or loss not in (0, 1):
        raise ValueError("expected loss of zero or one source")
    rows, dropped = [], set()
    captures = timing.captures
    if len(samples) != len(captures):
        raise ValueError("incomplete observation sequence")
    if loss:
        for cmd in timing.commands[4:]:
            dropped.add(next(j for j, c in enumerate(captures) if c[0] >= cmd.at))
    for j, (s, fast, slow) in enumerate(captures):
        if j in dropped:
            continue
        _, quick, full = samples[j]
        if s + fast < timing.end:
            rows.append(Callback(s + fast, Frame(j, s, "fast", quick)))
        if slow is not None and s + slow < timing.end:
            rows.append(Callback(s + slow, Frame(j, s, "slow", full)))
    return sorted(rows, key=lambda e: (e.at, e.frame.source, e.frame.channel))


def decide(commands, end, events):
    """No scene, intervention, restored label or emulator state enters this step."""
    outputs = infer(commands, events, "fast")
    windows = []
    for begin, stop in ((commands[4].at, commands[5].at), (commands[5].at, end)):
        pick = next(((i, p) for i, p in outputs if begin <= events[i].at < stop), None)
        if pick is None:
            windows.append(None)
            continue
        i, p = pick
        deadline = events[i].at + LAG
        decision = (
            "preempt"
            if deadline >= stop
            else inspect_newer(events, i, p, deadline)
        )
        windows.append((i, events[i].at, p, decision))
    return windows


def score(case, scene, slot, pick):
    """Score a single locked proposal for both arms, including abstentions."""
    if pick is None:
        return {"instant": "none", "veto": "none", "first": "none"}
    index, arrival, p, check_result = pick
    origin = case.timing.commands[slot + 4].at
    dispatch = arrival + LAG
    goal = case.timing.restored[slot]

    def correct(at):
        _, allowed = world(case, scene, at)
        return p.target == goal and (p.x, p.y) == allowed.get(goal)

    if check_result == "preempt":
        actual = "preempt"
    else:
        actual = "right" if correct(dispatch) else "wrong"
    return {
        "row": index,
        "source": p.source,
        "hit": [p.target, p.x, p.y],
        "capture_ms": p.start - origin,
        "source_right": correct(p.start),
        "first_ms": arrival - origin,
        "first": "right" if correct(arrival) else "wrong",
        "scheduled_ms": dispatch - origin,
        "followup": check_result,
        "instant": actual,
        "veto": "blocked" if check_result == "conflict" else actual,
    }


def run():
    plans, episodes = [], []
    for case in design():
        plan = asdict(case)
        plan["images"] = {}
        plan["readings"] = {}
        steady = {}
        for scene in SCENES:
            samples = observe(case, scene)
            plan["images"][scene] = [digest for digest, _, _ in samples]
            for digest, fast, slow in samples:
                plan["readings"][digest] = [
                    [[h.target, h.x, h.y] for h in hits] for hits in (fast, slow)
                ]
            for loss in (0, 1):
                events = arrivals(case.timing, samples, loss)
                picks = decide(case.timing.commands, case.timing.end, events)
                if scene == "steady":
                    steady[loss] = samples, picks
                if scene == "twin" and steady[loss] != (samples, picks):
                    raise ValueError("hidden twin changed evidence or decisions")
                episodes.append(
                    {
                        "cadence": case.layout.split,
                        "index": case.layout.index,
                        "scene": scene,
                        "loss": loss,
                        "windows": [
                            score(case, scene, slot, p) for slot, p in enumerate(picks)
                        ],
                    }
                )
        plans.append(plan)
    return {
        "format": "openskydive.flow.instant_veto.v1",
        "protocol": PROTOCOL,
        "queue_ms": LAG,
        "deadline_ms": DEADLINE,
        "design": plans,
        "episodes": episodes,
        "summary": summarize(episodes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group(required=True)
    paths.add_argument("--output", type=Path)
    paths.add_argument("--verify", type=Path)
    args = parser.parse_args()
    report = run()
    payload = encode(report)
    if args.output:
        with args.output.open("xb") as f:
            f.write(gzip.compress(payload, compresslevel=9, mtime=0))
    check(args.verify or args.output, payload)
    print(sha256(payload).hexdigest())
    print(json.dumps(report["summary"]["checks"], indent=2))
    print("pass", report["summary"]["passed"])


if __name__ == "__main__":
    main()
