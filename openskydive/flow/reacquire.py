"""Evaluate one post-abstention correction on frozen, synthetic servo scenes."""

import argparse
import gzip
import json
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from . import reacquire_timing
from .reacquire_control import CLICK_TICK, POLICY_NAMES, Recovery, Router, confirm
from .reacquire_expert import fit
from .servo import Trial, move, trials
from .servo_control import DECISIONS, DISPATCH, PERIOD, TRANSPORT, on_target
from .servo_pixels import HEIGHT, RADIUS, WIDTH, render

BASE = Path(__file__).resolve().parents[2] / "research/flow/servo.json.gz"
PRIOR = "e1a7f02c6ca059961c84188d709961f5791b88bef0fa65a8dd30f53627e78c31"
SEEDS = (6131, 6132, 6133)
FIRST = 6 * PERIOD + TRANSPORT + DISPATCH
CORRECTION = 7 * PERIOD + TRANSPORT + DISPATCH
SECOND = 9 * PERIOD + TRANSPORT + DISPATCH


def extend(trial: Trial):
    """Extend the world only. Future targets never enter the router."""
    a, b = trial.targets[6:8]
    targets = list(trial.targets)
    for step in range(1, 4):
        if b is None:
            targets.append(None)
            continue
        targets.append(
            tuple(
                min(bound - 1 - RADIUS, max(RADIUS, q + (q - p) * step))
                for p, q, bound in zip(a, b, (WIDTH, HEIGHT))
            )
        )
    yield replace(trial, targets=tuple(targets))
    if trial.scene == "turn":
        yield replace(trial, scene="late", targets=tuple(targets[:-1]) + (None,))
        yield replace(trial, scene="drift", targets=tuple(targets))


def prefix(trial, frozen):
    """Replay guard through its first click decision and check all commands."""
    agent = Recovery(trial.start)
    p = trial.start
    positions, sources = [], []
    for tick in DECISIONS:
        if tick not in trial.drops:
            agent.observe(tick, render(trial.targets[tick], p, "hotspot"))
        sources.append(agent.control.source)
        action = agent.control.decide(tick)
        if tick == 6:
            break
        # Odd frames are captured before movement and delivered after it.
        if tick + 1 not in trial.drops:
            image = render(trial.targets[tick + 1], p, "hotspot")
        p = move(trial, p, action, tick == 0)
        positions.append(list(p))
        if tick + 1 not in trial.drops:
            agent.observe(tick + 1, image)
    if (
        positions != frozen["positions"]
        or sources != frozen["sources"]
        or [list(d) for _, d in agent.control.commands] != frozen["moves"]
        or action is not frozen["click"]
    ):
        raise ValueError("guard prefix changed")
    # Never retry a click. Even a later ground-truth failure cannot reopen it.
    if action:
        return p, None
    agent.observe(7, render(trial.targets[7], p, "hotspot"))
    return p, agent.request()


def score(position, target, clicked, stamp):
    return {
        "position": position,
        "click_ms": stamp if clicked else None,
        "outcome": ("hit" if on_target(position, target) else "miss")
        if clicked
        else "abstain",
    }


def evaluate(trial, position, request, route, name):
    delta, invoked = route(name, *request)
    # Frame 8 is captured at 128 ms, before the retry lands at 132.
    before = render(trial.targets[8], position, "hotspot")
    actuator = (
        replace(trial, gain=200 - trial.gain) if trial.scene == "drift" else trial
    )
    after = move(actuator, position, delta, False)
    clicked = confirm(before, render(trial.targets[9], after, "hotspot"))
    return {
        "command": delta,
        "move_ms": CORRECTION,
        "invoked": invoked,
        **score(after, trial.targets[CLICK_TICK], clicked, SECOND),
    }


def experiment():
    raw = BASE.read_bytes()
    if sha256(raw).hexdigest() != PRIOR or (FIRST, CORRECTION, SECOND) != (
        116,
        132,
        164,
    ):
        raise ValueError("wrong servo archive or schedule")
    original = json.loads(gzip.decompress(raw))["cases"]
    routers = [Router(fit(seed)) for seed in SEEDS]
    cases, items = [], []
    for index, (base, old) in enumerate(zip(trials(), original, strict=True)):
        for trial in extend(base):
            guard = old["runs"]["guard"]
            p, request = prefix(trial, guard)
            result = score(p, trial.targets[7], guard["click"], FIRST)
            if result["outcome"] != guard["outcome"]:
                raise ValueError("frozen score changed")
            case = {
                "index": index,
                "scene": trial.scene,
                "guard": result,
                "request": request,
            }
            if request is not None:
                items.append(request)
                case["runs"] = [
                    {
                        name: evaluate(trial, p, request, route, name)
                        for name in POLICY_NAMES
                    }
                    for route in routers
                ]
            cases.append(case)
    return (
        {
            "schema": 1,
            "prefix": PRIOR,
            "seeds": SEEDS,
            "parameters": routers[0].expert.parameters,
            "cases": cases,
        },
        items,
        routers[0],
    )


def summarize(data):
    for i, seed in enumerate(data["seeds"]):
        print(seed, "hits/misses", "guard", *POLICY_NAMES)
        for scene in dict.fromkeys(c["scene"] for c in data["cases"]):
            group = [c for c in data["cases"] if c["scene"] == scene]
            cells = []
            for name in ("guard", *POLICY_NAMES):
                counts = Counter()
                for c in group:
                    row = (
                        c["guard"]
                        if name == "guard" or not c["request"]
                        else c["runs"][i][name]
                    )
                    counts[row["outcome"]] += 1
                cells.append(f"{counts['hit']}/{counts['miss']}")
            print(scene, *cells)


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def save(path, data):
    with path.open("xb") as f:
        f.write(gzip.compress(encode(data), mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify", type=Path)
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--measure", type=Path)
    timing.add_argument("--report", type=Path)
    parser.add_argument(
        "--matched",
        action="store_true",
        help="Time each distinct input against compute-then-mask",
    )
    args = parser.parse_args()
    if args.matched and not (args.measure or args.report):
        parser.error("--matched requires --measure or --report")
    data, items, route = experiment()
    if args.verify:
        if gzip.decompress(args.verify.read_bytes()) != encode(data):
            raise SystemExit("retry mismatch")
        print("Matched all prefixes, routed actions and outcomes")
    else:
        save(args.output, data)
    summarize(data)
    arms = reacquire_timing.ARMS
    if args.matched:
        items = list(dict.fromkeys(items))
        arms = reacquire_timing.MATCHED
    if args.measure:
        times = reacquire_timing.measure(items, route, arms=arms)
        save(args.measure, times)
    if args.report:
        times = json.loads(gzip.decompress(args.report.read_bytes()))
    if args.measure or args.report:
        print(reacquire_timing.report(items, route, times, arms=arms))


if __name__ == "__main__":
    main()
