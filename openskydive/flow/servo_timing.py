"""Paired CPU replay on identical, pre-rendered observations."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from .servo import experiment
from .servo_control import DECISIONS, POLICIES, Controller
from .servo_pixels import render

ARMS = ("guard", "local")
ROUNDS = 4


def inputs(case):
    baseline = case["runs"]["guard"]
    if any(
        baseline[k] != case["runs"]["local"][k] for k in ("positions", "moves", "click")
    ):
        raise ValueError("paired timing requires identical trajectories")
    # Capture indices 0/1, 2/3, 4/5, 6 see zero, one, two, three moves.
    positions = [case["start"], *baseline["positions"]]
    return [
        (
            tick,
            None
            if tick in case["drops"]
            else render(case["targets"][tick], positions[tick // 2], "hotspot"),
        )
        for tick in range(7)
    ]


def replay(case, frames, name):
    model = Controller(case["start"], POLICIES[name])
    expected = case["runs"][name]
    elapsed = []
    for tick, image in frames:
        decision = tick in DECISIONS
        if image is None and not decision:
            continue
        t0 = perf_counter_ns()
        if image is not None:
            model.observe(tick, image)
        if decision:
            action = model.decide(tick)
        elapsed.append(perf_counter_ns() - t0)
        if decision:
            wanted = expected["click"] if tick == 6 else expected["moves"][tick // 2]
            if action != wanted:
                raise ValueError("timed path differs from original")
    return elapsed


def order(index, iteration):
    return ARMS if (index + iteration) % 2 == 0 else ARMS[::-1]


def measure(cases):
    cache = [inputs(c) for c in cases]
    samples = []
    for iteration in range(-1, ROUNDS):
        for index, case in enumerate(cases):
            times = [
                replay(case, cache[index], name) for name in order(index, iteration)
            ]
            if iteration >= 0:
                samples.append(times)
    return {"schema": 1, "ns": samples}


def report(cases, data):
    # Validate the sample layout. A fresh measurement will have other times.
    if (
        set(data) != {"schema", "ns"}
        or data["schema"] != 1
        or len(data["ns"]) != len(cases) * ROUNDS
    ):
        raise ValueError("invalid timing archive")
    totals = []
    for iteration in range(ROUNDS):
        events = {name: [] for name in ARMS}
        differences = []
        for index, case in enumerate(cases):
            times = data["ns"][iteration * len(cases) + index]
            names = order(index, iteration)
            pair = dict(zip(names, times, strict=True))
            n = sum(t not in case["drops"] or t in DECISIONS for t in range(7))
            for name, values in pair.items():
                if len(values) != n or not all(
                    type(x) is int and x > 0 for x in values
                ):
                    raise ValueError("invalid sample")
                events[name].extend(values)
            differences.append(sum(pair["local"]) - sum(pair["guard"]))
        for name, values in events.items():
            p95 = sorted(values)[(95 * len(values) - 1) // 100]
            print(
                iteration,
                name,
                len(values),
                "p50/p95 us",
                median(values) / 1000,
                p95 / 1000,
            )
        totals.extend(differences)
        print("paired median episode difference us", median(differences) / 1000)
    print(
        "overall paired median us",
        median(totals) / 1000,
        "local faster",
        sum(t < 0 for t in totals),
        "/",
        len(totals),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--report", type=Path)
    args = parser.parse_args()
    cases = experiment()["cases"]
    if args.output:
        data = measure(cases)
        report(cases, data)
        with args.output.open("xb") as f:
            f.write(
                gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
            )
    else:
        report(cases, json.loads(gzip.decompress(args.report.read_bytes())))


if __name__ == "__main__":
    main()
