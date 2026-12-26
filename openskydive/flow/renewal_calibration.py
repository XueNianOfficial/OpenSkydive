"""CPU development comparison with known target, ideal visibility and no actions."""

import argparse
import json
from bisect import bisect_right
from collections import defaultdict
from math import expm1, sqrt
from pathlib import Path
from random import Random
from statistics import fmean, stdev
from typing import NamedTuple

from .renewal import Frame, RateProbe, disappearance_risk

AT = 360_000
LAG = 8_000
MEANS = (12_000, 48_000, 192_000)
GAPS = (7_000, 17_000, 31_000)
DELAYS = ((8_000, 12_000), (23_000, 35_000))
N = 512
PRIOR = RateProbe().distribution()


def world(seed, mean):
    """One stationary trajectory per (seed, speed), shared by all schedules."""
    marks = []
    for channel in range(4):
        rng = Random(f"dev-r1:{seed}:env:{channel}")
        t = 0.0
        events = []
        while t <= AT + LAG:
            events.append((t, int(rng.random() < 0.72)))
            t += rng.expovariate(1 / mean)
        marks.append(events)

    def at(t):
        if not 0 <= t <= AT + LAG:
            raise ValueError("time outside trajectory")
        return tuple(m[bisect_right(m, (t, 2)) - 1][1] for m in marks)

    return at


def schedule(seed, gap, delay):
    """Return (delivery, drawing) pairs. No access to marks or renewal rate."""
    rng = Random(f"dev-r1:{seed}:clock:{gap}")
    network = Random(f"dev-r1:{seed}:delay:{gap}")
    t = rng.randrange(gap)
    pairs = []
    while t <= AT:
        arrival = t + network.randint(*delay)
        if arrival <= AT:
            pairs.append((arrival, t))
        t += rng.randint(3 * gap // 4, 5 * gap // 4)
    return sorted(pairs)


def six_sources(seed, gap):
    """Secondary control added during development. Fix count and forecast age."""
    rng = Random(f"dev-r1:{seed}:six:{gap}")
    t = AT - 40_000
    pairs = [(t, t)]
    for _ in range(5):
        t -= rng.randint(3 * gap // 4, 5 * gap // 4)
        pairs.append((t, t))
    return pairs[::-1]


def forecast(frames, target, now=AT):
    actual, fixed = RateProbe(), RateProbe(fixed_gap=True)
    last = None
    for frame in frames:
        if frame.delivered > now:
            break
        accepted = actual.observe(frame)
        if fixed.observe(frame) != accepted:
            raise RuntimeError("unmatched observations")
        if accepted:
            last = frame
    if last is None or not last.visible[target]:
        return None
    return (
        last.drawn,
        actual.disappearance(target, now, LAG),
        fixed.disappearance(target, now, LAG),
    )


class Trial(NamedTuple):
    seed: int
    age: int
    actual: float
    fixed: float
    prior: float
    truth: float
    absent: int


def score(seed, mean, state, frames, target):
    result = forecast(frames, target)
    if result is None:
        return None
    drawn, actual, fixed = result
    age = AT + LAG - drawn
    # Only the scorer can see the environmental rate and the outcome.
    truth = -0.28 * expm1(-age / mean)
    return Trial(
        seed,
        age,
        actual,
        fixed,
        disappearance_risk(age, PRIOR),
        truth,
        1 - state(AT + LAG)[target],
    )


def trials(n):
    for seed in range(n):
        target = Random(f"dev-r1:{seed}:target").randrange(4)
        clocks = {(g, d): schedule(seed, g, d) for g in GAPS for d in DELAYS}
        for mean in MEANS:
            state = world(seed, mean)
            for (gap, delay), clock in clocks.items():
                full = [Frame(t, arr, state(t)) for arr, t in clock]
                missing = [f for f in full if f.drawn < AT - 60_000]
                for mode, frames in (("full", full), ("missing", missing)):
                    yield (
                        (mode, mean, gap, delay[0]),
                        score(seed, mean, state, frames, target),
                    )
            for gap in GAPS:
                frames = [Frame(t, arr, state(t)) for arr, t in six_sources(seed, gap)]
                yield ("six", mean, gap, 0), score(seed, mean, state, frames, target)


def difference(rows, n, field):
    """Paired difference, actual minus fixed. Cluster the ratio by seed."""
    clusters = [[] for _ in range(n)]
    for r in rows:
        y = getattr(r, field)
        clusters[r.seed].append((r.actual - y) ** 2 - (r.fixed - y) ** 2)
    mean = sum(map(sum, clusters)) / len(rows)
    residuals = [sum(c) - len(c) * mean for c in clusters]
    se = stdev(residuals) * sqrt(n) / len(rows)
    return round(mean, 9), round(1.96 * se, 9)


def metrics(rows):
    def brier(field):
        return round(fmean((getattr(r, field) - r.absent) ** 2 for r in rows), 9)

    return {
        "visible": len(rows),
        "absent": sum(r.absent for r in rows),
        "risk": round(fmean(r.actual for r in rows), 9),
        "actual_brier": brier("actual"),
        "fixed_brier": brier("fixed"),
        "prior_brier": brier("prior"),
        "expected_delta": round(
            fmean((r.actual - r.truth) ** 2 - (r.fixed - r.truth) ** 2 for r in rows), 9
        ),
    }


def report(n=N):
    cells = defaultdict(list)
    for key, row in trials(n):
        if row is not None:
            cells[key].append(row)
    if len(cells) != 45:
        raise ValueError("empty condition")
    groups = {}
    detail = []
    for key, rows in sorted(cells.items()):
        mode, mean, gap, delay = key
        detail.append(
            dict(
                mode=mode, mean_us=mean, gap_us=gap, min_delay_us=delay, **metrics(rows)
            )
        )
    for mode in ("full", "missing", "six", "full_over_30ms"):
        older = mode == "full_over_30ms"
        source = "full" if older else mode
        rows = [
            r
            for key, cell in cells.items()
            if key[0] == source
            for r in cell
            if not older or r.age > 30_000
        ]
        delta, width = difference(rows, n, "absent")
        groups[mode] = dict(**metrics(rows), sampled_delta=delta, half_width_95=width)
    return {"seeds": n, "groups": groups, "cells": detail}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--verify", type=Path)
    args = cli.parse_args()
    result = report()
    if args.verify:
        if json.loads(args.verify.read_text(encoding="utf8")) != result:
            raise SystemExit("renewal calibration mismatch")
    else:
        with args.output.open("x", encoding="utf8", newline="\n") as out:
            json.dump(result, out, indent=2)
            out.write("\n")
    print(json.dumps(result["groups"], indent=2))


if __name__ == "__main__":
    main()
