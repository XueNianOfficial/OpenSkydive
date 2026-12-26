"""Simulated cancellation windows over the frozen second-click proposals."""

import argparse
import gzip
import json
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .cancel_gate import Pending
from .reacquire import BASE, PRIOR, encode, extend, save
from .servo import trials
from .servo_control import on_target
from .servo_pixels import (
    HEIGHT,
    RADIUS,
    WIDTH,
    Point,
    read_pointer,
    read_target,
    render,
)

RETRY = BASE.with_name("reacquire.json.gz")
DIGEST = "6c54f34d3d5f0486e462289864a5f7ee24752eef7dff4990dec876bba84ad1ac"
SCENES = (
    "stable",
    "vanish",
    "shift",
    "hidden",
    "blur",
    "drop",
    "stop",
    "switch",
    "tie",
    "rebound",
)
MODES = ("sealed", "input", "live", "fresh", "wait", "forecast")
LAGS = (2, 4, 6, 12)
TAILS = (0, 2, 4, 8)
REVISED = {"stop": 159_000, "switch": 163_000, "tie": 164_000}
PROPOSED = 156_000
FRAME = 160_000
NORMAL = 164_000
TIMEOUT = 172_000
NEXT = 176_000
CANCELED = {"revision": "R", "visual": "V", "unconfirmed": "U"}


@dataclass(frozen=True)
class Proposal:
    index: int
    pointer: Point
    previous: Point
    current: Point
    following: Point


def proposals():
    """Select by scenario before any counterfactual changes. Exclude no rows."""
    raw = RETRY.read_bytes()
    if (
        sha256(raw).hexdigest() != DIGEST
        or sha256(BASE.read_bytes()).hexdigest() != PRIOR
    ):
        raise ValueError("unrecognized retry or servo archive")
    cases = json.loads(gzip.decompress(raw))["cases"]
    selected = [c for c in cases if c["scene"] == "turn"]
    base = [(i, t) for i, t in enumerate(trials()) if t.scene == "turn"]
    result = []
    for (i, trial), case in zip(base, selected, strict=True):
        row = case["runs"][0]["analytic"]
        if case["index"] != i or row["move_ms"] != 132 or row["click_ms"] != 164:
            raise ValueError("expected all frozen correction proposals")
        t = next(extend(trial)).targets
        following = tuple(
            min(limit - 1 - RADIUS, max(RADIUS, b + 4 * (b - a)))
            for a, b, limit in zip(t[6], t[7], (WIDTH, HEIGHT))
        )
        result.append(Proposal(i, tuple(row["position"]), t[9], t[10], following))
    if len(result) != 96:
        raise ValueError("incomplete proposal group")
    return result


def world(p: Proposal, scene: str, at: int) -> Point | None:
    """Environment for synthetic captures and final scoring only."""
    if at < FRAME:
        raise ValueError("outside continuation")
    if (
        scene in ("vanish", "drop", "tie")
        or (scene == "hidden" and at >= 162_000)
        or (scene == "rebound" and at < 162_000)
    ):
        return None
    x, y = p.current if at < NEXT else p.following
    if scene == "shift":
        x += 12 if p.current[0] < 48 else -12
    return x, y


@dataclass(frozen=True)
class Evidence:
    previous: Point | None
    current: Point | None
    pointer: Point | None

    def valid(self, forecast: bool) -> bool:
        if self.current is None or self.pointer is None:
            return False
        aim = self.current
        if forecast:
            if self.previous is None:
                return False
            aim = tuple(2 * b - a for a, b in zip(self.previous, self.current))
        return on_target(self.pointer, aim)


def capture(p, scene):
    if scene == "drop":
        return None
    previous = render(p.previous, p.pointer, "hotspot")
    # Blur is an observation-only erasure. Rebound really is absent at capture.
    target = None if scene == "blur" else world(p, scene, FRAME)
    current = render(target, p.pointer, "hotspot")
    return Evidence(
        read_target(previous), read_target(current), read_pointer(current, "hotspot")
    )


def schedule(mode, lag, tail, delivered):
    """All times in microseconds except lag and tail, specified in ms."""
    if (
        mode not in MODES
        or type(lag) is not int
        or lag not in LAGS
        or type(tail) is not int
        or tail not in TAILS
        or type(delivered) is not bool
    ):
        raise ValueError("unknown condition")
    earliest = NORMAL - 1000 * tail
    arrival = FRAME + 1000 * lag if delivered else None
    if mode in ("wait", "forecast"):
        # Wait only for the next arrival or timeout. No content or label
        # participates in choosing how long the action remains cancellable.
        ready = min(TIMEOUT, arrival) if arrival is not None else TIMEOUT
        cutoff = max(earliest, ready)
    else:
        cutoff = earliest
    return arrival, cutoff, cutoff + 1000 * tail


def decide(mode, clock, evidence, revision):
    """Only observations and command changes available through cutoff can vote."""
    arrival, cutoff, due = clock
    gate = Pending(
        epoch=1,
        proposed=PROPOSED,
        source=144_000,
        cutoff=cutoff,
        mode="fresh" if mode in ("wait", "forecast") else mode,
    )
    events = []
    if revision is not None and revision <= cutoff:
        events.append((revision, "command"))
    if arrival is not None and arrival <= cutoff and mode not in ("sealed", "input"):
        events.append((arrival, "frame"))
    for when, kind in sorted(events):
        if kind == "command":
            gate.revise(when, 2)
        else:
            gate.observe(
                when, FRAME, evidence.valid(mode == "forecast" and due >= NEXT)
            )
    return gate.finish()


def score(p, scene, decision, due):
    if decision != "dispatch":
        return CANCELED[decision]
    if scene in REVISED and REVISED[scene] <= due:
        return "S"
    return "H" if on_target(p.pointer, world(p, scene, due)) else "M"


def experiment():
    rows = proposals()
    groups = {}
    for scene in SCENES:
        evidence = [capture(p, scene) for p in rows]
        received = {e is not None for e in evidence}
        if len(received) != 1:
            raise ValueError("a shared clock requires identical delivery masks")
        delivered = received.pop()
        for lag in LAGS:
            for tail in TAILS:
                for mode in MODES:
                    clock = schedule(mode, lag, tail, delivered)
                    decisions = [
                        decide(mode, clock, e, REVISED.get(scene)) for e in evidence
                    ]
                    codes = "".join(
                        score(p, scene, d, clock[2])
                        for p, d in zip(rows, decisions, strict=True)
                    )
                    groups[f"{scene}/{lag}/{tail}/{mode}"] = {
                        "clock": clock,
                        "outcomes": codes,
                    }
    return {
        "schema": 1,
        "retry": DIGEST,
        "indices": [p.index for p in rows],
        "groups": groups,
    }


def summary(data):
    print("scene mode hit miss stale revision visual unconfirmed")
    for scene in SCENES:
        for mode in MODES:
            counts = Counter()
            for lag in LAGS:
                for tail in TAILS:
                    counts.update(
                        data["groups"][f"{scene}/{lag}/{tail}/{mode}"]["outcomes"]
                    )
            print(scene, mode, *(counts[k] for k in "HMSRVU"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", type=Path)
    group.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = experiment()
    if args.verify:
        if gzip.decompress(args.verify.read_bytes()) != encode(data):
            raise SystemExit("cancellation replay mismatch")
        print("Matched all clocks and outcomes")
    else:
        save(args.output, data)
    summary(data)


if __name__ == "__main__":
    main()
