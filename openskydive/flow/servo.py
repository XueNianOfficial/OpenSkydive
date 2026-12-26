"""Paired synthetic relative-movement episodes. No GUI or input APIs."""

import argparse
import gzip
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random

from .servo_control import (
    CLICK_FRAME,
    DECISIONS,
    DISPATCH,
    PERIOD,
    POLICIES,
    TRANSPORT,
    Controller,
    Policy,
    clip,
    on_target,
)
from .servo_pixels import HEIGHT, WIDTH, Point, render


@dataclass(frozen=True)
class Trial:
    scene: str
    start: Point
    gain: int
    nudge: Point
    targets: tuple[Point | None, ...]
    drops: tuple[int, ...] = ()


def path(x, y, dx, dy, turn):
    offsets = (min(t, 2 * turn - t) for t in range(8))
    return tuple((x + dx * k, y + dy * k) for k in offsets)


def trials(seed=5191, pairs=96):
    rng = Random(seed)
    for i in range(pairs):
        start = (rng.randrange(WIDTH), rng.randrange(HEIGHT))
        x, y = rng.randint(27, 68), rng.randint(24, 39)
        gain = rng.choice((75, 85, 115, 125))
        nudge = (rng.randint(-6, 6), rng.randint(-6, 6))
        dx = rng.choice((-3, -2, -1, 1, 2, 3))
        dy = rng.randint(-1, 1)
        if i % 2:
            dx, dy = dy, dx

        still = ((x, y),) * 8
        line = path(x, y, dx, dy, 7)
        yield Trial("exact", start, 100, (0, 0), still)
        yield Trial("static", start, gain, nudge, still)
        yield Trial("motion", start, gain, nudge, line)
        yield Trial("turn", start, gain, nudge, path(x, y, dx, dy, 4))
        # Last available frame is 5, before the last movement. Half of the
        # streams turn after that frame, the other half continue straight.
        yield Trial(
            "drop",
            start,
            gain,
            nudge,
            path(x, y, dx, dy, 5) if (i // 2) % 2 else line,
            (3, 4, 6),
        )
        yield Trial("vanish", start, gain, nudge, line[:-1] + (None,))


def move(trial: Trial, position: Point, delta: Point, first: bool) -> Point:
    dx, dy = delta
    nx, ny = trial.nudge if first else (0, 0)
    return clip(
        position[0] + round(dx * trial.gain / 100) + nx,
        position[1] + round(dy * trial.gain / 100) + ny,
    )


def simulate(trial: Trial, policy: Policy):
    """Interleave captures and effects. Each odd capture precedes the move.

    At a fixed 12 ms delivery lag and 8 ms dispatch lag, e.g. the 16 ms
    frame shows the old pointer even though it arrives at 28 ms.
    """
    if not 0 <= TRANSPORT < PERIOD < TRANSPORT + DISPATCH < 2 * PERIOD:
        raise ValueError("event order incompatible with fixed schedule")
    controller = Controller(trial.start, policy)
    pointer = trial.start
    moves, positions, sources = [], [], []
    # The odd frame is rendered before actuation, and consumed after.
    for tick in DECISIONS:
        if tick not in trial.drops:
            controller.observe(tick, render(trial.targets[tick], pointer, policy.mode))
        sources.append(controller.source)
        action = controller.decide(tick)
        if tick == DECISIONS[-1]:
            break
        odd = tick + 1
        frame = (
            None
            if odd in trial.drops
            else render(trial.targets[odd], pointer, policy.mode)
        )
        moves.append(action)
        pointer = move(trial, pointer, action, tick == 0)
        positions.append(pointer)
        if frame is not None:
            controller.observe(odd, frame)

    hit = on_target(pointer, trial.targets[CLICK_FRAME])
    return {
        "moves": moves,
        "positions": positions,
        "sources": sources,
        "click": action,
        "outcome": ("hit" if hit else "miss") if action else "abstain",
        "landed": hit,
        "full": controller.full,
        "crops": controller.crops,
    }


def experiment(pairs=96):
    cases = []
    for trial in trials(pairs=pairs):
        runs = {name: simulate(trial, policy) for name, policy in POLICIES.items()}
        cases.append({**asdict(trial), "runs": runs})
    return {
        "schema": 1,
        "period_ms": PERIOD,
        "transport_ms": TRANSPORT,
        "dispatch_ms": DISPATCH,
        "decisions": DECISIONS,
        "cases": cases,
    }


def summary(data):
    for scene in dict.fromkeys(c["scene"] for c in data["cases"]):
        cases = [c for c in data["cases"] if c["scene"] == scene]
        print(scene, "hit miss abstain landed full crops")
        for name in POLICIES:
            rows = [c["runs"][name] for c in cases]
            print(
                name,
                *(
                    sum(r["outcome"] == v for r in rows)
                    for v in ("hit", "miss", "abstain")
                ),
                *(sum(r[v] for r in rows) for v in ("landed", "full", "crops")),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--output", type=Path)
    options.add_argument("--verify", type=Path)
    args = parser.parse_args()
    data = experiment()
    payload = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    if args.verify:
        if gzip.decompress(args.verify.read_bytes()) != payload:
            raise SystemExit("servo replay mismatch")
        print("Matched all decisions and scores")
    else:
        with args.output.open("xb") as f:
            f.write(gzip.compress(payload, mtime=0))
    summary(data)


if __name__ == "__main__":
    main()
