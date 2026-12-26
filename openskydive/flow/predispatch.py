"""Combine three synthetic counterfactuals with phase and occlusion controls."""

import argparse
import gzip
import json
from pathlib import Path

from . import cancel
from . import predispatch_epoch as epoch
from . import predispatch_inflight as flight
from . import predispatch_pixels as pixels
from .reacquire import encode, save
from .servo_pixels import render


def phase_sweep():
    """For a 2 ms read and no terminal delay, jitter the second source by 1 us."""
    groups = {}
    rows = cancel.proposals()
    for scene in ("stable", "hidden"):
        for channel in ("hotspot", "overlay"):
            for offset in (-1, 0, 1):
                at = pixels.PROBE + offset
                for tie in (False, True):
                    codes = []
                    for p in rows:
                        stream = [
                            pixels.Sample(
                                t,
                                t,
                                t,
                                render(cancel.world(p, scene, t), p.pointer, channel),
                            )
                            for t in (cancel.FRAME, at)
                        ]
                        decision, _, _ = pixels.decide(
                            stream, 2, 0, inclusive=tie, channel=channel
                        )
                        codes.append(cancel.score(p, scene, decision, cancel.NORMAL))
                    order = "read_first" if tie else "send_first"
                    groups[f"{scene}/{channel}/{at}/{order}"] = "".join(codes)
    return groups


def run():
    baseline, sweep = epoch.replay()
    return {
        "schema": 1,
        "parent": epoch.DIGEST,
        "indices": [p.index for p in cancel.proposals()],
        "forecast": {k: r["outcomes"] for k, r in baseline.items()},
        "rechecked": {str(k): v for k, v in sweep.items()},
        "pixels": {
            f"{scene}/{kind}/{lag}/{tail}": list(row)
            for (scene, kind, lag, tail), row in pixels.experiment().items()
        },
        "phase": phase_sweep(),
        "inflight": {
            name: {m: flight.summary(m, late=late) for m in flight.MODES}
            for name, late in (("normal", False), ("late", True))
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path)
    target.add_argument("--verify", type=Path)
    args = parser.parse_args()
    data = run()
    if args.output:
        save(args.output, data)
    elif encode(data) != gzip.decompress(args.verify.read_bytes()):
        raise ValueError("predispatch archive changed")
    print("Delay in ms, number of stale actions")
    for delay, groups in [("off", data["forecast"]), *data["rechecked"].items()]:
        print(delay, epoch.counts(groups, "switch")["S"])
    for key, codes in data["phase"].items():
        print(key, dict(sorted((c, codes.count(c)) for c in set(codes))))
    print(json.dumps(data["inflight"], sort_keys=True))


if __name__ == "__main__":
    main()
