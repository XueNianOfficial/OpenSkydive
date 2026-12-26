"""Post-hoc first fresh response diagnostic. Does not train or run a policy."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import activation as act
from . import deadlines, delivery

KINDS = ("bind", "interrupt", "revise", "resume")


def first_fresh(data, times, sources, truth, actions):
    """Score a raw prediction once per pulse against the world at delivery.

    Both capture and delivery must fall within the same command window.
    A missing eligible frame is counted separately. No action is dispatched.
    """
    counts = {(kind, arm): Counter() for kind in KINDS for arm in actions}
    for i, row in enumerate(data):
        starts = np.flatnonzero(row[:, 8:].any(-1))
        for j, begin in enumerate(starts):
            end = starts[j + 1] if j + 1 < len(starts) else len(row)
            kind = KINDS[row[begin, 8:].argmax()]
            eligible = np.flatnonzero(
                (sources[i, begin:end] >= times[i, begin]) & (times[i, begin:end] >= 0)
            )
            for arm, raw in actions.items():
                bucket = counts[kind, arm]
                bucket["commands"] += 1
                if not eligible.size:
                    bucket["no_frame"] += 1
                    continue
                slot = begin + eligible[0]
                target = truth[i, times[i, slot] // act.STEP_US]
                predicted = raw[i, slot]
                if target:
                    bucket["visible"] += 1
                    # These labels are offline diagnostics only. A qualifying
                    # capture may precede the target becoming visible.
                    captured = truth[i, sources[i, slot] // act.STEP_US]
                    if captured != target:
                        bucket["absent_at_capture"] += 1
                        bucket["wait_absent_at_capture"] += int(predicted == 0)
                    elif not row[slot, target - 1]:
                        bucket["missed_by_reader"] += 1
                    else:
                        bucket["available"] += 1
                        bucket["available_hits"] += int(predicted == target)
                    bucket[
                        "hit"
                        if target == predicted
                        else "wrong"
                        if predicted
                        else "wait"
                    ] += 1
                else:
                    bucket["hidden"] += 1
                    bucket["false" if predicted else "abstain"] += 1
    return counts


def summarize(saved):
    if saved["prior"] != act.PARENT:
        raise ValueError("wrong parent")
    for (seed, visual, _, tracks), run in zip(
        deadlines.experiments(), saved["runs"], strict=True
    ):
        if run["seed"] != seed:
            raise ValueError("seed mismatch")
        totals = {(kind, m): Counter() for kind in KINDS for m in act.ARMS}
        for world, x, y in delivery.worlds():
            obs = delivery.visual(x, visual)
            for name, track in tracks.items():
                packed = act.build(obs, track, "arrival")
                codes = run["groups"][f"{world}/{name}"]["steps"]
                actions, _ = act.validate_codes(*packed, codes)
                for key, row in first_fresh(*packed, y, actions).items():
                    totals[key].update(row)
        yield seed, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    fields = (
        "commands",
        "no_frame",
        "visible",
        "hit",
        "wrong",
        "wait",
        "hidden",
        "false",
        "abstain",
        "absent_at_capture",
        "wait_absent_at_capture",
        "missed_by_reader",
        "available",
        "available_hits",
    )
    print("seed event mode", *fields)
    for seed, rows in summarize(act.load(args.archive)):
        for (kind, name), counter in rows.items():
            print(seed, kind, name, *(counter[k] for k in fields))


if __name__ == "__main__":
    main()
