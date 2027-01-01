"""Frozen, CPU-only transfer on V1 train images. Export aggregate numbers only."""

from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from ..refer.vision import load_vision
from .data import LOCKS, digest, pixels, read_pairs, tiles
from .stimuli import MODES, stimuli

PRIMARY = "29510d8a37b0777b1666fa5de6897d8b94ab7235dee1346f9bce24a576ffbe92"
METHODS = ("learned", "ncc", "static", "no_reject")
STATUSES = ("still", "moved", "repeated", "unknown")


def assess(goal, xy):
    if goal.goal is not None:
        return "hit" if goal.assigned(xy) else ("abstain" if xy is None else "wrong")
    if goal.status in ("unknown", "repeated"):
        return "unscored"
    return "reject" if xy is None else "false_selection"


def evaluate(net, trials):
    """Keep inverse roles paired, and keep judgments outside the visual actor."""
    rows = defaultdict(Counter)
    for trial in trials:
        frame, mode = trial.frame, trial.mode
        for method in METHODS:
            memory = net.bind(frame.before, frame.overlay, frame.proposals, method, asked=True)
            for query in (0, 1):
                prediction = net.locate(memory, frame.now, query, by_order=False)
                truth = trial.for_shape(query)
                result = assess(truth, prediction.xy)
                if mode == "natural":
                    keys = ("all", truth.status)
                elif trial.case in ("move", "swap"):
                    keys = ("all", trial.case, "displaced")
                else:
                    keys = ("all", trial.case)
                for key in keys:
                    cell = rows[mode, method, key]
                    cell["total"] += 1
                    cell[result] += 1
                    if truth.goal is not None:
                        cell["visible"] += 1
                    elif mode != "natural":
                        cell["insufficient"] += 1
    for mode in MODES:
        for method in METHODS:
            cell = rows[mode, method, "all"]
            if cell["total"] != (4 if mode == "natural" else 24):
                raise AssertionError("Incomplete trial set")
            if cell["visible"] != cell["hit"]+cell["wrong"]+cell["abstain"]:
                raise AssertionError("Missing visible outcomes")
            if cell["insufficient"] != cell["reject"]+cell["false_selection"]:
                raise AssertionError("Missing refusal outcomes")
    return dict(rows)


def paired(groups, mode, key, numerator, denominator):
    """Each group contributes a single paired rate, independent of row numbers."""
    deltas = []
    for counts in groups:
        a, b = (counts.get((mode, method, key), Counter()) for method in METHODS[:2])
        n = a[denominator]
        if n != b[denominator]:
            raise AssertionError("Methods used different groups")
        if n:
            deltas.append((a[numerator]-b[numerator])/n)
    sample = np.array(deltas, np.float64)
    result = dict(n=int(sample.size), effect=None, low=None, high=None)
    if len(sample):
        result.update(effect=float(sample.mean()), positive=int((sample > 0).sum()),
                      negative=int((sample < 0).sum()), equal=int((sample == 0).sum()))
    if len(sample) >= 2:
        ref = np.random.default_rng(31012027)
        means = ref.choice(sample, (10000, len(sample)), replace=True).mean(1)
        result.update(low=float(np.percentile(means, 2.5)), high=float(np.percentile(means, 97.5)))
    return result


def collapse(groups):
    raw = defaultdict(Counter)
    for counts in groups:
        for k, row in counts.items():
            raw[k].update(row)
    result = {}
    for mode in MODES:
        methods = {method: {k: dict(v) for (m, how, k), v in raw.items() if m == mode and how == method}
                   for method in METHODS}
        if mode == "natural":
            # One instance under each mark assignment. Each source target
            # contributes two queries but only one support observation.
            support = {}
            for key in STATUSES:
                rows = [group.get((mode, "learned", key), Counter())["total"] for group in groups]
                if any(n % 2 for n in rows):
                    raise AssertionError("Broken natural pair")
                support[key] = dict(objects=sum(rows)//2, groups=sum(n > 0 for n in rows))
            if sum(v["objects"] for v in support.values()) != 2*len(groups):
                raise AssertionError("Incomplete support denominator")
            result[mode] = dict(methods=methods, support=support)
        else:
            result[mode] = dict(
                methods=methods,
                displaced=paired(groups, mode, "displaced", "hit", "visible"),
                insufficient=paired(groups, mode, "all", "false_selection", "insufficient"),
            )
    return result


def source_report(net, source, array, selected, support):
    groups, seen = [], Counter()
    for rank, pair in enumerate(selected):
        old = array[pair.before]
        reason, crops = tiles(old, pair.box, source, rank)
        seen[reason] += 1
        if crops is not None:
            groups.append(evaluate(net, stimuli(source, rank, old, array[pair.after], crops)))
        if (rank+1) % 16 == 0 or rank+1 == len(selected):
            print(f"{source}: {rank+1}/{len(selected)} groups checked", flush=True)
    if len(groups) != seen["eligible"] or sum(seen.values()) != support["selected_groups"]:
        raise AssertionError("Unexpected support denominator")
    return dict(support=support, selection=dict(seen),
                coverage=(len(groups)/len(selected) if selected else None), scores=collapse(groups))


def run(processed, checkpoint, output):
    if output.exists():
        raise FileExistsError("Use a new output file")
    if digest(checkpoint) != PRIMARY:
        raise ValueError("Only the original 40211 checkpoint is eligible")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net = load_vision(checkpoint)
    start = perf_counter()
    chosen = read_pairs(processed)
    verified = perf_counter()
    reports = {}
    for source in LOCKS:
        reports[source] = source_report(net, source, pixels(processed, source), *chosen[source])
    result = dict(version="refer.transfer.v1", checkpoint=PRIMARY, groups=reports,
                  input_check_s=verified-start, total_s=perf_counter()-start)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, required=True, help="V1 processed directory")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/refer/vision/40211.pt"))
    parser.add_argument("--out", type=Path, required=True, help="Fresh aggregate JSON file")
    args = parser.parse_args()
    run(args.processed, args.checkpoint, args.out)


if __name__ == "__main__":
    main()
