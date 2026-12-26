"""Precompute actions on the command path, join with fresh visual evidence."""

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import OUT, budget, deadlines, delivery
from . import evidence as ev
from . import precompute_gate as gate
from . import precompute_model as model
from .deadline_score import STEP_US, _windows, score
from .deadline_stream import build

BASE = ev.DATA / "budget.json.gz"
PRIOR = "9e23492f949d02c10b90d9de4a551493798275abfd48ff3e07775652b4214635"
COSTS = (0, 16000, 32000, 64000, 256000)
EXTRA = (0, 1000, 4000)
MEMORY = ("stack", "flat")


def commands(data, times):
    # Only event-aligned binding focus and command type. Ignore even the
    # resume focus, which could otherwise shortcut suspended target recall.
    i, j = np.nonzero(data[:, :, 8:].any(-1))
    pulse = data[i, j, 8:]
    focus = np.where(pulse[:, 3:4] != 0, 0, data[i, j, 4:8])
    return np.column_stack([i, times[i, j], focus, pulse]).astype("<i8")


def compile_trial(net, x, memory, saved=None):
    # Reuse each table across all clocks and visual perturbations. Checking
    # the command sequence precedes transferring tables to arrival indices.
    times = np.broadcast_to(np.arange(x.shape[1]) * STEP_US, x.shape[:2])
    timeline = commands(x, times)
    no_images = np.zeros_like(x)
    i = timeline[:, 0]
    j = timeline[:, 1] // STEP_US
    no_images[i, j, 4:] = timeline[:, 2:]
    n = int(no_images[:, :, 11].sum())
    if net is not None:
        compiled = model.tables(net, no_images, memory)
        tables = compiled[no_images[:, :, 11] > 0]
    else:
        tables = np.frombuffer(bytes.fromhex(saved["tables"]), dtype=np.uint8).reshape(
            n, 16
        )
    if (tables > 4).any():
        raise ValueError("unknown action")
    # Exploratory: does checking only the target chosen under full visibility
    # give the same actions for all possible visual masks?
    target = tables[:, 15].astype(int)
    hits = ev.MASKS[:, np.maximum(target - 1, 0)].T
    simple = (target > 0) & (tables == np.where(hits, target[:, None], 0)).all(1)
    record = {
        "commands": sha256(timeline.tobytes()).hexdigest(),
        "tables": tables.tobytes().hex(),
        "count": n,
        "single_target": int(simple.sum()),
    }
    return timeline, tables, record


def outcomes(x, y, items, lag=budget.DISPATCH):
    # Labels are consulted only after proposals have been frozen.
    windows = _windows(x, y)
    results = dict.fromkeys(windows, "none")
    errors = Counter()
    for i, start, at, source, a in items:
        key = i, start
        due = at + lag
        if due >= windows[key][0]:
            state = "cancel"
        elif y[i, due // STEP_US] == 0:
            state = "false"
            if not y[i, source // STEP_US]:
                errors["hidden_at_source"] += 1
            elif not y[i, at // STEP_US]:
                errors["hidden_at_lookup"] += 1
            else:
                errors["hidden_by_dispatch"] += 1
        elif y[i, due // STEP_US] == a:
            state = "correct"
        else:
            state = "wrong"
        results[key] = state
    return results, dict(errors)


def compare(x, y, items, reference, ideal):
    actual, errors = outcomes(x, y, items)
    base, _ = outcomes(x, y, reference["proposals"])
    transitions = Counter(base[k] + "->" + v for k, v in actual.items())
    return {
        "same_as_zero": items == ideal["proposals"],
        "transitions": dict(sorted(transitions.items())),
        "false_by_stage": errors,
    }


def schedule(stream, timeline, tables):
    data, times, sources = stream
    if not np.array_equal(commands(data, times), timeline):
        raise ValueError("different command history")
    expanded = np.zeros((*times.shape, 16), np.uint8)
    expanded[data[:, :, 11] > 0] = tables
    return gate.episodes(data, times, sources, expanded)


def evaluate(x, y, rows, service):
    items, timing = gate.simulate(rows, service)
    return {
        "proposals": items,
        "timing": timing,
        "scores": {
            str(delay): score(x, y, items, budget.DISPATCH + delay) for delay in EXTRA
        },
    }


def run(archive=None):
    torch.set_num_threads(1)
    raw = BASE.read_bytes()
    if sha256(raw).hexdigest() != PRIOR:
        raise ValueError("budget archive changed")
    baseline = json.loads(gzip.decompress(raw))
    report = {"prior": PRIOR, "runs": []}
    for k, ((seed, visual, _, clocks), reference) in enumerate(
        zip(deadlines.experiments(), baseline["runs"], strict=True)
    ):
        if seed != reference["seed"]:
            raise ValueError("seed alignment")
        net = ev.policy.fit(seed, True) if archive is None else None
        trial = {"seed": seed, "books": {}, "groups": {}}
        books = {}
        _, x, _ = next(delivery.worlds())
        for name in MEMORY:
            saved = None if archive is None else archive["runs"][k]["books"][name]
            timeline, tables, record = compile_trial(net, x, name, saved)
            books[name] = (timeline, tables)
            trial["books"][name] = record
        for world, x, y in delivery.worlds():
            obs = delivery.visual(x, visual)
            for key, tracks in clocks.items():
                group = f"{world}/{key}"
                base = reference["groups"][group]
                results = {}
                for shift in budget.PUBLISH:
                    later = [[(s, t + shift) for s, t in track] for track in tracks]
                    stream = build(obs, later, "arrival")
                    for memory, book in books.items():
                        rows = schedule(stream, *book)
                        for cost in COSTS:
                            result = evaluate(x, y, rows, cost)
                            if cost == 16000:
                                result["comparison"] = compare(
                                    x,
                                    y,
                                    result["proposals"],
                                    base[f"{shift}/16000/latest"],
                                    base[f"{shift}/0/latest"],
                                )
                            results[f"{shift}/{cost}/{memory}"] = result
                trial["groups"][group] = results
        report["runs"].append(trial)
        if archive is None:
            print(seed, totals(trial, "0/16000/stack"), flush=True)
    return report


def totals(trial, tag, extra=0):
    overall = Counter()
    for group in trial["groups"].values():
        counts = group[tag]["scores"][str(extra)]
        overall.update({k: v for k, v in counts.items() if type(v) is int})
    return dict(overall)


def verify(report, refit=False):
    if run(None if refit else report) != report:
        raise ValueError("precomputation replay differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, default=OUT / "precompute.json.gz")
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with gzip.open(args.verify, "rt") as f:
            verify(json.load(f), args.refit)
        print("Verified", args.verify)
    elif args.refit:
        parser.error("--refit requires --verify")
    else:
        record = run()
        payload = json.dumps(record, allow_nan=False, separators=(",", ":")).encode()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as f:
            f.write(gzip.compress(payload, mtime=0))
        print("Wrote", args.output)


if __name__ == "__main__":
    main()
