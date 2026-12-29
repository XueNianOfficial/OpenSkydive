"""Frozen M4 development diagnostics. Real controllers are tabulated once per scene."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .memory_action import ACTION_ARMS, ACTION_SEEDS, CONTEXTS, load_action_writer
from .memory_action_pilot import (
    CONDITIONS, LUT, PAIR, PLANS, POLICIES, select_three, values,
)
from .memory_action_teacher import (
    ACTION_OUT, DEV_IDS, LABELS, frozen, gather_samples, label_family, offline_choices, verify_teacher,
)
from .train_memory import ROOT, dump, sha

REFERENCES = ("same_index", "per_history")
COMPARISONS = (
    ("action_pair", "coverage_pair"), ("action_ordered", "coverage_ordered"),
    ("action_pair", "action_ordered"), ("coverage_pair", "coverage_ordered"),
    ("action_pair", "raw"),
)


def verify():
    verify_teacher()
    manifest = json.loads((ACTION_OUT/"trained.json").read_bytes())
    assert sha(ACTION_OUT/"lock.json") == manifest["lock"]
    lock = json.loads((ACTION_OUT/"lock.json").read_bytes())
    assert sha(LABELS/"complete.json") == lock["teacher"]
    assert all(sha(ROOT/n) == h for n, h in lock["source"].items())
    assert all(sha(ACTION_OUT/n) == h for n, h in manifest["weights"].items())


def outcomes(table, direction):
    """Gather exact recorded outcomes from the discrete direction lookup."""
    assert table.shape == (*direction.shape, len(CONDITIONS), 4)
    return np.take_along_axis(table, direction[:, :, None, None], axis=-1).squeeze(-1)


def compare(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    def counts(x):
        return x.reshape(-1, len(PLANS), 2).sum((0, 2)).tolist()
    return dict(total=int(a.size), gained=int((a & ~b).sum()), lost=int((~a & b).sum()),
                remained=int((a & b).sum()), both_wrong=int((~a & ~b).sum()),
                gains_by_plan=counts(a & ~b), losses_by_plan=counts(~a & b))


def summarize(success, wrong, late, old_commit, stop_ups, hits, coverage):
    """Four-history families are the unit for the strict fixed-request measure."""
    n = len(success)
    assert success.shape == (n, 4, len(CONDITIONS)) and hits.shape == (n, 4)
    assert np.array_equal(success.astype(bool), success)
    static = success[:, :, :8].reshape(n, 4, 4, 2)
    groups = static.all(axis=(1, 2))
    return dict(families=n, histories=4*n, covered=int((coverage == 2).sum()),
                both=int(hits.sum()), both_given_cover=int((hits & (coverage == 2)).sum()),
                both_without_cover=int((hits & (coverage < 2)).sum()),
                all_history=int(hits.all(axis=1).sum()), success=int(success.sum()), total=int(success.size),
                static=int(static.sum()), static_total=int(static.size),
                all16=int(groups.sum()), all16_total=int(groups.size),
                all32=int(groups.all(1).sum()), by_plan=success.reshape(-1, len(PLANS), 2).sum((0, 2)).tolist(),
                wrong=int(wrong.sum()), late=int(late.sum()), old_commit=int(old_commit.sum()),
                stop_ups=int(stop_ups.sum()), hold_cancel=int(static[:, :, 2:].sum()))


def profile(memory, writer, samples):
    torch.set_num_threads(1)
    result = {}
    for key in ("raw", *ACTION_ARMS):
        measured = []
        for i, p in enumerate(samples[:2]+samples[:32]):
            policy = memory.new_writer() if key == "raw" else writer.new_writer(key)
            for t, (rgb, now) in enumerate(zip(p.frames, p.elapsed_ms)):
                image, clock = rgb[None], np.asarray([now])
                before = perf_counter_ns()
                policy.push(image, clock)
                after = perf_counter_ns()
                if i >= 2 and t >= 2:
                    measured.append((after-before)/1e6)
        p50, p95 = np.percentile(measured, [50, 95])
        result[key] = {"n": len(measured), "p50_ms": round(float(p50), 5),
                       "p95_ms": round(float(p95), 5)}
    torch.set_num_threads(2)
    return result


def score_condition(memory, writers, rows, context, timers):
    n = len(rows)
    c = CONTEXTS.index(context)
    samples = [p for seed in DEV_IDS for p in gather_samples(seed, "dev", context)]
    pixels = np.stack([p.frames for p in samples])
    stamps = np.stack([p.times_ms for p in samples])
    elapsed = np.stack([p.elapsed_ms for p in samples])
    current = np.stack([p.current for p in samples])
    truth = np.asarray([p.sides for p in samples]).reshape(n, 4, 2)
    ready = np.stack([r["answer"][c] for r in rows])
    support = np.stack([r["support"][c] for r in rows])
    recorded = {k: np.stack([r[k] for r in rows]) for k in
                ("success", "wrong", "late", "committed_before_revision", "stop_ups")}
    references = dict(zip(POLICIES, select_three(memory, samples)))
    oracle = np.array([offline_choices(values(r["answer"][c], r["success"])[0]) for r in rows])
    for k, key in enumerate(REFERENCES):
        references[key] = PAIR[oracle[:, k]].reshape(-1, 2)
    outputs = {}
    for z, bundle in writers.items():
        if timers is not None and z == ACTION_SEEDS[0] and c == 0:
            timers.update(profile(memory, bundle, samples))
        selections = {name: bundle.batch_select(pixels, elapsed, name) for name in ACTION_ARMS}
        selections.update(references)
        outcomes_by_arm, metrics = {}, {}
        for name, ix in selections.items():
            assert ix.shape == (n*4, 2) and (ix[:, 0] < ix[:, 1]).all()
            hh = np.arange(n*4)[:, None]
            shape = ix.reshape(n, 4, 2)
            ids = LUT[shape[:, :, 0], shape[:, :, 1]]
            # Read actual stored images again. The lookup is used only for the motor rollouts.
            response = memory.batch_read(pixels[hh, ix], stamps[hh, ix], current)
            actual = response.argmax(-1).reshape(n, 4, 2)
            predicted = np.take_along_axis(ready, shape, axis=2)
            if not np.array_equal(actual, predicted):
                raise AssertionError("Actual selected cache disagrees with direction lookup")
            directions = actual[:, :, 0]*2+actual[:, :, 1]
            chosen = [outcomes(table, directions) for table in recorded.values()]
            covered = np.take_along_axis(support, ids, axis=1)
            metrics[name] = summarize(*chosen, (actual == truth).all(2), covered)
            outcomes_by_arm[name] = chosen[0].astype(bool)
        contrasts = {a+"-"+b: compare(outcomes_by_arm[a], outcomes_by_arm[b]) for a, b in COMPARISONS}
        for name, scores in outcomes_by_arm.items():
            assert np.all(scores.sum(2) <= outcomes_by_arm["per_history"].sum(2)), name
        outputs[str(z)] = {"metrics": metrics, "contrasts": contrasts}
        print(context, z, {k: (v["covered"], v["all16"], v["success"])
                           for k, v in metrics.items()}, flush=True)
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    opts = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    verify()
    memory, actor = frozen()
    writers = {s: load_action_writer(ACTION_OUT/f"{s}.pt") for s in ACTION_SEEDS}
    stats = {"source": sha(Path(__file__)), "split": "dev", "scenes": len(DEV_IDS),
             "trained": sha(ACTION_OUT/"trained.json"), "plans": [list(p) for p in PLANS],
             "direct_checks": 0, "read_checks": 0, "conditions": {}}
    rows = []
    for i, seed in enumerate(DEV_IDS):
        row = label_family(seed, "dev", memory, actor)
        rows.append(row)
        stats["direct_checks"] += int(np.prod(row["direct"].shape[:2]))
        stats["read_checks"] += int(row["read_checks"].sum())
        if (i+1) % 8 == 0:
            print("dev rollouts", i+1, flush=True)
    timers = {} if not opts.verify_only else None
    for name in CONTEXTS:
        stats["conditions"][name] = score_condition(memory, writers, rows, name, timers)
    if opts.verify_only:
        saved = json.loads((ACTION_OUT/"dev.json").read_bytes())
        saved.pop("timing")
        assert stats == saved
        print("Development count verification passed.")
    else:
        stats["timing"] = timers
        dump(ACTION_OUT/"dev.json", stats)
        print(timers)


if __name__ == "__main__":
    main()
