"""Construct M4 supervision by verified CPU rollouts, with no learning or formal evaluation."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from .control import load_controller
from .memory_action import CONTEXTS, make_action_episode
from .memory_action_pilot import (
    MEMORY, CONTROL, CONDITIONS, PAIR, PLANS, additive_residual, coverage, direct_audit,
    interaction, physical_table, table_readout, values,
)
from .memory_episode import LENGTH
from .memory_shared import load_shared
from .train_memory import OUT, ROOT, dump, sha

ACTION_OUT = OUT/"action"
LABELS = ACTION_OUT/"teacher"
TRAIN_IDS = range(81000, 81240)
DEV_IDS = range(82000, 82032)
SOURCES = ("research/REVISION_MEMORY_TRAIN_ACTION_PLAN.md", *(
    "openskydive/revision_memory/"+name+".py" for name in
    ("memory", "memory_episode", "memory_shared", "memory_action_pilot", "memory_action",
     "memory_action_teacher", "scenario", "benchmark", "control", "train_memory")))


def frozen():
    expected_memory = json.loads(MEMORY.with_name("trained.json").read_bytes())["weights"][MEMORY.name]
    arms = json.loads(CONTROL.with_name("train.json").read_bytes())["arms"]
    expected_controller = next(a["sha256"] for a in arms if a["variant"] == "full")
    assert sha(MEMORY) == expected_memory and sha(CONTROL) == expected_controller
    memory = load_shared(MEMORY)
    return memory, load_controller(CONTROL, memory=memory)


def normalize(raw):
    """Normalize over all 276 candidates separately per scene, view and target type."""
    score = np.asarray(raw, dtype=np.float32)
    if score.shape[-1] != len(PAIR) or not np.isfinite(score).all():
        raise ValueError("Expected one finite value per chronological pair")
    span = np.ptp(score, axis=-1, keepdims=True)
    normalized = np.divide(score-score.min(axis=-1, keepdims=True), span,
                           out=np.zeros_like(score), where=span > 0)
    matrix = np.zeros((*normalized.shape[:-1], LENGTH, LENGTH), np.float32)
    matrix[..., PAIR[:, 0], PAIR[:, 1]] = normalized
    matrix[..., PAIR[:, 1], PAIR[:, 0]] = normalized
    return normalized, matrix.max(axis=-1)


def offline_choices(raw):
    """Select a single pair before the 20 futures, with common and per-history knowledge."""
    if raw.shape != (4, len(CONDITIONS), len(PAIR)):
        raise ValueError("Expected four histories, all future conditions and all pairs")
    per_history = raw.mean(axis=1)
    common = int(per_history.mean(axis=0).argmax())
    return np.full(4, common, np.int64), per_history.argmax(axis=1)


def evaluate_selected(raw, indices):
    return raw[np.arange(4), :, indices]


def gather_samples(seed, split, context):
    if (split == "train" and seed not in TRAIN_IDS) or (split == "dev" and seed not in DEV_IDS):
        raise ValueError("Outside the registered M4 sample range")
    if split not in ("train", "dev"):
        raise ValueError("No formal domains are accessible to this script")
    samples = [make_action_episode(seed, h, split, context) for h in range(4)]
    ref = samples[0]
    for p in samples:
        assert p.split == split and p.prepared and p.evidence == ref.evidence
        assert np.array_equal(p.current, ref.current) and np.array_equal(p.elapsed_ms, ref.elapsed_ms)
    return samples


def label_family(seed, split, memory, factory):
    clear = gather_samples(seed, split, "clear")
    result, actions = physical_table(clear, factory)
    delta = interaction(result["success"])
    assert not np.any(delta[:, :8])
    records = []
    row = dict(actions=actions, **result)
    rng = np.random.default_rng(np.random.SeedSequence([983121, seed]))
    first = TRAIN_IDS.start if split == "train" else DEV_IDS.start
    for name in CONTEXTS:
        samples = clear if name == "clear" else gather_samples(seed, split, name)
        for p, source in zip(samples, clear):
            assert (p.layout, p.sides, p.lag, p.swap_tick, p.gate_tick, p.commands) == (
                source.layout, source.sides, source.lag, source.swap_tick, source.gate_tick, source.commands)
            assert np.array_equal(p.current, source.current) and p.evidence == source.evidence
        answer, checks = table_readout(samples, memory, rng, seed == first)
        audit = direct_audit(samples, factory, answer, result, actions, rng)
        raw, v = values(answer, result["success"])
        support = coverage(samples[0])
        full = v[support == 2]
        assert len(full) and v.shape == (len(PAIR),)
        common, per_history = offline_choices(raw)
        common_success = int(evaluate_selected(raw, common).sum())
        individual_success = int(evaluate_selected(raw, per_history).sum())
        assert common_success <= individual_success
        projected = additive_residual(v)
        records.append(dict(answer=answer, read_checks=checks, direct=np.array(audit),
                            v=v, support=support, full_min=full.min(), full_max=full.max(),
                            full_n=len(full), residual=projected["max_abs"],
                            equal_best=projected["equal_best_set"], common=common_success,
                            individual=individual_success))
    for key in records[0]:
        row[key] = np.stack([r[key] for r in records])
    return row


def diagnostics(files):
    summary = {"families": len(files), "actual_trajectories": len(files)*4*len(CONDITIONS)*4,
               "read_checks": 0, "replayed": 0, "plans": PLANS}
    interactions = np.zeros(len(PLANS), np.int64)
    values_by_name = {name: [] for name in CONTEXTS}
    for path in files:
        with np.load(path, allow_pickle=False) as row:
            summary["read_checks"] += int(row["read_checks"].sum())
            summary["replayed"] += int(np.prod(row["direct"].shape[:2]))
            delta = interaction(row["success"])
            interactions += (delta != 0).reshape(4, -1, 2).sum((0, 2))
            for k, name in enumerate(CONTEXTS):
                v = row["v"][k]
                values_by_name[name].append((
                    v.min(), v.max(), v.mean(), row["full_min"][k], row["full_max"][k],
                    row["full_n"][k], row["residual"][k], row["equal_best"][k],
                    row["common"][k], row["individual"][k]))
    summary["nonzero_interactions"] = interactions.tolist()
    for name, rows in values_by_name.items():
        low, high, mean, left, right, possible, residual, same, common, original = np.array(rows).T
        summary[name] = dict(raw_min=float(low.min()), raw_max=float(high.max()), raw_mean=float(mean.mean()),
                             max_equals_min=int((low == high).sum()),
                             more_than_one_full=int((possible > 1).sum()),
                             full_range_positive=int((right > left).sum()),
                             average_full_range=float((right-left).mean()),
                             nonadditive=int((residual > 1e-10).sum()), worst_fit=float(residual.max()),
                             same_optima=int(same.sum()), total=len(files)*4*len(CONDITIONS),
                             best_common=int(common.sum()), best_per_history=int(original.sum()))
    summary["proceed"] = any(summary[name]["full_range_positive"] > 0 for name in CONTEXTS)
    return summary


def verify_teacher():
    manifest = json.loads((LABELS/"complete.json").read_bytes())
    assert manifest["lock"] == sha(LABELS/"lock.json") and manifest["summary"]["proceed"]
    lock = json.loads((LABELS/"lock.json").read_bytes())
    assert all(sha(ROOT/k) == h for k, h in lock["source"].items())
    assert lock["memory"] == sha(MEMORY) and lock["controller"] == sha(CONTROL)
    assert set(manifest["files"]) == {f"{i}.npz" for i in TRAIN_IDS}
    assert all(sha(LABELS/n) == h for n, h in manifest["files"].items())
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--until", type=int, default=len(TRAIN_IDS))
    args = parser.parse_args()
    if not 1 <= args.until <= len(TRAIN_IDS):
        parser.error("--until must be between 1 and 240")
    assert __debug__
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    lock = dict(source={file: sha(ROOT/file) for file in SOURCES},
                memory=sha(MEMORY), controller=sha(CONTROL), seeds=list(TRAIN_IDS),
                contexts=list(CONTEXTS), torch=str(torch.__version__))
    LABELS.mkdir(parents=True, exist_ok=True)
    if args.resume:
        assert json.loads((LABELS/"lock.json").read_bytes()) == lock
    else:
        dump(LABELS/"lock.json", lock)
    memory, factory = frozen()
    files = []
    for i, seed in enumerate(TRAIN_IDS[:args.until]):
        path = LABELS/f"{seed}.npz"
        digest = path.with_suffix(".json")
        if args.resume and digest.exists():
            assert sha(path) == json.loads(digest.read_bytes())["sha256"]
        else:
            row = label_family(seed, "train", memory, factory)
            with path.open("xb") as stream:
                np.savez_compressed(stream, **row)
            dump(digest, {"sha256": sha(path)})
        files.append(path)
        if i == 0 or (i+1) % 20 == 0 or i+1 == args.until:
            print("completed", i+1, "of", len(TRAIN_IDS), "seconds", round(time.monotonic()-started, 2),
                  flush=True)
    assert all(sha(ROOT/name) == h for name, h in lock["source"].items())
    if len(files) == len(TRAIN_IDS):
        summary = diagnostics(files)
        complete = dict(files={p.name: sha(p) for p in files}, summary=summary,
                        lock=sha(LABELS/"lock.json"), last_run_seconds=time.monotonic()-started)
        dump(LABELS/"complete.json", complete)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
