"""M5 dev-only checks. The independent controller benchmark runs elsewhere."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .memory_dev import evaluate_answers
from .memory_episode import make_episode
from .memory_fit_reader import READERS
from .memory_fit_robust import ROBUST_OUT
from .memory_fit_shared import MIXED_OUT
from .memory_reader import READER_SEEDS
from .memory_robust import ROBUST_ARMS, ROBUST_SEEDS, load_robust
from .memory_shared import MIXED_SEEDS, load_shared
from .train_memory import ROOT, dump, sha


def verify():
    for folder in (MIXED_OUT, READERS, ROBUST_OUT):
        trained = json.loads((folder/"trained.json").read_bytes())
        assert trained["lock"] == sha(folder/"lock.json")
        for file, digest in trained["weights"].items():
            assert sha(folder/file) == digest
    lock = json.loads((ROBUST_OUT/"lock.json").read_bytes())
    for file, digest in lock["source"].items():
        assert sha(ROOT/file) == digest
    assert lock["m2"] == sha(MIXED_OUT/"trained.json")
    assert lock["m3"] == sha(READERS/"trained.json")


def evaluate(k, episodes):
    assert all(p.split == "dev" and p.prepared for p in episodes)
    rgb = np.stack([p.frames for p in episodes])
    fork = np.stack([p.current for p in episodes])
    assert np.all(fork.reshape(-1, 4, *fork.shape[1:]) == fork[::4, None])
    elapsed = np.stack([p.elapsed_ms for p in episodes])
    stamps = np.stack([p.times_ms for p in episodes])
    assert np.array_equal(elapsed, stamps-stamps[:, :1])
    answer = np.asarray([p.sides for p in episodes])
    groups = np.zeros((*rgb.shape[:2], 2), bool)
    for i, p in enumerate(episodes):
        for j, indices in enumerate(p.evidence):
            groups[i, list(indices), j] = True

    path = ROBUST_OUT/f"{ROBUST_SEEDS[k]}.pt"
    fixed = READERS/f"{READER_SEEDS[k]}.pt"
    old = load_shared(MIXED_OUT/f"{MIXED_SEEDS[k]}.pt")
    rows = np.arange(len(episodes))[:, None]
    report = {}

    def log(key, reader, indices):
        assert (indices[:, 0] < indices[:, 1]).all()
        assert indices.min() >= 0 and indices.max() < rgb.shape[1]
        cache, time = rgb[rows, indices], stamps[rows, indices]
        scores = reader.batch_read(cache, time, fork)
        assert scores.shape == (len(episodes), 2, 2) and np.isfinite(scores).all()
        evidence = groups[rows, indices]
        cover = evidence.any(1).all(1)
        duplicate = (evidence.sum(1) > 1).any(1)
        assert not np.any(cover & duplicate)
        report[key] = evaluate_answers(answer, scores.argmax(-1), cover, duplicate)

    # One online write per trained writer, evaluated both with and without a swapped reader.
    truth = np.stack([p.cue_indices for p in episodes])
    retained = {}
    for arm in ROBUST_ARMS:
        swapped = load_robust(path, arm, fixed_reader=fixed)
        retained[arm] = swapped.batch_select(rgb, elapsed)
        log(arm+"_fixed", swapped, retained[arm])
        if arm != "writer_aug":
            native = load_robust(path, arm)
            log(arm, native, retained[arm])
            log(arm+"_true", native, truth)
    log("m2", old, old.batch_select(rgb, elapsed))
    log("pixel_fixed", swapped, old.batch_select(rgb, elapsed, "pixel"))
    log("true_fixed", swapped, truth)
    assert report["true_fixed"]["covered"] == len(episodes)
    assert report["pixel_fixed"]["covered"] == len(episodes)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    assert __debug__
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    verify()
    source = Path(__file__)
    report = dict(trained=sha(ROBUST_OUT/"trained.json"), source=sha(source),
                  directions=sha(source.with_name("memory_dev.py")), split="dev",
                  scenes=32, results={})
    episodes = [make_episode(i, h, "dev") for i in range(32) for h in range(4)]
    for k, seed in enumerate(ROBUST_SEEDS):
        table = evaluate(k, episodes)
        report["results"][str(seed)] = table
        print(seed, {label: (row["covered"], row["both"], row["all_history"])
                     for label, row in table.items()}, flush=True)
    if args.verify_only:
        assert report == json.loads((ROBUST_OUT/"dev.json").read_bytes())
        print("All M5 development counts reproduced.")
    else:
        dump(ROBUST_OUT/"dev.json", report)


if __name__ == "__main__":
    main()
