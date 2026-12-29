"""Independent NumPy-only check of stored M4 training effects. No GPU or scenario inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2]/"artifacts"/"memory"
PAIRS = [(i, j) for i in range(24) for j in range(i+1, 24)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check_arrays(table, choices, oracle, records):
    # Reconstruct every index pair from separately stored per-image decisions. Work in
    # integer successes until the final division, independently of the training code.
    success = table["success"]
    assert success.shape == (4, 20, 4)
    assert np.all((success == 0) | (success == 1))
    actions = table["actions"]
    assert actions.shape == (4, 20, 4, 16) and np.array_equal(actions.min(0), actions.max(0))
    assert actions.min() >= 0 and actions.max() <= 4
    assert choices.shape == (4, 24) and np.all((choices == 0) | (choices == 1))
    assert len(records) == 4
    for h, pair_id, condition, d in records:
        i, j = PAIRS[pair_id]
        assert d == choices[h, i]*2+choices[h, j]
        assert condition in range(20)
    per_history = np.zeros((4, len(PAIRS)), np.int16)
    directions = success.sum(axis=1)
    for h in range(4):
        indices = [2*choices[h, i]+choices[h, j] for i, j in PAIRS]
        per_history[h] = directions[h, indices]
    assert np.array_equal(oracle, per_history.sum(axis=0)/80)
    return int(per_history.sum(axis=0).max()), int(per_history.max(1).sum())


def check_pilot():
    path = BASE/"action_pilot"
    report = read(path/"pilot.json")
    assert digest(path/"lock.json") == report["lock"]
    assert len(report["manifest"]) == 12
    count = 0
    for name, expected in report["manifest"].items():
        file = path/name
        assert digest(file) == expected
        archive = file.with_suffix(".npz")
        assert digest(archive) == read(file)["archive"]
        with np.load(archive, allow_pickle=False) as table:
            for version in ("clear", "faded"):
                check_arrays(table, table[version+"_answer"], table[version+"_matrix"],
                             table[version+"_audit"])
                count += len(PAIRS)
    print("M4 pilot verified", count, "two-image values")


def check_teacher():
    path = BASE/"action"/"teacher"
    report = read(path/"complete.json")
    assert digest(path/"lock.json") == report["lock"]
    assert len(report["files"]) == 240
    contexts = ("clear", "faded", "overlay")
    totals = {key: np.zeros(3, np.int64) for key in contexts}
    hashes = hashlib.sha256()
    for name, expected in sorted(report["files"].items()):
        file = path/name
        assert digest(file) == expected
        with np.load(file, allow_pickle=False) as table:
            for c, tag in enumerate(contexts):
                oracle = table["v"][c]
                common, individual = check_arrays(table, table["answer"][c], oracle, table["direct"][c])
                assert common == table["common"][c] and individual == table["individual"][c]
                support = table["support"][c]
                assert np.array_equal(support, table["support"][0])
                full = oracle[support == 2]
                assert full.max() == table["full_max"][c] and full.min() == table["full_min"][c]
                totals[tag] += (common, individual, int(full.max() > full.min()))
                hashes.update(np.asarray([oracle, support/2], np.float32).tobytes())
    for name in contexts:
        result = report["summary"][name]
        assert tuple(totals[name]) == (result["best_common"], result["best_per_history"],
                                       result["full_range_positive"])
    train = BASE/"action"/"training.json"
    if train.exists():
        assert hashes.hexdigest() == read(train)["raw_sha256"]
    print("M4 teacher verified", len(report["files"])*len(contexts)*len(PAIRS),
          "two-image values", hashes.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    arguments = parser.parse_args()
    (check_pilot if arguments.pilot else check_teacher)()
