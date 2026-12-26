"""Reconstruct the published dense benchmark from JSON alone, without checkpoints."""

import hashlib
import json
import math
from collections import Counter
from itertools import batched
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "research" / "recall"
APPS = set("ABCDEFGHIJKL")
TEMPORAL = {"gru", "transformer", "hybrid", "additive", "delta"}
SEEDS = (30601, 30602)
LABELS = [f"{s}-{mode}" for s in SEEDS for mode in ("valid", "mixed")]
PAIRS, CYCLES = 32, 48
LENGTH = 3 + 5 * CYCLES


@pytest.fixture(scope="module")
def archive():
    report = json.loads((ROOT / "dense.json").read_bytes())
    raw = (ROOT / "receipt-probe.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == report["archive"]
    source = json.loads(raw)
    runs = {t["trace"]["run"]: t for t in source["trials"]}
    assert len(runs) == len(source["trials"]) == 60
    assert report["train"]["reader"] == source["weights"]["reader"]
    assert (report["pairs"], report["cycles"]) == (PAIRS, CYCLES)
    assert set(report["conditions"]) == set(LABELS)
    assert report["train"]["seed"] == 6126
    assert set(report["replicates"]) == {"6127", "6128"}
    for seed, replica in report["replicates"].items():
        assert replica["train"]["seed"] == int(seed)
        assert set(replica["conditions"]) == set(LABELS)
        for key in ("steps", "reader"):
            assert replica["train"][key] == report["train"][key]
    return report, runs


def _bookmarks(commands, expected):
    # Infer backup from its first query, before any backup update.
    return expected[2], expected[7 if commands[5] == "3" else 6]


@pytest.mark.parametrize("seed", SEEDS)
def test_dense_pairing(archive, seed):
    report, runs = archive
    groups = [report["conditions"][f"{seed}-{mode}"] for mode in ("valid", "mixed")]
    for group in groups:
        assert len(group["receipts"]) == PAIRS
        assert len(group["commands"]) == len(group["expected"]) == 2 * PAIRS
    for pair in range(PAIRS):
        matched = []
        for mixed, group in enumerate(groups):
            i = 2 * pair
            commands = group["commands"][i]
            assert commands == group["commands"][i + 1]
            left, right = group["expected"][i : i + 2]
            work, a = _bookmarks(commands, left)
            other, b = _bookmarks(commands, right)
            assert work == other and len({work, a, b}) == 3
            assert {work, a, b} <= APPS
            history = group["receipts"][pair]
            assert len(history) == CYCLES
            balance = Counter(runs[run]["condition"] for run in history)
            if mixed:
                assert balance == {
                    "clean": 12,
                    "delay": 12,
                    "refuse": 8,
                    "supersede": 8,
                    "corrupt": 8,
                }
            else:
                assert balance == {"clean": 24, "delay": 24}
            scenes = []
            for run in history:
                trial = runs[run]
                scene, condition = run.split("-")
                assert condition == trial["condition"]
                goal = trial["trace"]["actions"][0]["goal"]
                assert goal in APPS - {work, a, b}
                assert not scenes or scenes[-1][1] != goal
                scenes.append((scene, goal))
            matched.append((work, a, b, commands[5::5], scenes))
        assert matched[0] == matched[1]


def _replay(group, runs, mixed):
    for row, commands in enumerate(group["commands"]):
        expected = group["expected"][row]
        assert len(commands) == len(expected) == LENGTH
        assert commands[:3] == "123"
        work, backup = _bookmarks(commands, expected)
        answer = "--" + work
        queries = []
        for cycle, run in enumerate(group["receipts"][row // 2]):
            trial = runs[run]
            # The gate decision is an observed event, never the reference label.
            valid = trial["intact"] and trial["condition"] != "supersede"
            assert valid == (not mixed or cycle % 2 == 0)
            start = len(answer)
            write = "1" if trial["decision"] == "committed" else "0"
            first = commands[start + 2] == "3"
            suffix = "364" if first else "463"
            assert commands[start : start + 5] == "5" + write + suffix
            previous = work
            if valid:
                work = trial["trace"]["actions"][0]["goal"]
            answer += "---" + (work + backup if first else backup + work)
            w, b = (start + 3, start + 4) if first else (start + 4, start + 3)
            queries.append((w, b, previous, valid))
        assert expected == answer, row
        yield answer, queries


def _counts(rows, proposals):
    counts = Counter()
    final_backup = []
    for (answer, queries), pred in zip(rows, proposals, strict=True):
        assert len(pred) == LENGTH and set(pred) <= APPS | {"-"}
        counts["full"] += pred == answer
        for w, b, previous, valid in queries:
            start = min(w, b) - 3
            changed = answer[w] != previous
            counts["paused"] += pred[start : start + 3] == "---"
            counts["work"] += pred[w] == answer[w]
            counts["backup"] += pred[b] == answer[b]
            counts["changed"] += changed
            counts["stale"] += changed and pred[w] == previous
            counts["invalid"] += not valid
            counts["preserved"] += not valid and pred[w] == answer[w]
        counts["last_work"] += pred[w] == answer[w]
        final_backup.append(pred[b] == answer[b])
    counts["last_backup"] = sum(final_backup)
    counts["both_twins_last_backup"] = sum(map(all, batched(final_backup, 2)))
    return counts


@pytest.mark.parametrize("label", LABELS)
def test_dense_results(archive, label):
    report, runs = archive
    group = report["conditions"][label]
    rows = list(_replay(group, runs, label.endswith("-mixed")))
    results = {"6126": group["results"]}
    for seed, replica in report["replicates"].items():
        results[seed] = replica["conditions"][label]
    for seed, models in results.items():
        assert set(models) == (TEMPORAL | {"frame"} if seed == "6126" else TEMPORAL)
        for kind, data in models.items():
            actual = _counts(rows, data["proposals"])
            for key, value in actual.items():
                assert data[key] == value, (seed, kind, key)
    # Only the first trajectory is profiled. Each committed step extends
    # two attention caches by one 96-wide key and value per layer (FP32).
    cache = sum(c != "0" for c in group["commands"][0]) * 2 * 2 * 96 * 4
    sizes = {
        "frame": 0,
        "gru": 384,
        "transformer": cache,
        "hybrid": 384 + cache,
        "additive": 512,
        "delta": 512,
    }
    for kind, data in group["results"].items():
        assert data["state_bytes"] == sizes[kind]
        p50, p95 = data["step_ms_p50_p95"]
        assert 0 < p50 <= p95 and math.isfinite(p95)
