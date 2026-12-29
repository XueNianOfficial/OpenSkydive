"""Synthetic continuity, quarantine and publication contracts. No external data."""

import hashlib
import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from openskydive.desktop_data.actions import Action
from openskydive.desktop_data.common import SHAPE
from openskydive.desktop_continuity.audit import validate_row
from openskydive.desktop_continuity.images import Placement
from openskydive.desktop_continuity.isolation import (
    CONFLICT, EXACT, RETAIN, UNRESOLVED, LegacyImages, connect, isolation_summary,
)
from openskydive.desktop_continuity.partition import assign, bucket, build_plan, examples, partition_report
from openskydive.desktop_continuity.pipeline import read_matrix, verify_plan, write_bundle
from openskydive.desktop_continuity.selection import Step, Task


def task(name, length):
    previous = [Step(str(i), Action("click", (i/length, .3))) for i in range(length-1)]
    return Task(name, name+"-raw", name+"-visible", "Example", (*previous, Step("last", Action("stop"))))


def item(name, length, start=0, split="train", group=None):
    return {"trajectory": name, "source_size": [384, 224], "slots": list(range(start, start+length)),
            "split": split, "group": group or name}


def test_exact_vs_indeterminate_hamming():
    old = LegacyImages()
    old.add("known", 0)
    assert old.classify("known", 0) == EXACT
    assert old.classify("other", 0) == UNRESOLVED
    bits = 1 | (1 << 32) | (1 << 64)
    assert old.classify("other", bits) == UNRESOLVED
    assert old.classify("other", bits | (1 << 96)) is None
    with pytest.raises(ValueError):
        old.classify("known", 1)


def test_old_component_overlaps_accounted_once():
    members = {"a": ["a", "b"], "c": ["c"], "d": ["d"], "e": ["e"]}
    placements = {s: Placement((0, 1), (64, 64)) for s in "abcde"}
    status, report = isolation_summary(members, placements, {
        EXACT: Counter({"a": 1}), UNRESOLVED: Counter({"b": 2, "c": 2}),
        CONFLICT: Counter({"d": 1}),
    })
    assert status == {"a": EXACT, "c": UNRESOLVED, "d": CONFLICT, "e": RETAIN}
    assert report["inclusive"][UNRESOLVED]["affected_component_totals"]["rows"] == 6
    assert report["exclusive"][UNRESOLVED]["rows"] == 2
    assert report["exact_and_unresolved_components"]["groups"] == 1
    assert sum(x["rows"] for x in report["exclusive"].values()) == 10


def test_exact_and_near_bridges_and_task_key_union():
    tasks = {name: task(name, 2) for name in "abcd"}
    tasks["d"] = replace(tasks["d"], visible_key=tasks["c"].original_key)
    placements = {s: Placement((2*i, 2*i+1), (384, 224)) for i, s in enumerate("abcd")}
    frames = np.stack([np.full(SHAPE, x, np.uint8) for x in (0, 10, 0, 20, 30, 20, 40, 50)])
    frames[5, :8, :8] += 2
    eligible, _, _, report = connect(tasks, placements, frames, LegacyImages())
    assert eligible == {"a": list("abcd")}
    assert report["largest_by_source_count"][0]["largest_exact_flat_source_count"] == 2
    legacy = LegacyImages()
    legacy.add(hashlib.sha256(memoryview(frames[0])).hexdigest(), 0)
    eligible, _, evidence, report = connect(tasks, placements, frames, legacy)
    assert not eligible and evidence
    assert report["quarantine"]["exclusive"][EXACT]["sources"] == 4
    assert report["quarantine"]["inclusive"][UNRESOLVED]["direct_sources"] > 0


def test_conflicting_frame_targets_block_both_sources():
    tasks = {s: task(s, 2) for s in "ab"}
    placements = {"a": Placement((0, 1), (384, 224)), "b": Placement((2, 3), (384, 224))}
    frames = np.stack([np.full(SHAPE, x, np.uint8) for x in (0, 10, 10, 20)])
    eligible, _, _, report = connect(tasks, placements, frames, LegacyImages())
    assert not eligible
    assert report["duplicate_rgb_target_conflicts"] == 1
    assert report["quarantine"]["exclusive"][CONFLICT]["rows"] == 4


def test_assignment_balances_only_length_counts():
    lengths = {f"{n}-{j}": n for n in (8, 16, 32, 33) for j in range(20)}
    members = {k: [k] for k in lengths}
    splits = assign(members, lengths)
    assert splits == assign(dict(reversed(list(members.items()))), lengths)
    for n in (8, 16, 32, 33):
        assert Counter(splits[s] for s in members if lengths[s] == n) == {"train": 14, "dev": 3, "test": 3}
    assert [bucket(n) for n in (8, 9, 16, 17, 32, 33)] == ["1-8", "9-16", "9-16", "17-32", "17-32", "33+"]
    with pytest.raises(ValueError):
        assign({"a": ["a"], "b": ["a"]}, {"a": 8})


def test_support_requires_distinct_target_after_history():
    tasks = {"a": task("a", 33), "b": task("b", 34)}
    plan = [item("a", 33, split="test"), item("b", 34, start=33, split="test", group="a")]
    row = partition_report(tasks, plan)["test"]["available_history"]["32"]
    assert row == {"targets": 3, "sources": 2, "groups": 1, "location_targets": 1,
                   "location_groups": 1, "location_sources": 1, "instruction_targets": 3}


def test_history_resets_and_lookahead_is_rejected():
    tasks = {"a": task("a", 35), "b": task("b", 2)}
    plan = [item("a", 35), item("b", 2, start=35)]
    records = [row for _, row in examples(tasks, plan)]
    assert len(records[34]["history"]) == 32
    assert records[34]["history"][0] == tasks["a"].steps[2].label.canvas((0, 0, 384, 224))
    assert records[35]["history"] == [] and records[35]["previous_index"] == -1
    assert records[36]["previous_index"] == 35
    assert all(row["time_valid"] is False and "pts_s" not in row for row in records)
    validate_row(records[34], tasks["a"], plan[0], 34, 34)
    with pytest.raises(ValueError):
        validate_row({**records[34], "task_completed": True}, tasks["a"], plan[0], 34, 34)
    with pytest.raises(ValueError):
        validate_row({**records[34], "history": []}, tasks["a"], plan[0], 34, 34)


def test_frozen_bundle_global_indices_and_independent_manifests(tmp_path):
    tasks = {str(i): task(str(i), 2) for i in range(20)}
    placements = {s: Placement((2*i, 2*i+1), (384, 224)) for i, s in enumerate(tasks)}
    plan = build_plan({k: [k] for k in tasks}, placements)
    verify_plan(tasks, plan, 40)
    rgb = np.stack([np.full(SHAPE, i, np.uint8) for i in range(40)])
    fingerprint = tmp_path / "proof"
    slots = [slot for entry in plan for slot in entry["slots"]]
    fingerprint.write_text("".join(
        hashlib.sha256(memoryview(rgb[i])).hexdigest()+" "+"0"*32+"\n" for i in slots
    ), encoding="ascii")
    folder = tmp_path / "export"
    write_bundle(folder, tasks, plan, rgb, fingerprint)
    result = read_matrix(folder / "frames.npy")
    assert np.array_equal(result[:, 0, 0, 0], slots)
    assert not (folder / "rows.jsonl").exists()
    for split in ("train", "dev", "test"):
        rows = [json.loads(line) for line in (folder / f"{split}.jsonl").read_text().splitlines()]
        assert rows and all(x["split"] == split for x in rows)
        assert all(x["previous_index"] == (x["index"] - 1 if x["step"] else -1) for x in rows)
    with pytest.raises(ValueError):
        verify_plan(tasks, [{**plan[0], "slots": [0, 0]}, *plan[1:]], 40)
