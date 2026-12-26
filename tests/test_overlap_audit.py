"""Small synthetic CPU fixtures for evidence checks; no profiling in the tests."""

import sqlite3
from contextlib import closing
from copy import deepcopy

import pytest

from openskydive.overlap import order
from openskydive.overlap.archive import agreement, check_phase, summary
from openskydive.overlap.bins import check_bins, sweep
from openskydive.overlap.device import check_markers, inspect, snapshot


def fixture(mode):
    job = order(mode, True)[-1]
    checks = [0.1, 0.2, 2.0, 2.1, 3.0] if mode == "graph" else [0.1, 2.0, 3.0]
    return job, {
        **job,
        "same_threads": True,
        "marked": True,
        "drained_ms": 18.0,
        "board": [[-1.0, 40.0, 10000.0, 20800.0, 52.0, 90.0]],
        "peak_alloc_mib": 8000.0,
        "reader": [
            {
                "start": i + 0.2,
                "end": i + 1.2,
                "scores": [0.95] * 29,
                "cells": [22] * 29,
            }
            for i in range(16)
        ],
        "reader_cuda": [
            {"start": i + 0.4, "submitted": i + 0.8, "cuda_ms": 0.3} for i in range(16)
        ],
        "qwen": {
            "start": 0.01,
            "end": 3.4,
            "checks": checks,
            "raw": "搜索",
            "tokens": 1,
            "ids": [98287, 248046],
        },
        "qwen_cuda": [
            {"start": 0.7, "submitted": 1.7, "cuda_ms": 1.1},
            {"start": 2.2, "submitted": 2.4, "cuda_ms": 0.3},
        ],
    }


@pytest.mark.parametrize("mode", ["graph", "native"])
def test_only_host_brackets_count_as_host_overlap(mode):
    item, row = fixture(mode)
    check_phase(row, item)
    stats = summary(row)
    assert stats["host_submission_intersection_ns"] == 400000
    assert "kernel_intersection_ns" not in stats
    assert stats["first_id_ms"] == 1.99
    other = deepcopy(row)
    other["reader"][1]["scores"][0] = 0.5
    other["reader"][2]["cells"][0] = 8
    result = agreement(row, other)
    assert result["same_cells"] == result["same_scores"] == 15
    assert result["same_ids"] and result["max_abs_score_delta"] == pytest.approx(0.45)


@pytest.mark.parametrize("mode", ["graph", "native"])
@pytest.mark.parametrize(
    "change",
    [
        "thread",
        "marker",
        "phase",
        "drop",
        "token",
        "eos",
        "event",
        "reader",
        "view",
        "checks",
        "end",
        "pressure",
        "clock",
        "schema",
    ],
)
def test_bad_workload_evidence_fails(mode, change):
    job, r = fixture(mode)
    if change == "thread":
        r["same_threads"] = False
    elif change == "marker":
        r["marked"] = 1
    elif change == "phase":
        r["phase"] = "warm1"
    elif change == "drop":
        r["reader_cuda"].pop()
    elif change == "token":
        r["qwen"]["ids"][0] = False
    elif change == "eos":
        r["qwen"]["ids"][-1] = 92
    elif change == "event":
        r["qwen_cuda"][-1]["start"] = 1.9
    elif change == "reader":
        r["reader_cuda"][4]["start"] -= 1
    elif change == "view":
        r["reader"][4]["cells"][4] = 540
    elif change == "checks":
        r["qwen"]["checks"].pop()
    elif change == "end":
        r["drained_ms"] = 15.99
    elif change == "pressure":
        r["board"][0][4] = float("nan")
    elif change == "clock":
        r["qwen_cuda"][0]["cuda_ms"] = False
    else:
        r["profile"] = {}
    with pytest.raises(ValueError):
        check_phase(r, job)


def db_bytes():
    pid = (1 << 56) | (97 << 24)
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(f"""
        CREATE TABLE StringIds(id INTEGER,value TEXT);
        INSERT INTO StringIds VALUES (1,'openskydive.measure');
        CREATE TABLE NVTX_EVENTS(globalTid INTEGER,domainId INTEGER,text TEXT,textId INTEGER);
        INSERT INTO NVTX_EVENTS VALUES ({pid | 3},0,NULL,1),({pid | 5},0,'openskydive.reader',NULL);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(globalPid INTEGER,deviceId INTEGER,contextId INTEGER,streamId INTEGER);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES ({pid},0,1,7),({pid},0,1,9),({pid},1,1,12),({97 << 24},0,1,3);
        """)
        return db.serialize()


def test_os_pid_only_binds_the_window_full_export_identity_selects_kernels():
    raw = db_bytes()
    coordinates, stats = inspect(raw, {"pid": 97, "device": 0})
    assert coordinates == {
        "global_pid": (1 << 56) | (97 << 24),
        "device_id": 0,
        "nvtx_domain_id": 0,
    }
    assert stats["kernel_scopes"] == {"included": 2, "excluded": 2}
    assert stats["distinct_context_streams"] == 2
    assert "global_pid" not in stats
    with pytest.raises(ValueError, match="worker process"):
        inspect(raw, {"pid": 37, "device": 0})


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_snapshot_never_opens_uncheckpointed_export(tmp_path, suffix):
    file = tmp_path / "report.sqlite"
    file.write_bytes(db_bytes())
    assert snapshot(file) == file.read_bytes()
    (tmp_path / (file.name + suffix)).touch()
    with pytest.raises(ValueError, match="sidecar"):
        snapshot(file)


def test_coarse_bins_integrate_exact_unions_across_boundaries():
    bins = sweep(
        852,
        1173,
        [
            (852, 872, "reader"),
            (860, 879, "reader"),
            (879, 887, "reader"),
            (862, 872, "qwen"),
            (863, 865, "unassigned"),
            (877, 1173, "qwen"),
        ],
    )
    assert bins[:4] == [[10, 0, 0, 0], [10, 10, 2, 10], [10, 5, 0, 5], [5, 10, 0, 5]]
    assert bins[-1] == [0, 11, 0, 0]
    result = {
        "reader_union_ns": 35,
        "qwen_union_ns": 306,
        "unattributed_in_scope_records": 1,
        "observed_attributed_intersection_ns": 20,
        "window_duration_ns": 321,
    }
    check_bins(bins, result)
    bins[1][3] = 9
    with pytest.raises(ValueError, match="impossible"):
        check_bins(bins, result)


def test_absent_role_stays_unknown_even_when_bins_have_no_intersection():
    bins = sweep(200, 360, [(200, 360, "reader")])
    result = {
        "reader_union_ns": 160,
        "qwen_union_ns": 0,
        "unattributed_in_scope_records": 0,
        "observed_attributed_intersection_ns": None,
        "window_duration_ns": 160,
    }
    check_bins(bins, result)
    result["observed_attributed_intersection_ns"] = 0
    with pytest.raises(ValueError, match="sweep differs"):
        check_bins(bins, result)


def marker_fixture(mode):
    window = "openskydive.measure"
    q = "openskydive.qwen"
    labels = [q, q + ".graph", q, q + ".graph", q] if mode == "graph" else [q]
    closed = [(0, 800, 70, window)]
    closed.extend((1 + 9 * i, 9 + 9 * i, 60, "openskydive.reader") for i in range(16))
    closed.extend((2 + 10 * i, 8 + 10 * i, 50, label) for i, label in enumerate(labels))
    records = []
    for a, b, tid, name in closed:
        records.extend([(a, [tid, name, -1]), (b, [tid, None, -1])])
    return [entry for t, entry in sorted(records)], closed


@pytest.mark.parametrize("mode", ["graph", "native"])
@pytest.mark.parametrize(
    "change",
    [
        "missing_push",
        "unclosed",
        "different_thread",
        "mixed_returns",
        "same_thread",
        "negative",
        "missing_pop",
        "wrong_role",
        "nested",
        "zero_length",
    ],
)
def test_unreported_depth_always_needs_the_matching_closed_export(mode, change):
    records, closed = marker_fixture(mode)
    checked = check_markers(records, closed, mode, 2)
    assert checked == {
        "threads": 3,
        "closed_ranges": len(closed),
        "native_depth_reported": False,
        "thread_order_matched": True,
    }
    a, b, tid, label = closed[1]
    if change == "missing_push":
        del records[1]
    elif change == "unclosed":
        closed.pop()
    elif change == "different_thread":
        closed[1] = (a, b, tid + 1, label)
    elif change == "mixed_returns":
        records[0][-1] = 0
    elif change == "same_thread":
        for entry in records:
            if entry[0] == 50:
                entry[0] = 60
    elif change == "negative":
        records[1][-1] = -2
    elif change == "missing_pop":
        records.pop()
    elif change == "wrong_role":
        closed[1] = (a, b, tid, "openskydive.qwen")
    elif change == "nested":
        closed[1] = (a, b + 33, tid, label)
    else:
        closed[1] = (a, a, tid, label)
    with pytest.raises(ValueError):
        check_markers(records, closed, mode, 2)
