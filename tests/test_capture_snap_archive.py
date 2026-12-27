"""Reproduce snap04 offline, including missing images and exact time ties."""

from copy import deepcopy
from hashlib import sha256
from itertools import product

import pytest

from openskydive.capture_study import (
    snap_archive,
    snap_contrast,
    snap_paths,
    snap_proof,
    snap_replay,
)
from openskydive.capture_study.timeline import LIMIT
from openskydive.paired.exposure import MAX_GAP_NS


def test_pairs_count_off_deadline_matches_and_keep_both_returned_times():
    def event(a, extra=0):
        return {"first_match": a, "second_match": None, "exposure": 40_000_000 + extra}

    a = {0: event(LIMIT - 1), 1: event(LIMIT), 2: event(LIMIT - 1), 3: event(None)}
    b = {
        0: event(LIMIT - 2),
        1: event(LIMIT - 1),
        2: event(LIMIT, MAX_GAP_NS),
        3: event(None, MAX_GAP_NS + 1),
    }
    report = snap_archive.compare(a, b)
    assert report["all"]["first_match"] == {
        "timely_both_left_right_neither": [1, 1, 1, 1],
        "both_returned": 3,
        "median_right_minus_left_ms": -0.000001,
    }
    assert report["within_1_5_ms"]["n"] == 3
    assert report["within_1_5_ms"]["second_match"]["median_right_minus_left_ms"] is None
    with pytest.raises(ValueError, match="pairs"):
        snap_archive.compare(a, {**b, 4: event(123)})


def test_crossing_and_earlier_candidate_share_the_wait_budget():
    def clock(start):
        bounds = (0, 1, 6, 7, 8, 9, 10, 11, 12)
        return (
            start,
            start + 12,
            {
                name: (start + lower, start + upper)
                for name, lower, upper in zip(
                    snap_paths.PARTS, bounds[:-1], bounds[1:], strict=True
                )
            },
        )

    frames = [clock(2), clock(16), clock(31)]
    answer = snap_paths.path(frames, 5, 3)
    assert answer["prior_captures"] == 2
    assert answer["remaining_ns"]["cdp"] == 8
    assert answer["cdp_ns"] == 13 and answer["gap_ns"] == 5
    assert answer["wait_ns"] == 26 and answer["return_ns"] == 38
    assert snap_paths.path(frames, 14, 2)["gap_ns"] == 2
    assert snap_paths.path(frames, 16, 2)["wait_ns"] == 0
    with pytest.raises(ValueError):
        snap_paths.path(frames, 17, 2)
    for seq in (None, False, True, 0, 4):
        with pytest.raises(ValueError, match="missing"):
            snap_paths.path(frames, 2, seq)


def test_missing_matches_stay_in_denominator():
    r = snap_paths.describe([{"first_match": None}] * 3, "first_match")
    assert r["missing"] == 3
    assert r["measured"]["count"] == 0
    assert r["late"]["duration_ms"]["return"]["p50_p95_ms"] == []


def test_export_is_exclusive_and_default_never_creates(tmp_path):
    folder = tmp_path / "replay"
    members = {"index.html": b"test", "images/" + "1" * 64 + ".png": b"image"}
    with pytest.raises(ValueError):
        snap_replay.bundle(folder, members)
    assert not folder.exists()
    with pytest.raises(ValueError):
        snap_replay.bundle(folder, {**members, "../bad": b""}, create=True)
    assert not folder.exists()
    info = snap_replay.bundle(folder, members, create=True)
    assert snap_replay.bundle(folder, members) == info
    with pytest.raises(FileExistsError):
        snap_replay.bundle(folder, members, create=True)
    (folder / "index.html").write_bytes(b"changed")
    with pytest.raises(ValueError):
        snap_replay.bundle(folder, members)


def test_replay_must_match_before_any_official_write(tmp_path, monkeypatch):
    folder = tmp_path / "private"
    members = {"index.html": b"fixed", "images/" + "e" * 64 + ".png": b"opaque"}
    monkeypatch.setattr(snap_replay, "DEST", folder)
    monkeypatch.setattr(
        snap_replay, "ZIP_SHA", sha256(snap_replay.packed(members)).hexdigest()
    )
    with pytest.raises(ValueError, match="unreviewed"):
        snap_replay.bundle(folder, {**members, "index.html": b"changed"}, create=True)
    assert not folder.exists()
    data = snap_replay.bundle(folder, members, create=True)
    assert data["zip"] == snap_replay.ZIP_SHA and data["files"] == 2
    assert snap_replay.bundle(folder, members) == data


def test_exclusive_archive_requires_both_pins_before_either_write(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(snap_archive, "ARCHIVE", tmp_path)
    meta, rows, stats = {"synthetic": True}, [{"n": 1}], {"result": 0}
    monkeypatch.setattr(snap_archive, "originals", lambda: (meta, rows))
    monkeypatch.setattr(snap_archive, "verify", lambda m, r, git: stats)
    payload = snap_archive.encoded(meta, rows)
    raw, report = snap_archive.paths()
    expected = sha256(payload).hexdigest()
    result = snap_archive.raw_digest({"archive_sha256": expected, **stats})
    for key, value in ((expected, "a" * 64), ("b" * 64, result), (expected, result)):
        monkeypatch.setattr(snap_archive, "RAW", key)
        monkeypatch.setattr(snap_archive, "REPORT", value)
        if (key, value) != (expected, result):
            with pytest.raises(ValueError, match="reviewed"):
                snap_archive.study(create=True)
            assert not raw.exists() and not report.exists()
    assert snap_archive.study(create=True) == (meta, rows, stats)
    with pytest.raises(ValueError, match="exists"):
        snap_archive.study(create=True)
    assert raw.read_bytes() == payload and snap_archive.digest(report) == result
    report.write_bytes(b"changed")
    with pytest.raises(ValueError, match="published"):
        snap_archive.study()


@pytest.fixture(scope="module")
def snap():
    return snap_archive.study()


def test_every_window_is_analyzed_once(snap):
    meta, rows, stats = snap
    assert len(rows) == 40
    assert len(stats["events"]) == 16
    assert sum(map(len, stats["events"].values())) == 128
    for arm, ms in product("ALVB", (40, 75)):
        g = stats["changes"][arm][str(ms)]
        assert g["n"] == sum(g["first_status"].values()) == 16
        assert (
            0
            <= g["second_match"]["under_30_ms"]
            <= g["first_match"]["under_30_ms"]
            <= 16
        )
        assert (
            stats["static"][arm]["plain"]["n"]
            == stats["static"][arm]["timed"]["n"]
            == 22
        )
    for comparison in stats["paired"].values():
        assert 0 <= comparison["within_1_5_ms"]["n"] <= comparison["all"]["n"] == 32
        for subset in comparison.values():
            for stage in ("first_match", "second_match"):
                assert (
                    sum(subset[stage]["timely_both_left_right_neither"]) == subset["n"]
                )
    doc = snap_replay.document(meta, rows, stats)
    assert b"/*MEASUREMENTS*/" not in doc and b"default-src 'none'" in doc
    assert b"http://" not in doc and b"https://" not in doc
    assert doc.count(b'"digest":') == stats["captures"]


def test_sealed_model_free_capture_counts(snap):
    meta, rows, stats = snap
    assert stats["captures"] == 868 and stats["timed"] == 740
    assert (stats["distinct_rgb"], stats["distinct_jpeg"]) == (7, 7)
    assert stats["six_planes_same"] and stats["six_planes"] is None
    assert stats["unclassified"] == {"pooled": 0, "six_planes": 0}
    assert all(r["switches"] == meta["manifest"]["requested"][r["arm"]] for r in rows)
    path_keys = [
        (r["run"], e["index"])
        for r in rows
        if r["kind"] == "pulse"
        for e in stats["events"][r["run"]]
    ]
    assert len(set(path_keys)) == 128
    for arm, first, second in zip(
        "ALVB",
        [(32, 22), (30, 23), (31, 18), (28, 25)],
        [(22, 0), (19, 1), (19, 0), (19, 0)],
        strict=True,
    ):
        data = stats["changes"][arm]["all"]
        assert data["in_flight"] == 32
        for key, expected in (("first_match", first), ("second_match", second)):
            assert (data[key]["n"], data[key]["under_30_ms"]) == expected
    assert (
        stats["paired"]["B-A"]["all"]["first_match"]["median_right_minus_left_ms"]
        == -1.2697
    )
    assert (
        stats["paired"]["B-A"]["within_1_5_ms"]["first_match"][
            "median_right_minus_left_ms"
        ]
        == 0.2442
    )
    candidates = [
        stats["diagnostics"]["events"][run][i]["candidate"] for run, i in path_keys
    ]
    assert sum(p["return_ns"] for p in candidates) == 3_577_561_100
    assert sum(p["cdp_ns"] for p in candidates) == 2_986_546_300
    assert sum(p["cdp_ns"] >= LIMIT for p in candidates) == 24
    for r in rows:
        if r["kind"] != "pulse":
            continue
        for w, e in zip(r["windows"], stats["events"][r["run"]], strict=True):
            f = r["captures"][e["first_seq"] - 1]
            assert meta["pixels"][str(r["seed"])][f["rgb"]]["state"] == w["state"]
            if e["first_status"] == "late":
                assert (
                    r["duration_ms"] == 40
                    and e["crossing_current"]
                    and e["first_match"] is None
                )
                assert f["end"] >= w["until"]


def test_screen_receipt_and_projection_order(snap):
    meta, _, stats = snap
    data = meta["supervision"]
    proof = meta["admission"]
    assert list(stats["screens"]) == list(snap_proof.SCREENS)
    assert [r["status"] for r in stats["screens"].values()] == [
        "timeout",
        "timeout",
        "interrupted",
        "passed",
    ]
    assert snap_proof.verify(data, proof) == stats["screens"]
    assert stats["cold"]["first_eligible"] <= proof["cold_samples"]
    assert data["screen"]["tail_ns"] >= 120_000_000_000
    for key, value in (
        ("checked", snap_proof.RESERVED),
        ("end", snap_proof.CUTOFF),
        ("guard_sha256", "a" * 64),
        ("outer_sha256", "0" * 64),
    ):
        with pytest.raises(ValueError):
            snap_proof.verify({**data, key: value}, proof)
    for key, rows in data["screens"].items():
        screens = {**data["screens"], key: rows[:-1]}
        with pytest.raises(ValueError):
            snap_proof.verify({**data, "screens": screens}, proof)


def test_crossing_split_keeps_even_the_seven_late_returns(snap):
    result = snap_contrast.report(*snap)
    stats = result["subsets"]
    assert len(result["outside"]) == 7
    for key, n, hit, over, cdp in (
        ("all", 128, 88, 7, 24),
        ("at_least_30", 40, 0, 7, 24),
        ("current", 36, 9, 7, 22),
        ("opposite", 92, 79, 0, 2),
    ):
        s = stats[key]
        assert (
            s["windows"],
            s["timely_first"],
            s["outside"],
            s["cdp_at_least_30"],
        ) == (n, hit, over, cdp)
    assert stats["all"]["cdp_percent"] == 83.48
    assert stats["at_least_30"]["cdp_percent"] == 86.9051
    assert all(
        t["return_ns"] - t["exposure_ns"] == t["overrun_ns"] >= 0
        for t in result["outside"]
    )
    meta, rows, data = deepcopy(snap)
    data["events"]["b1-A-3"][0]["crossing_current"] = False
    with pytest.raises(ValueError, match="post hoc"):
        snap_contrast.report(meta, rows, data)
    data["events"]["b1-A-3"][0]["first_seq"] = None
    with pytest.raises(ValueError, match="missing"):
        snap_contrast.report(meta, rows, data)


def test_paths_sum_per_window(snap):
    _, _, stats = snap
    for run, series in stats["diagnostics"]["events"].items():
        for p, e in zip(series, stats["events"][run], strict=True):
            assert p["status"] == e["first_status"]
            for i, key in enumerate(("candidate", "first_match", "second_match")):
                t = p[key]
                if t is None:
                    assert e["first_seq" if i == 0 else key] is None
                    continue
                assert t["gap_ns"] >= 0
                assert t["wait_ns"] == sum(t["remaining_ns"].values()) + t["gap_ns"]
                assert t["return_ns"] == sum(t["capture_ns"].values()) + t["wait_ns"]
                if i == 0:
                    assert t["seq"] == e["first_seq"] and t["wait_ns"] == e["wait"]
                else:
                    assert t["return_ns"] == e[key] < e["exposure"]
                    assert t["seq"] == e["matched"][i - 1]


def test_extra_experimental_switch_across_a_whole_launch_is_invalid(snap):
    _, rows, _ = deepcopy(snap)
    for row in rows:
        if row["block"] == 0:
            assert row["arm"] == "A"
            row["switches"] = ["--disable-gpu-vsync"]
    with pytest.raises(ValueError, match="browser"):
        snap_archive.analyze(rows)


@pytest.mark.parametrize(
    "tamper",
    (
        "row_order",
        "extra",
        "timestamp",
        "schedule",
        "exit",
        "admitted",
        "cold",
        "residual",
        "unmatched",
        "automation",
        "switch",
        "active",
        "private",
        "cold_pct",
    ),
)
def test_tampering_rejected(snap, tamper):
    meta, rows, _ = deepcopy(snap)
    if tamper == "row_order":
        rows.reverse()
    elif tamper == "extra":
        rows[0]["secret"] = "unexpected"
    elif tamper == "timestamp":
        rows[3]["spans"][1]["worker"] += 0.000001
    elif tamper == "schedule":
        meta["manifest"]["schedule"][1]["kind"] = "pulse"
    elif tamper == "exit":
        meta["admission"]["outer_status"] = False
    elif tamper == "admitted":
        meta["admission"]["cold_samples"] += 1
    elif tamper == "cold":
        meta["admission"]["valid_tail_seconds"] = 29.999999
    elif tamper == "active":
        meta["admission"]["active_ms"] = 55000.000001
    elif tamper == "cold_pct":
        meta["admission"]["cold_max_busy_pct"] = 16
    elif tamper == "automation":
        rows[0]["automation"] = False
    elif tamper == "switch":
        rows[5]["switches"] = []
    elif tamper == "private":
        meta["complete"]["imports"].append("private/file.py")
    elif tamper == "residual":
        next(iter(next(iter(meta["channels"].values())).values()))[0][0][1] += 1
    else:
        meta["pixels"]["7658"]["x"] = {}
    with pytest.raises(ValueError):
        snap_archive.verify(meta, rows)
