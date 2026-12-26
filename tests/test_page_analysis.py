"""Deadline, time, worker and audit checks for the registered two-wave page study."""

from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256

import pytest

from openskydive.duplex.device_overlap_audit import typed_equal
from openskydive.overlap.proof import private
from openskydive.page_study import (
    archive,
    diagnostics,
    evidence,
    metrics,
    paths,
    plan,
    reference,
    replay,
)
from openskydive.paired.evidence import digest
from openskydive.stripe_study.timing import MS


def item(issue, *, ok=True, accepted=96):
    return {
        "correct": ok,
        "from_query": {
            "first_issue": issue,
            "open_issue": issue,
            "verified_open": None if accepted is None else accepted * MS,
            "query_end": 100 * MS,
        },
    }


def test_strict_deadline_correctness_and_missing_events():
    good = item(30 * MS - 1)
    at = item(30 * MS)
    wrong = item(20 * MS, ok=False)
    absent = item(None, accepted=None)
    assert metrics.primary(good)
    assert not any(metrics.primary(x) for x in (at, wrong, absent))
    c = metrics.contrast([(good, good), (good, absent), (at, good), (wrong, at)])
    assert (c["both"], c["H_only"], c["P4_only"], c["neither"]) == (1, 1, 1, 1)
    assert c["paired"]["first_issue"]["measured"] == 3
    assert c["paired"]["first_issue"]["median_ms"] == 0
    assert metrics.stats([30 * MS - 1, 30 * MS, None]) == {
        "total": 3,
        "measured": 2,
        "under_30_ms": 1,
        "p50": 29.9999995,
        "p95": 29.99999995,
        "min": 29.999999,
        "max": 30.0,
    }


def passing_trial():
    table = {i: (item(30 * MS), item(29 * MS, accepted=98)) for i in range(528)}
    pooled = metrics.contrast(table.values())
    strata = {}
    for w in ("wave1", "wave2"):
        strata[w] = {"gain": 12}
        for i in range(6):
            k = w + "_" + str(416332 + i)
            strata[k] = {"paired": {"first_issue": {"median_ms": -int(i < 4)}}}
    arms = {
        arm: {
            "counts": {
                "queries": 528,
                "clicks": 528,
                "jobs": 264,
                "jobs_passed": 264,
                "wrong_or_extra_visits": 0,
                "incorrect_commits": 0,
                "missed_commits": 0,
                "stale_reads": 0,
                "invalid_dispatches": 0,
            },
            "primary": pooled[arm],
            "visual_cost": {"cycles": 100 if arm == "H" else 250},
        }
        for arm in plan.ARMS
    }
    return table, {"pooled": pooled, "strata": strata}, arms


def test_equality_at_decision_thresholds():
    table, comparison, arms = passing_trial()
    comparison["pooled"]["gain"] = 24
    result = metrics.decide(table, comparison, arms, True)
    assert result["candidate"] == "P4"
    assert result["failed"] == []
    assert result["layout_wins"] == {"wave1": 4, "wave2": 4}
    assert result["cycle_ratio"] == 2.5
    assert result["quantile_differences_ms"]["verified_p50"] == 2


@pytest.mark.parametrize(
    "gate",
    [
        "equivalence",
        "pooled_gain",
        "wave1_gain",
        "wave2_gain",
        "wave1_layouts",
        "wave2_layouts",
        "first_median",
        "first_p95",
        "verified_p50",
        "verified_p95",
        "cycles",
    ],
)
def test_any_missed_gate_keeps_h(gate):
    table, comp, arms = passing_trial()
    if gate == "pooled_gain":
        comp["pooled"]["gain"] = 23
    elif gate.endswith("_gain"):
        comp["strata"][gate[:5]]["gain"] = 0
    elif gate.endswith("_layouts"):
        layout = comp["strata"][gate[:5] + "_416332"]
        layout["paired"]["first_issue"]["median_ms"] = 0
    elif gate == "first_median":
        comp["pooled"]["paired"]["first_issue"]["median_ms"] = -0.9999995
    elif gate == "first_p95":
        for i in range(28):
            table[i][1]["from_query"]["first_issue"] = 31 * MS + 1
    elif gate == "verified_p50":
        for pair in table.values():
            pair[1]["from_query"]["verified_open"] += 1
    elif gate == "verified_p95":
        for i in range(28):
            table[i][1]["from_query"]["verified_open"] = 101 * MS + 1
    elif gate == "cycles":
        arms["P4"]["visual_cost"]["cycles"] = 251
    decision = metrics.decide(table, comp, arms, gate != "equivalence")
    assert decision["candidate"] == "H"
    assert decision["failed"] == [gate]


@pytest.mark.parametrize("arm", plan.ARMS)
@pytest.mark.parametrize(
    "field",
    [
        "queries",
        "clicks",
        "jobs",
        "jobs_passed",
        "wrong_or_extra_visits",
        "incorrect_commits",
        "missed_commits",
        "stale_reads",
        "invalid_dispatches",
    ],
)
def test_either_arm_needs_all_original_outcomes(arm, field):
    table, comparison, arms = passing_trial()
    arms[arm]["counts"][field] = 1
    result = metrics.decide(table, comparison, arms, True)
    assert result["failed"] == [arm + "_outcomes"]
    assert result["candidate"] == "H"


def test_equivalence_checks_components_and_decisions():
    x = Counter()
    reference.vectors(x, [[0.5, 0.499999]], [[0.499999, 0.5]], 2)
    assert x["above_limit"] == 0
    assert x["argmax_changes"] == 1
    assert x["flag_changes"] == 2
    reference.vectors(x, [[0.49, 0.48]], [[0.4999, 0.48]], 2)
    assert x["above_limit"] == 1
    assert x["argmax_changes"] == 1
    for bad in (True, "0.0", float("nan"), float("inf")):
        with pytest.raises(ValueError):
            reference.vectors(x, [[bad, 0.0]], [[0.0, 0.0]], 2)
    with pytest.raises(ValueError):
        reference.vectors(x, [], [[0.0, 0.0]], 2)


def test_projected_grid_errors_require_finite_consistent_counts():
    entry = ["1" * 64, "b" * 64, 0.0001, 1, 0]
    assert reference.grid_errors([entry]) == {tuple(entry[:2]): entry[2:]}
    for bad in (
        [entry, entry],
        [[entry[0], entry[0], *entry[2:]]],
        [[*entry[:2], 0.000101, 1, 0]],
        [[*entry[:2], 0.0001, 0, 1]],
        [[*entry[:2], float("nan"), 1, 1]],
        [[*entry[:2], 0.0, True, 0]],
    ):
        with pytest.raises(ValueError):
            reference.grid_errors(bad)


def test_latest_read_cannot_lag_a_newer_live_signal():
    first = {
        "published_at": 5.0,
        "source": 1,
        "seq": 1,
        "generation": 4,
        "signal_generation": 4,
        "reason": "normal",
    }
    second = {**first, "published_at": 6.0, "seq": 2, "reason": "cache"}
    read = {"end": 5.99, "seq": 1, "source": 1, "generation": 4}
    row = {
        "readings": [first, second],
        "reads": [read],
        "rejects": [{**read, "seq": 2, "end": 7.0}],
        "producer_end": {"closing_at": 7.0},
    }
    evidence.latest(row)
    read["end"] = 6.0
    with pytest.raises(ValueError, match="latest live publication"):
        evidence.latest(row)
    read["seq"] = 2
    evidence.latest(row)
    row["rejects"][0]["end"] += 0.000001
    with pytest.raises(ValueError, match="latest live publication"):
        evidence.latest(row)


@pytest.fixture(scope="module")
def published():
    assert digest(archive.RAW) == archive.RAW_SHA
    assert digest(archive.REPORT) == archive.REPORT_SHA
    header, records = archive.contents(archive.RAW)
    batches, result = archive.statistics(header, records)
    assert typed_equal(
        private(archive.REPORT), {"archive_sha256": archive.RAW_SHA, **result}
    )
    return header, records, batches, result


def test_original_endpoints_and_model_projections(published):
    header, records, batches, result = published
    assert len(header["waves"]) == 2 and len(records) == len(batches) == 24
    d = result["decision"]
    assert d["failed"] == ["pooled_gain", "wave2_layouts", "first_median"]
    assert d["candidate"] == "H" and d["layout_wins"] == {"wave1": 5, "wave2": 3}
    c = result["P4_vs_H"]
    assert c["different_routes"] == c["missing_either_dispatch"] == 0
    assert c["differences"] == [] and set(c["exactly_equal"].values()) == {528}
    pooled = c["pooled"]
    assert [pooled[k] for k in ("both", "H_only", "P4_only", "neither")] == [
        47,
        88,
        109,
        284,
    ]
    assert pooled["gain"] == 21
    assert pooled["paired"]["first_issue"]["median_ms"] == -0.2157
    for arm, primary, calls, cycles in (
        ("H", 135, 5967, 198096582353),
        ("P4", 156, 5680, 357448379934),
    ):
        summary = result["arms"][arm]
        assert summary["primary"] == primary
        assert summary["visual_cost"]["cycles"] == cycles
        assert summary["counts"]["jobs_passed"] == 264 and summary["correct"] == 528
        assert summary["from_query_ms"]["verified_open"]["under_30_ms"] == 0
        assert summary["first_read"]["boundary_skipped"] == 0
        checked = result["model_checks"][arm]
        assert checked["equivalent"] and checked["distinct_rgb"] == 328
        counts = checked["counts"]
        assert counts["reader"]["predictions"] == calls
        assert counts["reader"]["grid_byte_matches"] == calls
        assert counts["reader"]["goal_checks"] == 12 * calls
        assert counts["actual_locations"]["items"] == 692
        assert counts["save_goals"]["items"] == 240
        assert counts["blocked_goals"]["items"] == 24
        assert counts["candidate"]["discarded"] == 24
        assert counts["candidate"]["committed"] == 48
        assert counts["dictionary"]["items"] == 1368
        assert all(c.get("peak", 0) == 0 for c in counts.values())


@pytest.mark.parametrize(
    "key",
    [
        "outer",
        "preflight",
        "guard",
        "during",
        "batches",
        "complete",
        "order",
        "extra",
    ],
)
def test_wave_integrity_and_order(published, key):
    header = deepcopy(published[0])
    w = header["waves"][1]
    if key == "outer":
        w["outer"]["status"] = False
    elif key == "preflight":
        w["preflight"]["settings"]["edge"] += "0"
    elif key == "guard":
        w["guard"]["samples"][0][1] += 1
    elif key == "during":
        w["during"][0][1] += 1
    elif key == "batches":
        w["complete"]["batches"].pop("rpage13")
    elif key == "complete":
        w["complete"]["batches"]["rpage13"]["console.log"] = "0" * 64
    elif key == "order":
        header["waves"].reverse()
    else:
        w["extra"] = True
    with pytest.raises(ValueError):
        archive.validate_header(header)


@pytest.mark.parametrize(
    "key",
    ["process", "treatment", "grid", "session_order", "times", "source", "extra"],
)
def test_process_link_rejects_wrong_bytes(published, key):
    header, records, *_ = published
    wave = header["waves"][0]
    process, meta, rows, _ = deepcopy(records["rpage01"])
    if key == "process":
        process["launch"]["threads"] = True
    elif key == "treatment":
        meta["manifest"]["reader_partition"]["arm"] = "P4"
    elif key == "grid":
        meta["postflight"]["grid_index"][rows[0]["run"]][0] = "f" * 64
    elif key == "session_order":
        rows.reverse()
    elif key == "times":
        rows[0]["queries"][0]["start"] += 0.0001
    elif key == "source":
        rows[0]["reads"][0]["source"] += 1
    else:
        meta["extra"] = True
    with pytest.raises(ValueError):
        evidence.verify_batch(
            "rpage01",
            wave,
            process,
            meta,
            rows,
            evidence.stamp(wave["guard"]["admitted"]),
        )


def test_wait_uses_sent_and_updated_minimum_without_summing_overlaps(published):
    r = published[2]["rpage01"][1][0]
    a = next(a for a in r["actions"] if len(a["checks"]) > 1)
    record = paths.Path(r).action(a)
    checks = record["checks"]
    assert checks[0]["verdict"] == "wait"
    assert checks[-1]["verdict"] == "accept"
    assert len({c["read"]["origin"] for c in checks}) == 1
    assert all(sum(c["parts"].values()) == c["at"] - record["issue"] for c in checks)
    assert checks[-1]["read"]["boundary_eligible"] > checks[0]["read"]["seq"]
    assert checks[-1]["read"]["skipped"] > checks[-1]["read"]["boundary_skipped"]


def test_query_without_issue_cannot_acquire_a_later_action(published):
    _, rows, result = published[2]["rpage01"]
    r = deepcopy(rows[0])
    q = r["queries"][0]
    q["action_end"] = q["first_action"]
    score = {**result["runs"][r["run"]]["jobs"][0], "navigation": [False, True]}
    record = paths.Path(r).query(0, score)
    assert record["first"] == "missing" and record["route"] == []
    assert record["first_parts"] is None and record["accepted_parts"] is None
    assert all(
        record["from_query"][k] is None
        for k in ("first_issue", "open_issue", "open_return", "verified_open")
    )
    assert not metrics.primary(record)


def test_downstream_mismatch_is_a_failure_even_when_argmax_matches(published):
    _, meta, rows, ref = published[1]["rpage01"]
    ref = deepcopy(ref)
    run = rows[0]["run"]
    vector = ref["sessions"][run]["downstream"]["candidate"][0]
    vector[vector.index(max(vector))] += 0.1
    counts = defaultdict(Counter)
    reference.compare_batch(meta, rows, ref, counts, defaultdict(set))
    assert counts["candidate"]["above_limit"] == 1
    assert counts["candidate"]["argmax_changes"] == 0
    assert not reference.equivalent(counts)


def test_missing_reference_rejected_even_on_identical_pixels(published):
    _, meta, rows, ref = published[1]["rpage02"]
    ref = deepcopy(ref)
    ref["sessions"][rows[0]["run"]]["sequence"].pop()
    with pytest.raises(ValueError):
        reference.compare_batch(meta, rows, ref, defaultdict(Counter), defaultdict(set))


@pytest.mark.parametrize("kind", ["score", "cell", "extra", "nonfinite"])
def test_same_grid_needs_identical_complete_outputs(published, kind):
    _, meta, rows, ref = published[1]["rpage02"]
    ref = deepcopy(ref)
    entry = next(iter(ref["views"].values()))
    if kind == "score":
        entry["scores"][0] = 0.25
    elif kind == "cell":
        entry["cells"][0] = (entry["cells"][0] + 1) % 540
    elif kind == "extra":
        ref["views"]["0" * 64] = deepcopy(entry)
    else:
        entry["scores"][0] = float("nan")
    with pytest.raises(ValueError):
        reference.compare_batch(meta, rows, ref, defaultdict(Counter), defaultdict(set))


def test_private_grid_rejects_altered_bytes_and_nonfinite_values(tmp_path):
    folder = tmp_path / "grids"
    folder.mkdir()
    data = bytes(30 * 18 * 30 * 4)
    key = sha256(data).hexdigest()
    grid = folder / (key + ".f32")
    grid.write_bytes(data)
    assert reference.original_grid(tmp_path, key).shape == (1, 30, 18, 30)
    bad = b"\x00\x00\x80\x7f" + data[4:]
    grid.write_bytes(bad)
    with pytest.raises(ValueError, match="wrong saved grid"):
        reference.original_grid(tmp_path, key)
    key = sha256(bad).hexdigest()
    (folder / (key + ".f32")).write_bytes(bad)
    with pytest.raises(ValueError, match="nonfinite original grid"):
        reference.original_grid(tmp_path, key)


@pytest.mark.parametrize("direction", ["after_close", "old_generation", "source"])
def test_real_read_needs_live_generation_and_source(published, direction):
    meta, rows, _ = published[2]["rpage01"]
    row = deepcopy(rows[0])
    read = row["reads"][-1]
    if direction == "after_close":
        row["producer_end"]["closing_at"] = read["end"] - 0.0001
    elif direction == "old_generation":
        read["generation"] -= 1
    else:
        read["source"] -= 1
    with pytest.raises(ValueError, match="latest live publication"):
        evidence.latest(row)
    with pytest.raises(ValueError):
        archive.check(meta, [row, rows[1]])


def test_posthoc_decomposition_and_long_calls(published):
    result = diagnostics.report(published[2])
    assert result["same_as_offline_set"] and result["rgb"] == 328
    group = result["serial_captures"]["all"]
    assert group["classification"] == {
        "faster": 286,
        "wait_covers_gain": 172,
        "wait_and_capture_cover_gain": 65,
        "other": 5,
    }
    assert group["intervening_H_P4"] == {"1:1": 439, "1:2": 1, "2:1": 87, "2:2": 1}
    for v in result["serial_captures"].values():
        t = v["times_ms"]
        assert t["reader"]["paired"]["P4_faster"] == v["n"]
        assert t["start_to_issue"]["sum_delta_ns"] == sum(
            t[k]["sum_delta_ns"] for k in ("wait", "capture", "reader", "rest")
        )
    tails = result["tails"]
    assert tails["H"]["long_calls"] == 0
    cases = tails["P4"]["cases"]
    assert len({r["batch"] for r in cases}) == len(cases) == 12
    assert all(r["session_in_batch"] == 2 and not r["initial"] for r in cases)
    assert all(r["adjacent"]["overlap_ns"] > 0 for r in cases)
    assert Counter(tuple(d[1:]) for r in cases for d in r["actions"]) == {
        ("save", "issue"): 3,
        ("save", "draft"): 1,
        ("open", "accept"): 1,
        ("page", "issue"): 1,
    }
    assert sum(bool(r["query_overlap"]) for r in cases) == 5
    for arm, used, overlap in (("H", 5, 7), ("P4", 3, 10)):
        slow = tails[arm]["long_captures"]
        assert slow["first"] == slow["later"] == 12
        assert slow["later_used"] == used and slow["later_overlaps_query"] == overlap
        assert all(r["session_in_batch"] == 1 for r in slow["cases"])
        assert len({r["batch"] for r in slow["cases"] if r["seq"] > 1}) == 12


def test_long_capture_spans_two_queries_but_is_never_consumed(published):
    row = published[2]["rpage23"][1][0]
    first, later = diagnostics.slow_captures("rpage23", 1, row)
    assert first["seq"] == 1
    assert later["seq"] == 57 and later["capture_ns"] == 124_123_500
    assert later["used_by"] == later["actions"] == later["commands"] == []
    left, right = later["query_overlap"]
    assert (left["query"], right["query"]) == (2, 3)
    assert right["slices_ns"] == [["before_open", 117_900_100]]
    shared = sum(t for q in (left, right) for _, t in q["slices_ns"])
    assert 0 < shared < later["capture_ns"]


def test_serial_phase_needs_immediately_previous_consumed_source(published):
    _, rows, score = published[2]["rpage01"]
    r = deepcopy(rows[0])
    q = paths.Path(r).query(0, score["runs"][r["run"]]["jobs"][0])
    i = next(i for i, v in enumerate(r["reads"]) if v["seq"] == q["reads"][0]["seq"])
    r["reads"].pop(i - 1)
    with pytest.raises(ValueError, match="immediately preceding read"):
        diagnostics.phase(paths.Path(r), 0, q)


def test_replay_round_trip_per_observation(published):
    batches, result = published[2:]
    data, keys = replay.payload(batches, result)
    assert len(keys) == len(data["outputs"]) == 328
    assert len(data["pairs"]) == 528 and len(data["sessions"]) == 48
    for batch, (_, rows, _) in batches.items():
        for row in rows:
            shown = data["sessions"][batch + "/" + row["run"]]
            for obs, orig in zip(shown["readings"], row["readings"], strict=True):
                obs = obs.copy()
                if "grid" in obs:
                    obs["scores"], obs["cells"] = data["outputs"][obs.pop("grid")]
                assert obs == orig


def test_exclusive_offline_bundle_and_escaping(tmp_path):
    files = {"index.html": replay.html({"label": "</script>α"}), "images/test": b"x"}
    assert b"</script>\xce\xb1" not in files["index.html"]
    path = tmp_path / "viewer"
    info = replay.bundle(path, files, create=True)
    assert replay.bundle(path, files) == info
    with pytest.raises(FileExistsError):
        replay.bundle(path, files, create=True)
    (path / "images" / "test").write_bytes(b"y")
    with pytest.raises(ValueError, match="mismatch"):
        replay.bundle(path, files)


def test_archive_never_replaces_files(tmp_path):
    for name in ("raw", "report"):
        (tmp_path / name).write_bytes(b"evidence")
        with pytest.raises(ValueError, match="occupied"):
            archive.create_archive(tmp_path / "raw", tmp_path / "report")
        assert (tmp_path / name).read_bytes() == b"evidence"
        (tmp_path / name).unlink()
