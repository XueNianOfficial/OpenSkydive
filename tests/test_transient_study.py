"""CPU checks for the new study. Small synthetic examples are not benchmark trials."""

from copy import deepcopy
from hashlib import sha256

import cv2
import numpy as np
import pytest

from openskydive.paired.archive import ARCHIVE, archived
from openskydive.paired.evidence import digest
from openskydive.paired.pulse import SEEDS
from openskydive.paired.record import save_rgb
from openskydive.relay import ROOT
from openskydive.relay.desk import Scene, render
from openskydive.transient.followup import diagnose, feasible
from openskydive.transient.pixels import SIZE, check_images, classify, judge
from openskydive.transient.report import analyze, describe, report, timing
from openskydive.transient.review import (
    check_schedule,
    check_trial,
    endpoints,
    images_by_state,
    located,
)


def test_preregistration_and_integer_thresholds():
    values = {
        ".md": "fbd5bb7337a283d97edef0ddfad3ec89b7df8d736384c05237c6f9a68dc2ea8a",
        ".en.md": "9787ca78ff433efd2ce5f4b1f9b19516bfa015ea0149e00efc35ea9e60182f1c",
    }
    for suffix, value in values.items():
        assert (
            digest(ROOT / "research" / ("PULSE_PUBLICATION_PROTOCOL" + suffix)) == value
        )
    assert timing([29_999_999, 30_000_000, None]) == {
        "n": 2,
        "under_30_ms": 1,
        "p50_p95_ms": [30.0, 30.0],
    }
    assert timing([]) == {"n": 0, "under_30_ms": 0, "p50_p95_ms": []}
    assert describe([])["maximum_absolute_gap_ns"] is None


@pytest.mark.parametrize("seed", SEEDS)
def test_two_site_render_and_png_inventory(seed, tmp_path):
    rgb, buttons, _ = render(Scene(seed, tick=1))
    centers = [list(buttons[k]) for k in ("A", "B")]
    a, b = [np.s_[y - 28 : y + 28, x - 28 : x + 28] for x, y in centers]
    moved = rgb.copy()
    moved[a], moved[b] = rgb[b], rgb[a]
    key = save_rgb(tmp_path, rgb)
    other = save_rgb(tmp_path, moved)
    assert key == sha256(rgb).hexdigest()
    trials = [
        {
            "seed": seed,
            "expected_centers": centers,
            "captures": [{"rgb": k} for k in [key, other, key]],
        }
    ]
    pix = check_images(trials, tmp_path)
    images_by_state(trials, pix)
    items = pix[str(seed)]
    assert len(items) == 2 and items[key]["state"] == 0 and items[other]["state"] == 1
    moved[a] = rgb[a]
    assert classify(moved, rgb, centers)["state"] is None
    assert cv2.imwrite(str(tmp_path / "images" / (other + ".png")), moved[:, :, ::-1])
    with pytest.raises(ValueError, match="pixels"):
        check_images(trials, tmp_path)
    items[key]["state"] = False
    with pytest.raises(ValueError, match="two-site"):
        images_by_state(trials, pix)
    del items[key]
    with pytest.raises(ValueError, match="inventory"):
        images_by_state(trials, pix)


def test_pixel_tie_distance_and_threshold():
    exact = [8 * SIZE, 18 * SIZE]
    assert judge([exact, exact]) == 0
    assert judge([exact[::-1], exact[::-1]]) == 1
    for bad in (
        [0, 0],
        [8 * SIZE + 1, 19 * SIZE],
        [8 * SIZE, 18 * SIZE - 1],
        exact[::-1],
    ):
        assert judge([exact, bad]) is None
    for bad in (True, 0.0, -1, 256 * SIZE):
        with pytest.raises(ValueError, match="distances"):
            judge([exact, [bad, 19 * SIZE]])


def stimulus():
    return {
        "run": "fixture",
        "expected_centers": [[48, 16], [16, 16]],
        "observed_ms": 45,
        "windows": [{"state": 1, "begin": 1, "ack": 5, "until": 45}],
        "captures": [{"seq": 1, "rgb": "changed", "start": 5, "end": 15}],
        "readings": [
            {
                "seq": 1,
                "source": 1,
                "reason": "normal",
                "end": 23,
                "cells": [0],
                "scores": [0.5],
            }
        ],
        "publications": [
            {
                "seq": 1,
                "source": 1,
                "status": "published",
                "closing": False,
                "generation": 0,
                "fresh_generation": 0,
                "published_at": 24,
            }
        ],
    }


@pytest.mark.parametrize(
    "change,strict,visible,miss",
    [
        ("baseline", 1, 1, None),
        ("start", None, 1, "no_capture"),
        ("stop", None, None, "no_capture"),
        ("tiles", None, None, "no_capture"),
        ("cache", None, None, "not_encoded"),
        ("late", None, None, "late"),
        ("score", None, None, "wrong_prediction"),
        ("grid", None, None, "wrong_prediction"),
        ("terminal", None, None, "not_published_in_time"),
        ("closing", None, None, "not_published_in_time"),
        ("generation", None, None, "not_published_in_time"),
        ("equal", None, None, "not_published_in_time"),
        ("minus_one_ns", None, None, "not_published_in_time"),
        ("minus_two_ns", 1, 1, None),
    ],
)
def test_boundary_and_publication_are_distinct(change, strict, visible, miss):
    row = stimulus()
    frame = row["captures"][0]
    reading = row["readings"][0]
    pub = row["publications"][0]
    states = {"changed": {"state": 1}}
    if change == "start":
        frame["start"] = 4.999999
    if change == "stop":
        frame["end"] = 45
    if change == "tiles":
        states["changed"]["state"] = 0
    if change == "cache":
        reading["reason"] = "cache"
    if change == "late":
        reading["end"] = 45
    if change == "score":
        reading["scores"][0] = 0.4999
    if change == "grid":
        reading["cells"][0] = 1
    if change == "terminal":
        pub["status"] = "terminal_unpublished"
    if change == "closing":
        pub["closing"] = True
    if change == "generation":
        pub["fresh_generation"] = 1
    if change == "equal":
        pub["published_at"] = 45
    if change == "minus_one_ns":
        pub["published_at"] = 44.999999
    if change == "minus_two_ns":
        pub["published_at"] = 44.999998
    (event,) = endpoints(row, states)
    assert event["strict_published"] == strict
    assert event["visible_published"] == visible
    assert event["strict_publish_miss"] == miss
    if miss == "not_published_in_time":
        assert event["strict"] == 1


def test_earliest_qualified_source_and_both_grid_axes():
    row = stimulus()
    for key in ("captures", "readings", "publications"):
        row[key].append({**deepcopy(row[key][0]), "seq": 2})
    row["captures"][0]["start"] = 2
    row["captures"][1].update(start=16, end=23)
    row["readings"][1].update(source=2, end=25)
    row["publications"][1].update(source=2, published_at=26)
    (e,) = endpoints(row, {"changed": {"state": 1}})
    assert (e["visible_published"], e["strict_published"]) == (1, 2)
    assert e["strict_publish_ns"] == 21_000_000
    assert e["visible_publish_ns"] == 19_000_000
    for center, answer in [([32, 32], True), ([33, 32], False), ([32, 33], False)]:
        assert located(row["readings"][0], center) is answer


@pytest.fixture(scope="module")
def real():
    return archived("pulse03")


def test_public_results_match_frozen_private_reconstruction():
    result = report("pulse03")
    assert result["two_site_inconclusive"] == []
    assert result["formal"]["dispositions"] == {"published": 1859}
    assert result["warmup"]["dispositions"] == {"published": 79}
    assert result["formal"]["initial_reads"] == 24
    assert result["formal"]["entry_replacements"] == 18
    assert len(result["events"]) == 192
    assert all(
        e["strict"] == e["strict_published"]
        and e["visible"] == e["visible_published"]
        and e["busy"]
        for e in result["events"]
    )
    for k, n, fast, visible in [
        ("paced-40", 25, 9, 29),
        ("priority-40", 37, 30, 48),
        ("paced-75", 33, 31, 48),
        ("priority-75", 32, 25, 48),
    ]:
        arm = result["per_arm"][k]
        assert arm["reader"] == 60 and arm["windows"] == 48
        assert arm["strict_published"]["n"] == n
        assert arm["strict_published"]["under_30_ms"] == fast
        assert arm["visible_published"]["n"] == visible
    for ms, kept, delta in [("40", 48, 12), ("75", 47, -1)]:
        group = result["pairs"][ms]
        assert group["all"]["both_busy"] == 48
        assert group["matched"]["pairs"] == kept
        for sample in ("matched", "all"):
            assert group[sample]["strict_published"]["priority_minus_paced"] == delta
    (excluded,) = [item for item in result["windows"] if not item["included"]]
    assert excluded["index"] == 2 and excluded["runs"] == ["p13-paced", "p14-priority"]
    assert excluded["gap_ns"] == 1863700


def test_post_hoc_replay_keeps_real_cpu_discrepancies_and_hypotheses_separate():
    assert (
        digest(ARCHIVE / "pulse03-followup.json")
        == "20a3d293f9f1a8f863cd76b6fd4d312686ad16cab8330685a01fb70586087d46"
    )
    d = diagnose()
    assert d["post_hoc"] is True and len(d["formal_misses"]) == 65
    assert sum(e["path"] == "reused_crossing" for e in d["formal_misses"]) == 46
    v = d["replay"]
    assert v["images"] == 9 and v["all_scores_exact"] == 0
    assert (
        v["search_cell_exact"] == v["all_thresholds_exact"] == v["predictions"] == 250
    )
    assert v["all_cells_exact"] == 218 and v["changed_class_indices"] == {"13": 32}
    x = d["per_arm"]["priority-40"]["hypotheses"]
    assert x["next_frame"]["4"] == {"in_window": 10, "also_under_30_ms": 0}
    assert x["new_capture"]["4"]["in_window"] == 0
    assert not feasible(None, 0)
    b = {"strict_source": True, "remaining_ns": 4_000_001, "delay_ns": 26_000_000}
    assert not feasible(b, 4)
    b["remaining_ns"] += 1
    assert feasible(b, 4) and not feasible(b, 4, before_30=True)
    b["delay_ns"] -= 1
    assert feasible(b, 4, before_30=True)


@pytest.mark.parametrize(
    "change",
    [
        "source",
        "order",
        "schema",
        "warmup",
        "pressure",
        "clock",
        "environment",
        "scope",
    ],
)
def test_no_silent_schedule_drift(real, change):
    meta = deepcopy(real[0])
    m = meta["manifest"]
    if change == "source":
        m["sources"]["openskydive/paired/run.py"] = "0" * 64
    if change == "order":
        m["order"].reverse()
    if change == "schema":
        m["order"][0]["publication_audit"] = 1
    if change == "warmup":
        meta["warmup_trials"].clear()
    if change == "pressure":
        m["idle"][-3][1] = 16
    if change == "clock":
        m["idle"][-7][0] = -29.99
    if change == "environment":
        m["packages"]["unexpected"] = "value"
    if change == "scope":
        m["scope"] = "other"
    with pytest.raises(ValueError):
        check_schedule(meta, real[1])


@pytest.mark.parametrize(
    "change",
    [
        "extra_read",
        "missing_read",
        "generation",
        "min",
        "prefix",
        "reordered",
        "late_goal",
        "entry",
        "terminal",
        "closing",
        "busy",
        "source",
        "lifecycle",
        "language",
        "site",
        "telemetry",
    ],
)
def test_actual_v2_mutations(real, change):
    r = deepcopy(real[1][0])
    d = r["decoding"][0]
    if change == "extra_read":
        r["reads"].append(r["reads"][0].copy())
    if change == "missing_read":
        r["reads"].clear()
    if change == "generation":
        r["publications"][-1]["fresh_generation"] = 1
    if change == "min":
        r["reads"][0]["min_seq"] = False
    if change == "prefix":
        d["prefixes"].pop()
    if change == "reordered":
        d["published"][0][0] = d["published"][1][0] + 1
    if change == "late_goal":
        r["demands"][0][0] = r["observed_ms"] + 1
    if change == "entry":
        r["readings"][2]["entry_seq"] = 1
    if change == "terminal":
        pub = r["publications"][-1]
        del pub["published_at"]
        pub.update(
            status="terminal_unpublished",
            closing=True,
            terminal_reason="closing",
            terminal_at=r["observed_ms"] + 2,
        )
    if change == "closing":
        r["publications"][-1]["closing"] = True
    if change == "busy":
        r["timings"]["board"][0][1] = True
    if change == "source":
        r["publications"][1]["source"] = 2
    if change == "lifecycle":
        r["publications"][-1]["published_at"] = r["observed_ms"] + 1
    if change == "language":
        d["prompt"] += "!"
    if change == "site":
        r["expected_centers"].reverse()
    if change == "telemetry":
        r["timings"]["board"].clear()
    with pytest.raises(ValueError):
        check_trial(r)


def test_altered_window_and_missing_labels_cannot_change_the_archive(real):
    m, rows, prior = real
    pixels = report("pulse03")["pixels"]
    bad = deepcopy(prior)
    bad["events"][0]["strict_published"] = None
    with pytest.raises(ValueError):
        analyze(m, rows, bad, pixels)
    wrong = deepcopy(pixels)
    key = rows[0]["captures"][0]["rgb"]
    wrong["7650"][key]["state"] = True
    with pytest.raises(ValueError):
        analyze(m, rows, prior, wrong)


@pytest.mark.parametrize(
    "part",
    [
        "metadata",
        "startup",
        "cold",
        "private",
        "fields",
        "busy",
        "score",
        "flag",
        "before_background",
        "wait",
        "unknown",
        "demand",
        "stamp",
        "peak",
    ],
)
def test_passive_archive_supplementary_checks(part, real):
    m, rows, _ = real
    m = deepcopy(m)
    r = m["warmup_trials"][0]
    if part == "metadata":
        m["local_path"] = "private"
    if part == "startup":
        m["startup"]["machine"] = "private"
    if part == "cold":
        m["startup"]["raw"] = ["different"]
    if part == "private":
        r["workdir"] = "private"
    if part == "fields":
        r["readings"][1]["file"] = "private"
    if part == "busy":
        next(o for o in r["readings"] if o["goal_at_entry"])["busy_at_entry"] = False
    if part == "score":
        r["readings"][0]["scores"][0] = True
    if part == "flag":
        r["windows"][0]["state"] = True
    if part == "before_background":
        r["background_at"] = r["demands"][0][0]
    if part == "wait":
        r["background_at"] = r["windows"][0]["begin"]
    if part == "unknown":
        r["timings"]["reader"][0]["pid"] = "private"
    if part == "demand":
        r["readings"][0]["goal_at_entry"] = "A"
    if part == "stamp":
        r["captures"][0]["start"] = False
    if part == "peak":
        r["timings"]["peak_alloc_mib"] = float("inf")
    with pytest.raises(ValueError):
        check_schedule(m, rows)
