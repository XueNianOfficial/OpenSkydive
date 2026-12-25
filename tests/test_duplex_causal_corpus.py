"""Synthetic fixtures for the offline causal validator; no native IO."""
from __future__ import annotations

import copy
import hashlib
import struct
import sys
import zlib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from duplex_causal_corpus import audit, validate_record, InvalidRecord


def state(**kwargs):
    return {"active_app": "settings", "state": "ready", "modal_active": False,
            "settings_toggles": {"toggle_sync": False}, **kwargs}


def record(kind="click", target="toggle_sync", expected=None, before=None,
           after=None, events=None, family=0, ordinal=0):
    b = copy.deepcopy(before if before is not None else state())
    a = copy.deepcopy(after if after is not None else state(settings_toggles={"toggle_sync": True}))
    delta = copy.deepcopy(events if events is not None else
                          [{"kind": "toggle", "target": "toggle_sync", "value": True, "outcome": "applied"}])
    b["event_log"] = [{"kind": "open", "app": b["active_app"], "outcome": "applied"}]
    a["event_log"] = b["event_log"] + delta
    return {
        "run_id": f"run{family}", "episode_id": f"episode{family}",
        "layout_family": f"layout{family}", "font_family": f"font{family}",
        "seed_family": f"seed{family}", "ordinal": ordinal,
        "capture_backend": "owned_hwnd_printwindow",
        "command": {"epoch": 1, "kind": kind, "target": target,
                    "expected": expected if expected is not None else {"toggle_value": True},
                    "xy": [100, 100]},
        "before": {"frame_id": f"pre{family}-{ordinal}", "seq": 2, "capture_start_ms": 1,
                   "capture_end_ms": 2},
        "after": {"frame_id": f"post{family}-{ordinal}", "seq": 3, "capture_start_ms": 6,
                  "capture_end_ms": 7, "prediction_source_seq": 3, "prediction_source_start_ms": 6,
                  "cached": False},
        "dispatch": {"returned_ms": 5, "dispatched": True, "safety_blocked": False,
                     "interrupted": False, "paused_by_user": False,
                     "input_events": [{"type": "mouse_move", "issued_at": 3, "at": 3.1, "count": 1},
                                      {"type": "mouse_down", "issued_at": 3.5, "at": 3.6, "count": 1},
                                      {"type": "mouse_up", "issued_at": 4, "at": 4.1, "count": 1}]},
        "oracle": {"isolated_window": True, "settled": True,
                   "before_sample_ms": 2.5, "after_sample_ms": 7.2,
                   "before": b, "after": a, "event_delta": delta},
    }


def test_toggle_counterfactual_and_duplicate():
    exact = validate_record(record())
    assert exact["effect"] == "applied_exact" and exact["verifier_verdict"] == "accept"
    dropped = validate_record(record(after=state(), events=[{"kind": "toggle", "target": "toggle_sync", "outcome": "ignored"}]))
    assert dropped["effect"] == "not_applied" and dropped["verifier_verdict"] == "retry"
    wrong = validate_record(record(events=[
        {"kind": "toggle", "target": "toggle_sync", "value": True, "outcome": "applied"},
        {"kind": "toggle", "target": "toggle_sync", "value": False, "outcome": "applied"},
    ]))
    assert wrong["effect"] == "wrong_or_partial_effect" and wrong["verifier_verdict"] is None


def test_slider_requested_value_changes_label_for_identical_oracle():
    b = state(active_app="calc", slider_percent=20)
    a = state(active_app="calc", slider_percent=62)
    delta = [{"kind": "slider_drag", "percent": 62, "outcome": "applied"}]
    ok = validate_record(record("drag", "slider_knob", {"percent": 60, "tolerance": 2}, b, a, delta))
    bad = validate_record(record("drag", "slider_knob", {"percent": 80, "tolerance": 2}, b, a, delta))
    assert ok["verifier_verdict"] == "accept"
    assert bad["effect"] == "wrong_or_partial_effect" and bad["verifier_verdict"] is None


def test_save_one_char_truncation_never_accepts_or_requests_retry():
    b = state(active_app="notes", notes_by_app={"notes": ""})
    a = state(active_app="notes", notes_by_app={"notes": "abc"}, state="saved")
    delta = [{"kind": "save", "app": "notes", "text": "abc", "outcome": "applied", "truncated": False}]
    ok = validate_record(record("type", "notes_save", {"app": "notes", "phase": "save", "text": "abc"}, b, a, delta))
    wrong = validate_record(record("type", "notes_save", {"app": "notes", "phase": "save", "text": "abcd"}, b, a, delta))
    assert ok["effect"] == "applied_exact"
    assert wrong["effect"] == "wrong_or_partial_effect" and wrong["verifier_verdict"] is None


def test_calc_digit_double_effect_rejected():
    b = state(active_app="calc", calc_expr="1", calc_value="1")
    a = state(active_app="calc", calc_expr="12", calc_value="12")
    good_event = {"kind": "calc_key", "key": "calc_2", "expr": "12", "value": "12", "outcome": "applied"}
    ok = validate_record(record("click", "calc_2", {"calc_expr": "12"}, b, a, [good_event]))
    bad = validate_record(record("click", "calc_2", {"calc_expr": "12"}, b, a, [good_event, good_event]))
    assert ok["verifier_verdict"] == "accept"
    assert bad["effect"] == "wrong_or_partial_effect" and bad["verifier_verdict"] is None


def test_modal_pending_wrong_focus_and_invalid_precondition():
    b = state(active_app="notes")
    modal = state(active_app="notes", state="modal", modal_active=True)
    rm = record("click", "app_calc", {"app": "calc"}, b, modal, [])
    assert validate_record(rm)["verifier_verdict"] == "dismiss_modal"
    busy = state(active_app="notes", state="busy")
    rw = record("click", "app_calc", {"app": "calc"}, b, busy, [])
    rw["oracle"]["settled"] = False
    assert validate_record(rw)["verifier_verdict"] == "wait"
    app_wrong = state(active_app="files")
    rr = record("click", "app_calc", {"app": "calc"}, b, app_wrong,
                [{"kind": "open", "app": "files", "redirected": True, "outcome": "applied"}])
    assert validate_record(rr)["effect"] == "wrong_or_partial_effect"
    r_invalid = record("click", "app_calc", {"app": "calc"}, modal, state(active_app="calc"),
                       [{"kind": "open", "app": "calc", "outcome": "applied"}])
    assert validate_record(r_invalid)["verifier_verdict"] is None


@pytest.mark.parametrize("mutation,reason", [
    (lambda r: r["after"].update(cached=True), "stale_or_unverified_post_encoding"),
    (lambda r: r["after"].update(capture_start_ms=5), "noncausal_capture_order"),
    (lambda r: r["after"].update(prediction_source_seq=2), "stale_or_unverified_post_encoding"),
    (lambda r: r["dispatch"].update(input_events=[{"type": "mouse_move", "issued_at": 3, "at": 4, "count": 1}]),
     "no_accepted_semantic_press"),
    (lambda r: r["oracle"]["after"].update(event_log=[]), "oracle_event_delta_not_exact_suffix"),
    (lambda r: r["oracle"].update(after_sample_ms=6.1), "oracle_sampling_out_of_order"),
    (lambda r: r.update(capture_backend="raw_desktop"), "unapproved_capture_backend"),
])
def test_invalid_provenance(mutation, reason):
    r = record()
    mutation(r)
    with pytest.raises(InvalidRecord, match=reason):
        validate_record(r)


def test_cancelled_partial_later_input_confounds_prior_action():
    prior, following = record(), record(ordinal=1)
    following["dispatch"]["interrupted"] = True
    report, _, _ = audit([prior, following])
    assert report["causally_checked"] == 0
    assert report["excluded"]["blocked_or_interrupted_or_no_dispatch"] == 1
    assert report["excluded"]["overlap_or_unknown_next_action"] == 1


def png_bytes():
    # Pure test fixture: valid 960x600 8-bit RGB black image.
    def chunk(tag, value):
        return struct.pack(">I", len(value)) + tag + value + struct.pack(">I", zlib.crc32(tag + value) & 0xffffffff)
    ihdr = struct.pack(">IIBBBBB", 960, 600, 8, 2, 0, 0, 0)
    data = zlib.compress((b"\0" * (960 * 3 + 1)) * 600)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", data) + chunk(b"IEND", b"")


def add_rgb(r, tmp_path):
    dat = png_bytes()
    fname = r["before"]["frame_id"] + ".png"
    (tmp_path / fname).write_bytes(dat)
    digest = hashlib.sha256(dat).hexdigest()
    # Identical pixels can be deduplicated while frame IDs and timings differ.
    r["before"].update(rgb_relpath=fname, sha256=digest)
    r["after"].update(rgb_relpath=fname, sha256=digest)


def test_group_holdout_and_oracle_separation(tmp_path):
    records = [record(family=i) for i in range(3)]
    for r in records:
        add_rgb(r, tmp_path)
    report, inputs, labels = audit(records, tmp_path)
    assert report["exported_pairs"] == 3
    assert len(inputs) == len(labels) == 3
    assert {i["split"] for i in inputs} == {"train", "validation", "holdout"}
    assert all("oracle" not in i and "verifier_verdict" not in i and "effect" not in i for i in inputs)
    assert all(i["before_rgb"] and i["after_rgb"] for i in inputs)
    assert {x["effect"] for x in labels} == {"applied_exact"}
    # Shared font creates a connected component: cannot claim a strict heldout split.
    for r in records:
        r["font_family"] = "same_font"
    report, inputs, labels = audit(records, tmp_path)
    assert report["visual_trainable_before_split"] == 3 and report["exported_pairs"] == 0
    assert report["disjoint_group_split"]["status"] == "insufficient_disjoint_components"


def test_no_images_trace_only_and_no_path_traversal(tmp_path):
    r = record()
    report, features, labels = audit([r], tmp_path)
    assert report["causally_checked"] == 1 and report["visual_trainable_before_split"] == 0
    assert not features and not labels
    r["before"]["rgb_relpath"] = "../foreign.png"
    report, _, _ = audit([r], tmp_path)
    assert report["excluded"]["unsafe_rgb_relative_path"] == 1
