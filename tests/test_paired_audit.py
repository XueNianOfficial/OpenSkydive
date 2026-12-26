"""Offline regressions using published virtual-page evidence; no model or GPU."""

from copy import deepcopy

import pytest

from openskydive.paired.archive import archived
from openskydive.paired.audit import stale_reads, verify_design, verify_trial
from openskydive.paired.evidence import run_path
from openskydive.paired.pulse_audit import archived_pulses, verify_pulse_design


@pytest.fixture(scope="module")
def pilot():
    _, rows, summary = archived("pilot01")
    assert summary["n"] == 16
    return {row["run"]: row for row in rows}


def test_draft_and_truncated_receipt_are_distinct(pilot):
    row = pilot["r01-c022-priority"]
    first, second = row["actions"][1:]
    assert (
        first["checks"][0]["mismatch"] > 0.5
        and first["checks"][0]["verdict"] == "retry"
    )
    assert (
        second["checks"][0]["mismatch"] < 0.5
        and second["checks"][0]["verdict"] == "accept"
    )
    assert row["success"] and not row["strict"] and stale_reads(row) == 0


@pytest.mark.parametrize("field", ["generation", "min_seq", "boundary", "source"])
def test_old_evidence_cannot_be_relabelled(pilot, field):
    row = deepcopy(pilot["r01-c022-priority"])
    row["reads"][-1][field] += 1_000_000
    assert stale_reads(row) == 1
    with pytest.raises(ValueError, match="stale"):
        verify_trial(row)


@pytest.mark.parametrize(
    ("location", "error"),
    [
        ("action", "invalidation"),
        ("effect", "effect probabilities"),
        ("receipt", "receipt mismatch"),
        ("score", "score mismatch"),
        ("cuda", "CUDA reader count"),
        ("decode", "decode mismatch"),
    ],
)
def test_corrupt_trial_cannot_pass(pilot, location, error):
    row = deepcopy(pilot["r01-c022-priority"])
    if location == "action":
        row["requests"][0]["invalidated_at"] = 0.1
    elif location == "effect":
        row["effects"][0]["raw"] = [0.1, 0.2, 0.7]
    elif location == "receipt":
        row["receipts"][0]["mismatch"] = 0.01
    elif location == "score":
        row["strict"] = True
    elif location == "cuda":
        row["timings"]["reader"].pop()
    elif location == "decode":
        row["decoding"][0]["raw"] = "wrong"
    with pytest.raises(ValueError, match=error):
        verify_trial(row)


def test_passive_probe_distinguishes_crossing_captures():
    _, rows, result = archived("pulse01")
    assert len(rows) == 24 and len(result["events"]) == 192
    for arm in result["summary"].values():
        assert arm["detected"] + arm["crossing_only"] == arm["pixel_ready"]
        assert arm["detected"] + sum(arm["misses"].values()) == arm["changes"]
    for time in (40, 75):
        assert result["summary"][f"priority-{time}"]["target_roi"] > 0
        assert result["summary"][f"paced-{time}"]["target_roi"] == 0


def test_partial_or_reordered_design_cannot_pass():
    meta, _, _ = archived("pilot01")
    manifest = meta["manifest"]
    manifest["order"][0], manifest["order"][1] = (
        manifest["order"][1],
        manifest["order"][0],
    )
    with pytest.raises(ValueError, match="mixed suite"):
        verify_design(manifest)
    meta, rows, _ = archived("pulse02")
    manifest = meta["manifest"]
    manifest["order"].pop()
    with pytest.raises(ValueError, match="pulse suite"):
        verify_pulse_design(manifest)
    rows[0]["windows"][0]["busy"] = False
    with pytest.raises(ValueError, match="busy flag"):
        archived_pulses(rows)


@pytest.mark.parametrize("field", ["coordinate", "note", "event", "timestamp", "draft"])
def test_action_evidence_is_bound_to_model_and_source(pilot, field):
    row = deepcopy(pilot["r01-c022-priority"])
    if field == "coordinate":
        row["actions"][0]["input"][0] += 32
    elif field == "note":
        row["actions"][1]["input"] += "!"
    elif field == "event":
        row["timings"]["reader"][0]["submitted"] += 10_000
    elif field == "timestamp":
        row["first_action_ms"] = -1
    elif field == "draft":
        row["actions"][1]["draft_at"] = row["actions"][1]["issue"]
    with pytest.raises(ValueError):
        verify_trial(row)


@pytest.mark.parametrize("key", ["../relay", "a/b", "Z:\\logs", ".", "", "a.zip"])
def test_run_id_is_not_a_path(key):
    with pytest.raises(ValueError):
        run_path(key)
