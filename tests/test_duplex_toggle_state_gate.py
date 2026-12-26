"""Synthetic-only desired-state toggle semantics; no GUI/model/GPU."""

from dataclasses import replace

import numpy as np
import pytest

from openskydive.duplex.toggle_state_gate import (
    SetToggleGate,
    ToggleDetectorPolicy,
    ToggleDispatchReceipt,
    ToggleStateEvidence,
    decode_legacy_toggle_crop,
)

TARGET = "toggle_sync"
EPOCH = 11
# This qualification is exclusively a unit-test fixture, NOT a model release.
POLICY = ToggleDetectorPolicy(
    "fixture-state", "cpu-fixture", frozenset({TARGET}), deployment_qualified=True
)


def evidence(value, **changes):
    e = ToggleStateEvidence(
        target=TARGET,
        value=value,
        state_confidence=0.99,
        state_margin=0.98,
        xy=(420.0, 260.0),
        target_confidence=0.98,
        target_visible=True,
        foreground="settings",
        foreground_confidence=0.99,
        screen_state="ready",
        epoch=EPOCH,
        frame_seq=10,
        prediction_source_seq=10,
        frame_start=100.0,
        prediction_source_start=100.0,
        observed_at=100.03,
        generation=4,
        detector_id=POLICY.detector_id,
        domain=POLICY.domain,
    )
    return replace(e, **changes)


def prepare(g, e, **changes):
    args = {
        "current_epoch": EPOCH,
        "current_generation": 4,
        "min_boundary": 99.9,
        "now": 100.05,
    }
    return g.prepare(e, **(args | changes))


def claim(g, e, **changes):
    args = {
        "current_epoch": EPOCH,
        "current_generation": 4,
        "min_boundary": 99.9,
        "now": 100.06,
    }
    return g.claim(e, **(args | changes))


def receipt(**changes):
    return replace(ToggleDispatchReceipt(TARGET, EPOCH, 1, True, 100.08), **changes)


def sent(g, r=None, **changes):
    args = {"current_epoch": EPOCH, "now": 100.09}
    return g.record_dispatch(r or receipt(), **(args | changes))


def post(value, **changes):
    args = {
        "frame_seq": 11,
        "prediction_source_seq": 11,
        "frame_start": 100.09,
        "prediction_source_start": 100.09,
        "observed_at": 100.11,
        "generation": 5,
    }
    return evidence(value, **(args | changes))


def verify(g, e, **changes):
    args = {"current_epoch": EPOCH, "current_generation": 5, "now": 100.12}
    return g.verify(e, **(args | changes))


def one_claimed(desired=True):
    g = SetToggleGate(EPOCH, TARGET, desired, POLICY)
    old = evidence(not desired)
    assert prepare(g, old).status == "armed"
    assert claim(g, old) is not None
    return g


@pytest.mark.parametrize("desired", [False, True])
def test_already_desired_never_claims_input(desired):
    g = SetToggleGate(EPOCH, TARGET, desired, POLICY)
    old = evidence(desired)
    assert prepare(g, old).status == "already_satisfied"
    for _ in range(3):
        assert claim(g, old) is None
    assert g.claim_count == 0


@pytest.mark.parametrize("desired", [False, True])
def test_known_opposite_exactly_one_transition_then_fresh_desired_proof(desired):
    g = SetToggleGate(EPOCH, TARGET, desired, POLICY)
    old = evidence(not desired)
    assert prepare(g, old).status == "armed"
    c = claim(g, old)
    assert (
        c.target == TARGET and c.desired is desired and c.expected_before is not desired
    )
    assert c.xy == old.xy and c.epoch == EPOCH and c.evidence_seq == 10
    assert claim(g, old) is None
    assert sent(g).status == "awaiting_verification"
    assert verify(g, post(desired)).status == "verified"
    assert claim(g, old) is None and g.claim_count == 1


def test_unqualified_detector_cannot_authorize_even_perfect_confidence():
    g = SetToggleGate(EPOCH, TARGET, True, replace(POLICY, deployment_qualified=False))
    e = evidence(False, state_confidence=1.0, state_margin=1.0)
    assert prepare(g, e).status == "abstained"
    assert claim(g, e) is None and g.claim_count == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"value": None},
        {"value": 1},
        {"state_confidence": 0.5},
        {"state_margin": 0.1},
        {"state_confidence": float("nan")},
        {"state_confidence": 10**400},
        {"target": "toggle_turbo"},
        {"domain": "other"},
        {"detector_id": "other"},
        {"foreground": "calc"},
        {"foreground_confidence": 0.3},
        {"screen_state": "modal"},
        {"screen_state": "busy"},
        {"target_visible": False},
        {"target_confidence": 0.45},
        {"xy": None},
        {"xy": (960.0, 260.0)},
        {"xy": (float("nan"), 260.0)},
        {"prediction_source_seq": 9},
        {"prediction_source_start": 99.8},
        {"generation": 3},
        {"epoch": 10},
        {"frame_seq": 0},
        {"frame_start": 99.7, "prediction_source_start": 99.7, "observed_at": 99.8},
    ],
)
def test_unknown_ambiguous_wrong_target_or_stale_precondition_abstains(changes):
    g = SetToggleGate(EPOCH, TARGET, True, POLICY)
    e = evidence(False, **changes) if "value" not in changes else evidence(**changes)
    assert prepare(g, e).status == "abstained"
    assert claim(g, e) is None and g.claim_count == 0


def test_missing_state_feature_never_falls_back_to_target_presence():
    g = SetToggleGate(EPOCH, TARGET, True, POLICY)
    assert prepare(g, None).status == "abstained"
    assert claim(g, None) is None and g.claim_count == 0


def test_fresh_state_change_between_prepare_and_claim_avoids_unneeded_click():
    g = SetToggleGate(EPOCH, TARGET, True, POLICY)
    assert prepare(g, evidence(False)).status == "armed"
    new = evidence(
        True,
        frame_seq=11,
        prediction_source_seq=11,
        frame_start=100.04,
        prediction_source_start=100.04,
        observed_at=100.05,
    )
    assert claim(g, new) is None
    assert g.decision.status == "already_satisfied" and g.claim_count == 0


def test_same_frame_conflicting_read_and_aged_claim_fail_closed():
    for e, now in ((evidence(True), 100.06), (evidence(False), 100.40)):
        g = SetToggleGate(EPOCH, TARGET, True, POLICY)
        assert prepare(g, evidence(False)).status == "armed"
        assert claim(g, e, now=now) is None
        assert g.decision.status == "abstained" and g.claim_count == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"target": "toggle_notify"},
        {"epoch": 10},
        {"accepted_semantic_clicks": 0},
        {"accepted_semantic_clicks": 2},
        {"accepted_semantic_clicks": True},
        {"dispatched": False},
        {"safety_blocked": True},
        {"interrupted": True},
        {"completed_at": 100.01},
        {"completed_at": 100.2},
    ],
)
def test_partial_or_invalid_receipt_never_replays(changes):
    g = one_claimed()
    assert sent(g, receipt(**changes)).status == "failed"
    assert claim(g, evidence(False)) is None and g.claim_count == 1
    assert verify(g, post(True)).status == "failed"


@pytest.mark.parametrize(
    "changes",
    [
        {"value": False},
        {"value": None},
        {"generation": 4},
        {"frame_seq": 10, "prediction_source_seq": 10},
        {"prediction_source_seq": 10},
        {"frame_start": 100.07, "prediction_source_start": 100.07},
        {"state_confidence": 0.5},
        {"screen_state": "busy"},
        {"foreground": "mail"},
    ],
)
def test_after_uncertain_or_wrong_state_fail_closed_no_second_click(changes):
    g = one_claimed()
    assert sent(g).status == "awaiting_verification"
    e = post(True, **changes) if "value" not in changes else post(**changes)
    assert verify(g, e).status == "failed"
    assert claim(g, evidence(False)) is None and g.claim_count == 1


def test_epoch_cancellation_at_each_boundary_never_issues_additional_action():
    e = evidence(False)
    g = SetToggleGate(EPOCH, TARGET, True, POLICY)
    assert prepare(g, e, current_epoch=12).status == "cancelled"
    assert claim(g, e) is None and g.claim_count == 0
    g = SetToggleGate(EPOCH, TARGET, True, POLICY)
    prepare(g, e)
    assert claim(g, e, cancelled=True) is None and g.claim_count == 0
    g = one_claimed()
    assert sent(g, current_epoch=12).status == "cancelled"
    assert claim(g, e) is None and g.claim_count == 1
    g = one_claimed()
    sent(g)
    assert verify(g, post(True), cancelled=True).status == "cancelled"
    assert claim(g, e) is None and g.claim_count == 1


def synthetic_crop(value, *, track=None, knob=None):
    rgb = np.zeros((42, 104, 3), dtype=np.uint8)
    rgb[:] = (248, 250, 252)
    state = value if track is None else track
    rgb[5:37, 4:100] = (16, 185, 129) if state else (148, 163, 184)
    y, x = np.ogrid[:42, :104]
    centers = [81 if value else 23] if knob is None else knob
    for cx in centers:
        rgb[(x - cx) ** 2 + (y - 21) ** 2 <= 11**2] = 255
    return rgb


@pytest.mark.parametrize("value", [False, True])
def test_legacy_synthetic_crop_reads_two_agreeing_cues_but_is_not_qualified(value):
    read = decode_legacy_toggle_crop(synthetic_crop(value))
    assert read.value is value and read.color_vote is value and read.knob_vote is value
    assert read.track_agreement >= 0.90 and read.knob_agreement >= 0.90
    assert read.deployment_qualified is False
    assert "candidate" in read.domain


@pytest.mark.parametrize(
    "rgb",
    [
        synthetic_crop(True, track=False),
        synthetic_crop(False, track=True),
        synthetic_crop(True, knob=[]),
        synthetic_crop(False, knob=[23, 81]),
        np.zeros((42, 104, 3), dtype=np.uint8),
        np.full((42, 104, 3), 255, dtype=np.uint8),
        synthetic_crop(True)[:, 1:, :],  # imperfect ROI
    ],
)
def test_synthetic_crop_conflict_overlay_or_wrong_shape_abstains(rgb):
    read = decode_legacy_toggle_crop(rgb)
    assert read.value is None and read.deployment_qualified is False


def test_v3_keeps_explicit_desired_state_not_blind_toggle():
    from openskydive.duplex.plan_ir_v3 import (
        BoundOperation,
        BoundPlan,
        Operation,
        PlanStatus,
        ToggleMode,
        to_typed_steps,
    )

    for mode, expected in [(ToggleMode.ON, True), (ToggleMode.OFF, False)]:
        op = BoundOperation(Operation.SET_TOGGLE, target=TARGET, toggle_mode=mode)
        assert op.requires_state_check
        plan = BoundPlan(PlanStatus.READY, (op,))
        assert to_typed_steps(plan) == (("set_toggle", TARGET, "", expected, None),)
