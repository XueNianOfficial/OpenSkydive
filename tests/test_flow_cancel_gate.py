"""Logical-time handoff tests with no scheduler, wall clock or device."""

import pytest

from openskydive.flow.cancel_gate import Pending


def pending(mode="fresh", cutoff=164_000):
    return Pending(epoch=3, proposed=156_000, source=144_000, cutoff=cutoff, mode=mode)


@pytest.mark.parametrize(
    ("mode", "idle", "lost", "replaced"),
    [
        ("sealed", "dispatch", "dispatch", "dispatch"),
        ("input", "dispatch", "dispatch", "revision"),
        ("live", "dispatch", "visual", "revision"),
        ("fresh", "unconfirmed", "visual", "revision"),
    ],
)
def test_decisions_at_inclusive_cutoff(mode, idle, lost, replaced):
    assert pending(mode).finish() == idle
    gate = pending(mode)
    gate.observe(164_000, 160_000, False)
    assert gate.finish() == lost
    for revision_first in (False, True):
        gate = pending(mode)
        if revision_first:
            gate.revise(164_000, 4)
        gate.observe(164_000, 160_000, False)
        if not revision_first:
            gate.revise(164_000, 4)
        assert gate.finish() == replaced


def test_zero_length_window_and_late_arrivals():
    gate = pending(cutoff=156_000)
    gate.observe(156_000, 156_000, True)
    gate.revise(156_001, 4)
    gate.observe(156_001, 156_001, False)
    assert gate.finish() == "dispatch"
    gate = pending()
    gate.observe(164_001, 160_000, True)
    assert gate.finish() == "unconfirmed"


def test_retransmission_cannot_supply_freshness_or_resurrect_a_proposal():
    gate = pending()
    gate.observe(157_000, 144_000, True)
    gate.observe(159_000, 128_000, False)
    assert gate.finish() == "unconfirmed"
    gate = pending()
    gate.observe(160_000, 160_000, True)
    gate.observe(161_000, 160_000, True)
    gate.observe(162_000, 152_000, False)
    gate.revise(163_000, 3)
    gate.revise(164_000, 2)
    assert gate.finish() == "dispatch"
    gate = pending()
    gate.observe(160_000, 158_000, False)
    gate.observe(163_000, 160_000, True)
    assert gate.finish() == "visual"


def test_revision_cannot_be_retracted_and_finish_is_one_shot():
    for revised in (False, True):
        gate = pending()
        if revised:
            gate.revise(156_000, 4)
        gate.revise(157_000, 3)
        gate.observe(164_000, 160_000, True)
        assert gate.finish() == ("revision" if revised else "dispatch")
        with pytest.raises(RuntimeError):
            gate.finish()
        with pytest.raises(RuntimeError):
            gate.observe(164_000, 160_000, True)
        with pytest.raises(RuntimeError):
            gate.revise(164_000, 5)


def test_conflicts_include_superseded_and_initial_frames():
    gate = pending()
    gate.observe(158_000, 150_000, True)
    gate.observe(160_000, 159_000, True)
    for source in (144_000, 150_000, 159_000):
        with pytest.raises(ValueError, match="conflicting"):
            gate.observe(164_000, source, False)


def test_event_causality_and_strict_types():
    gate = pending()
    with pytest.raises(ValueError):
        gate.observe(155_999, 144_000, True)
    with pytest.raises(ValueError):
        gate.observe(156_000, 156_001, True)
    gate.revise(158_000, 3)
    with pytest.raises(ValueError):
        gate.observe(157_999, 157_000, True)
    gate.observe(159_000, 158_000, True)
    with pytest.raises(ValueError):
        gate.revise(158_999, 4)
    with pytest.raises(ValueError):
        gate.observe(160_000, 160_000, 1)
    for bad in (True, -1, 3.0, "3", None):
        with pytest.raises(ValueError):
            gate.revise(160_000, bad)
        with pytest.raises(ValueError):
            gate.observe(160_000, bad, True)
        with pytest.raises(ValueError):
            gate.observe(bad, 160_000, True)


@pytest.mark.parametrize(
    ("field", "value"),
    [("epoch", False), ("source", 3), ("cutoff", 0), ("proposed", -1), ("mode", "x")],
)
def test_invalid_proposal(field, value):
    args = {"epoch": 1, "source": 1, "proposed": 2, "cutoff": 3, "mode": "live"}
    args[field] = value
    with pytest.raises(ValueError):
        Pending(**args)
