"""Synthetic paired worlds. No system input, desktop or GPU."""

import pytest

from openskydive.flow import predispatch_inflight as sim


def test_separate_physical_outcomes_from_authorized_decisions():
    assert sim.summary("epoch") == {
        "cases": 18,
        "A_old": 9,
        "A_new": 18,
        "A_double": 9,
        "A_on_160": 9,
        "A_done_160": 9,
        "A_on": 9,
        "A_done": 9,
        "A_unknown": 0,
        "A_decision_p50_ms": 0,
        "A_decision_p95_ms": 0,
        "B_done": 18,
        "B_held": 0,
        "B_sent_p95_ms": 0,
    }
    protected = {
        "cases": 18,
        "A_old": 9,
        "A_new": 6,
        "A_double": 0,
        "A_on_160": 15,
        "A_done_160": 12,
        "A_on": 15,
        "A_done": 12,
        "A_unknown": 6,
        "A_decision_p50_ms": 33,
        "A_decision_p95_ms": 129,
        "B_done": 12,
        "B_held": 6,
        "B_sent_p95_ms": 129,
    }
    assert sim.summary("global") == protected
    assert sim.summary("control") == {
        **protected,
        "B_done": 18,
        "B_held": 0,
        "B_sent_p95_ms": 0,
    }


@pytest.mark.parametrize("mode", ("global", "control"))
@pytest.mark.parametrize("lag", sim.LAGS)
def test_observation_cannot_resolve_missing_receipt(mode, lag):
    for applied in (False, True):
        row = sim.replay(mode, applied, lag, "missing")
        assert row.decision_ms is None and not row.new_toggle
        assert row.final_on is applied
        assert row.other_ms == (0 if mode == "control" else None)
        trusted = sim.replay(mode, applied, lag, "trusted")
        assert trusted.decision_ms == lag + 1 and trusted.final_on
        assert trusted.new_toggle != applied
        assert trusted == sim.replay(mode, applied, lag, "duplicate")


def test_late_frame_and_duplicate_receipt_cannot_authorize_writes():
    actor = sim.Controller("control")
    assert actor.observe(0, 0, False) == (sim.OTHER,)
    assert not actor.receive(8, sim.Terminal(sim.TOGGLE, 8))
    assert actor.observe(9, 9, False) == ()
    terminal = sim.Terminal(sim.OLD, 10)
    assert actor.receive(10, terminal)
    assert not actor.receive(11, terminal)
    assert actor.observe(12, 5, False) == ()
    assert actor.observe(13, 10, False) == ()
    assert actor.observe(14, 11, False) == (sim.TOGGLE,)
    assert actor.observe(15, 15, False) == ()


def test_newer_epoch_remains_authoritative():
    actor = sim.Controller("global")
    actor.current = 3
    assert actor.receive(8, sim.Terminal(sim.OLD, 8))
    assert actor.current == 3 and actor.observe(9, 9, False) == ()
    assert actor.decided is None and actor.other is None


def test_future_signals_rejected():
    actor = sim.Controller("control")
    with pytest.raises(ValueError):
        actor.receive(8, sim.Terminal(sim.OLD, 9))
    with pytest.raises(ValueError):
        actor.observe(10, 11, False)
    with pytest.raises(ValueError):
        actor.observe(9, 9, False)


@pytest.mark.parametrize(("mode", "expected"), [("wait32", 15), ("wait160", 18)])
def test_fixed_time_visual_controls_do_not_require_receipts(mode, expected):
    for lag in sim.LAGS:
        for applied in (False, True):
            rows = [sim.replay(mode, applied, lag, r) for r in sim.RECEIPTS]
            assert rows[0] == rows[1] == rows[2]
            assert rows[0].decision_ms == sim.DELAYS[mode]
            assert rows[0].other_ms == 0
    result = sim.summary(mode)
    assert result["A_done_160"] == result["A_done"] == expected
    assert result["A_double"] == 18 - expected


@pytest.mark.parametrize("mode", sim.MODES)
def test_no_schedule_leak_and_late_write_cannot_be_predicted(mode):
    for lag in sim.LAGS:
        for receipt in sim.RECEIPTS:
            for applied in (False, True):
                row = sim.replay(mode, applied, lag, receipt)
                assert tuple(t for t, _ in row.frames) == sim.FRAMES
    cancelled, applied = (
        sim.replay(mode, outcome, sim.LATE, "missing") for outcome in (False, True)
    )
    assert cancelled.frames == applied.frames == tuple((t, False) for t in sim.FRAMES)
    assert cancelled.new_toggle == applied.new_toggle
    assert cancelled.decision_ms == applied.decision_ms
    assert cancelled.final_on != applied.final_on
    result = sim.summary(mode, late=True)
    assert result["A_on"] == 1
    if mode in sim.DELAYS:
        assert result["A_done_160"] == 2 and result["A_done"] == 1
        assert result["A_double"] == 1
        assert result["A_decision_p95_ms"] == sim.DELAYS[mode]
    else:
        assert result["A_unknown"] == 2 and result["A_double"] == 0
        assert result["A_done_160"] == result["A_done"] == 0
        assert result["A_decision_p95_ms"] is None
