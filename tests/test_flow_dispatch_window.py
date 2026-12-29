"""Frozen cohorts and synthetic last-look timing controls."""

import numpy as np
import pytest

from openskydive.flow import dispatch_window as dw


def test_newer_draw_must_arrive_in_time():
    clock = np.asarray([8, 12, 16, 20])
    stamps = np.asarray([7, 7, 11, 19])
    assert dw.latest(clock, stamps, 8, 7, 8) is None
    assert dw.latest(clock, stamps, 8, 7, 15) is None
    assert dw.latest(clock, stamps, 8, 7, 16) == 2
    assert dw.latest(clock, stamps, 8, 7, 20) == 3
    with pytest.raises(ValueError, match="noncausal"):
        dw.latest(clock, np.asarray([7, 7, 17, 19]), 8, 7, 16)


def test_no_free_observation_at_dispatch():
    assert dw.sample_delay(8000) == 0
    assert dw.sample_delay(2000) == 6000
    for bad in (0, -1, True, 8001):
        with pytest.raises(ValueError):
            dw.sample_delay(bad)


def test_identity_reconstruction_only_affects_scoring():
    x = np.zeros((1, 5, 12), dtype=np.float32)
    x[0, 0, [4, 8]] = 1
    x[0, 1, [6, 9]] = 1
    x[0, 3, 11] = 1
    x[0, 4, 0] = 1
    before = x.copy()
    goal = dw.requested(x)
    assert goal.tolist() == [[1, 3, 3, 1, 1]]
    assert np.array_equal(before, x)
    y = np.asarray([[0, 0, 0, 0, 1]])
    item = [0, 48000, 48500, 48000, 3]
    assert dw.status(item, y, 80000, 8000) == "empty"
    assert dw.trace(item, 80000, goal, x, y) == "identity"
    item[4] = 1
    assert dw.trace(item, 80000, goal, x, y) == "source"


@pytest.mark.parametrize(
    "seen,expected",
    [
        ((1, 0, 1), "returned"),
        ((1, 0, 0), "gone_by_proposal"),
        ((1, 1, 0), "gone_after"),
        ((1, 1, 1), "correct"),
    ],
)
def test_proposal_is_not_the_dispatch_instant(seen, expected):
    x = np.zeros((1, 3, 12), dtype=np.float32)
    x[0, :, 0] = seen
    y = np.asarray([seen])
    goal = np.ones_like(y)
    item = [0, 0, 24000, 14000, 1]
    assert dw.trace(item, 48000, goal, x, y) == expected
    assert dw.trace(item, 32000, goal, x, y) == "cancel"


def test_frozen_dispatch_membership_and_sampling_limits():
    result = dw.run()
    cases = result[8000, "all", "short"]
    assert cases["proposals"] == 910
    assert cases["trace_cancel"] == 17
    assert cases["trace_returned"] == 11
    assert cases["trace_gone_after"] == 32
    assert cases["trace_gone_by_proposal"] == 63
    assert cases["lag0_empty"] == 76
    assert cases["lag0_cancel_to_empty"] == 2
    for shift in (0, 8000):
        counts = result[shift, "all", "all"]
        assert counts["windows"] == 1620
        assert counts["newer"] == 0
        issued = counts["proposals"] - counts["trace_cancel"]
        assert (
            sum(v for k, v in counts.items() if k.startswith("boundaries_")) == issued
        )
        for lag in dw.DELAYS:
            assert (
                sum(
                    counts[f"lag{lag}_{key}"]
                    for key in ("correct", "wrong", "empty", "cancel")
                )
                == counts["proposals"]
            )
        for budget in dw.BUDGETS:
            assert counts[f"extra{budget}_same_slot"] <= issued
            assert counts[f"extra{budget}_lost_timely"] == 0
    primary = result[8000, "all", "all"]
    assert primary["extra2000_block_empty"] == 146
    assert primary["extra2000_same_slot_block_empty"] == 142
    assert primary["extra2000_block_correct"] == 14
