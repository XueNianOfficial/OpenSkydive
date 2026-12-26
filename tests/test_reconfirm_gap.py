import numpy as np
import pytest

from openskydive.flow.reconfirm_gap import lost, observe, score


def test_overlap_and_tail_do_not_wrap():
    x = np.zeros((2, 10, 12))
    x[0, [1, 3], 11] = 1
    x[1, 8, 11] = 1
    gaps = lost(x)
    assert gaps.dtype == bool
    assert np.flatnonzero(gaps[0]).tolist() == [1, 2, 3, 4, 5, 6]
    assert np.flatnonzero(gaps[1]).tolist() == [8, 9]


@pytest.mark.parametrize("rule", ["hold", "wait", "confirm"])
def test_no_future_or_missing_pixels_and_no_channel_loss(rule):
    x = np.ones((2, 6, 12), dtype=np.float32)
    x[0, 1, :4] = [1, 0, 1, 0]
    gaps = np.array([[1, 0, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=bool)
    out = observe(x, gaps, rule)
    assert not np.shares_memory(x, out)
    np.testing.assert_array_equal(out[:, :, 4:], x[:, :, 4:])
    np.testing.assert_array_equal(out[1], x[1])
    assert not out[0, 0, :4].any()
    assert out[0, 3, :4].tolist() == ([1, 0, 1, 0] if rule == "hold" else [0] * 4)
    assert out[0, 4, :4].all() == (rule != "confirm")
    assert out[0, 5, :4].all()
    x[:, :, :4][gaps] = 0
    np.testing.assert_array_equal(observe(x[:, :5], gaps[:, :5], rule), out[:, :5])


def test_confirmation_is_independent_and_resets_only_on_missing():
    x = np.zeros((1, 10, 12))
    x[0, :, 0] = [1, 1, 1, 1, 0, 1, 0, 1, 1, 1]
    x[0, :, 1] = [1, 1, 1, 0, 1, 1, 0, 1, 1, 0]
    gaps = np.zeros((1, 10), bool)
    gaps[0, [1, 7]] = True
    out = observe(x, gaps, "confirm")
    assert out[0, :, 0].tolist() == [1, 0, 0, 1, 0, 1, 0, 0, 0, 1]
    assert out[0, :, 1].tolist() == [1, 0, 0, 0, 0, 1, 0, 0, 0, 0]


def test_score_stops_before_revisions_and_counts_wrong_targets_separately():
    x = np.zeros((2, 9, 12))
    x[:, 0, 11] = 1
    x[0, 4, 10] = 1
    y = np.array([[1, 1, 1, 1, 2, 2, 2, 2, 2], [0, 0, 0, 0, 0, 2, 2, 2, 2]])
    gaps = lost(x)
    actions = np.where(gaps, 0, y)
    assert score(x, y, actions, gaps)["observable_exact"] == 2
    actions[1, [1, 4, 6, 7]] = [2, 1, 0, 3]
    assert score(x, y, actions, gaps) == {
        "missing_frames": 8,
        "missing_false_actions": 1,
        "observable_false_actions": 1,
        "observable_missed_actions": 1,
        "observable_wrong_target": 1,
        "first_observable_correct": 1,
        "first_observable_total": 1,
        "observable_exact": 1,
    }
