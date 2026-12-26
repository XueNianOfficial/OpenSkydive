import numpy as np
import pytest

from openskydive.flow.deadline_score import score


def test_dispatch_at_slot_edge_and_cancellation_at_next_command_or_end():
    x = np.zeros((2, 6, 12))
    x[:, 1, 11] = x[:, 3, 10] = x[:, 4, 11] = 1
    y = np.array([[0, 0, 2, 2, 3, 3], [0, 0, 4, 4, 1, 1]])
    proposals = [
        [0, 16000, 24000, 16000, 2],  # now visible at dispatch, 32000
        [0, 64000, 88000, 71000, 3],  # dispatch at the episode end
        [1, 16000, 40000, 27000, 4],  # identical target but a new command
        [1, 64000, 87999, 87999, 1],  # last microsecond in the episode
    ]
    s = score(x, y, proposals)
    assert s["tasks"] == s["opportunities"] == s["proposals"] == 4
    assert s["cancelled"] == s["issued"] == s["correct"] == s["missed_actions"] == 2
    assert s["visible_to_issue_ms"] == [15.9995, 30.39905]
    assert s["resume_to_issue_ms"] == [23.9995, 31.19905]
    assert s["resume_to_proposal_ms"] == [23.9995, 24.0]
    assert s["within_30ms"] == 1
    assert s["within_60ms"] == s["within_120ms"] == 2
    assert s == score(x, y, proposals[::-1])


def test_deadlines_include_ties_and_count_from_first_visibility():
    x = np.zeros((6, 12, 12))
    x[:, 0, 11] = 1
    y = np.ones((6, 12), dtype=int)
    y[:, :2] = 0
    y[:, 3] = 0  # Reappearance does not restart the clock.
    delays = [30000, 30001, 60000, 60001, 120000, 120001]
    proposals = [[i, 0, 32000 + t, 32000, 1] for i, t in enumerate(delays)]
    y[:2, 3] = 1
    s = score(x, y, proposals, lag_us=0)
    assert s["correct"] == 6
    assert [s[f"within_{t}ms"] for t in (30, 60, 120)] == [1, 3, 5]


def test_missed_opportunity_is_separate_from_unsafe_dispatch():
    x = np.zeros((5, 3, 12))
    x[:, 0, 11] = 1
    y = np.array([[0, 1, 1], [1, 1, 1], [0, 0, 0], [0, 0, 0], [0, 0, 1]])
    proposals = [[0, 0, 0, 0, 1], [1, 0, 0, 0, 2], [2, 0, 0, 0, 1]]
    s = score(x, y, proposals)
    assert s["no_proposal"] == s["no_opportunity"] == s["false_actions"] == 2
    assert s["opportunities"] == s["missed_actions"] == 3
    assert s["wrong_target"] == 1 and s["correct"] == 0
    assert s["visible_to_issue_ms"] == s["resume_to_issue_ms"] == [None, None]
    assert score(x, y, [])["resume_to_proposal_ms"] == [None, None]


@pytest.mark.parametrize(
    "field, value",
    [
        (0, -1),
        (0, 1),
        (0, False),
        (1, 16001),
        (2, 32000),
        (2, 15999),
        (2, 18000.0),
        (3, 15999),
        (3, 18001),
        (4, 0),
        (4, 5),
    ],
)
def test_no_out_of_window_proposals(field, value):
    x = np.zeros((1, 3, 12))
    x[0, 1, 11] = x[0, 2, 9] = 1
    row = [0, 16000, 18000, 16000, 1]
    row[field] = value
    with pytest.raises(ValueError):
        score(x, np.ones((1, 3), dtype=int), [row])


def test_resume_has_at_most_one_proposal():
    x = np.zeros((1, 2, 12))
    x[0, :, 11] = 1
    y = np.ones((1, 2), dtype=int)
    with pytest.raises(ValueError, match="duplicate"):
        score(x, y, [[0, 0, 0, 0, 1], [0, 0, 200, 100, 2]])
    with pytest.raises(ValueError):
        score(x, y, [], lag_us=-1)
    assert score(x, y, [[0, 0, 8000, 0, 1]])["cancelled"] == 1
