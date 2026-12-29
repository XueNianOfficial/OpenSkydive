"""Synthetic icon streams with ambiguous, moving and interrupted matches."""

import numpy as np
import pytest

from openskydive.flow.retrieval_gate import select


def test_first_tie_and_margin_inclusive_boundaries():
    scores = np.array(
        [
            [[0.49, 0.49], [0.5, 0.5], [0.7, 0.9]],
            [[0.2, 0.5], [0.9, 0.1], [0, 0]],
            [[0.2, 0.1], [0.5, 0.301], [0.49, 0]],
        ],
        dtype=np.float32,
    )
    first = select(scores, "first")
    assert first.dtype == np.int64
    assert first.tolist() == [[1, 0], [0, 1], [1, 0]]
    assert select(scores, "margin").tolist() == [[2, 1], [0, 1], [-1, -1]]


def test_moving_match_and_replaced_slot_disagree():
    scores = np.array(
        [
            [[1, 0], [0, 1], [0, 1]],
            [[0, 1], [0, 1], [0, 1]],
        ],
        dtype=np.float32,
    )
    icons = np.zeros((*scores.shape, 8, 8), dtype=np.float32)
    icons[:, 1:, 1] = 0.5
    icons[0, 0, 0] = 1
    assert select(scores, "confirm").tolist() == [[2, 1], [1, 1]]
    assert select(scores, "identity", icons).tolist() == [[1, 1], [2, 1]]


def test_identity_accepts_eight_changed_bits_and_rejects_nine():
    scores = np.full((2, 2, 1), 0.5, dtype=np.float32)
    icons = np.full((*scores.shape, 8, 8), 0.499, dtype=np.float32)
    icons[:, 1, 0, 0] = 0.5
    icons[1, 1, 0, 1, 0] = 0.5
    assert select(scores, "identity", icons).tolist() == [[1, 0], [-1, -1]]


@pytest.mark.parametrize("rule", ["identity", "confirm"])
def test_uncertain_and_missing_frames_break_confirmation(rule):
    scores = np.array(
        [[[1, 0], [0.8, 0.7], [1, 0], [0, 0], [1, 0], [1, 0]]], dtype=np.float32
    )
    icons = np.ones((*scores.shape, 8, 8), dtype=np.float32)
    for k in range(6):
        assert select(scores[:, :k], rule, icons[:, :k]).tolist() == [[-1, -1]]
    assert select(scores, rule, icons).tolist() == [[5, 0]]


@pytest.mark.parametrize("rule", ["first", "margin", "confirm", "identity"])
def test_no_lookahead_even_when_other_episodes_continue(rule):
    scores = np.array([[[1], [1], [np.nan]], [[0], [1], [1]]], dtype=np.float32)
    icons = np.ones((*scores.shape, 8, 8), dtype=np.float32)
    icons[0, 2] = np.nan
    index = int(rule in ("confirm", "identity"))
    expected = [[index, 0], [index + 1, 0]]
    assert select(scores, rule, icons).tolist() == expected
    scores[0, 2] = 0
    icons[0, 2] = 0
    assert select(scores, rule, icons).tolist() == expected


@pytest.mark.parametrize("shape", [(0, 1, 1), (2, 0, 1), (2, 2, 0)])
def test_empty_streams(shape):
    out = select(np.zeros(shape, dtype=np.float32), "margin")
    assert out.shape == (shape[0], 2) and (out == -1).all()


def test_bad_rule_and_shapes():
    scores = np.ones((1, 1, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="rule"):
        select(scores, "unknown")
    for bad in (scores[0], scores.astype(np.float64)):
        with pytest.raises(ValueError, match="float32"):
            select(bad, "first")
    for bad in (None, scores, np.ones((*scores.shape, 8, 8))):
        with pytest.raises(ValueError, match="images"):
            select(scores, "identity", bad)


@pytest.mark.parametrize("value", [np.nan, np.inf, -0.01, 1.01])
def test_invalid_observation(value):
    scores = np.ones((1, 1, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        select(scores * value, "first")
    with pytest.raises(ValueError, match="finite"):
        select(
            scores, "identity", np.full((*scores.shape, 8, 8), value, dtype=np.float32)
        )
