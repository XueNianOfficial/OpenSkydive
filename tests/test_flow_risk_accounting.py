"""Frozen paired paths include empty, cancelled and abstained windows."""

import numpy as np
import pytest

from openskydive.flow.risk_accounting import classify, outcome, run


def test_cancellation_wins_tie_even_at_end_of_array():
    labels = np.array([[1, 2]])
    assert outcome([0, 0, 24000, 0, 2], labels, 32000) == "cancel"
    assert outcome([0, 0, 23999, 0, 2], labels, 32000) == "correct"
    assert outcome([0, 0, 23999, 0, 1], labels, 32000) == "wrong"
    assert outcome(None, labels, 32000) == "none"


def test_abstention_is_a_wait_outcome_only_if_direct_could_propose():
    assert classify(None, None, None) == "missing"
    p = [0, 0, 22000, 0, 1]
    assert classify(p, p, p) == "fresh"
    with pytest.raises(ValueError):
        classify(p, None, None)
    p[2] += 1
    assert classify(p, None, None) == "waited"
    assert classify(p, None, p) == "kept"
    with pytest.raises(ValueError):
        classify(p, p, p)
    with pytest.raises(ValueError):
        classify(p, None, [0, 0, 24000, 1, 2])


def test_frozen_windows_partition_without_triple_counting():
    groups = run()
    for cut in (0, 8000):
        for name in ("direct", "age", "prior", "fixed", "actual"):
            full = groups[cut, "all", name]
            assert full.total() == 1620
            assert full == (
                groups[cut, "one", name]
                + groups[cut, "four", name]
                + groups[cut, "reordered", name]
            )
    old = groups[8000, "all", "age"]
    assert old["fresh", "empty", "empty"] == 95
    assert old["waited", "empty", "empty"] == 11
    assert old["waited", "empty", "correct"] == 16
    assert old["waited", "correct", "empty"] == 20
    actual = groups[8000, "all", "actual"]
    assert actual["waited", "correct", "none"] == 35
    assert actual["waited", "empty", "correct"] == 13
    assert actual["waited", "correct", "empty"] == 13
