"""Independent controls for pulse semantics and counterfactual scoring."""

import json

import numpy as np
import pytest

from openskydive.flow import multirate as mr
from openskydive.flow import multirate_control as control
from openskydive.flow import resume_cases as rc


@pytest.fixture(scope="module")
def data():
    return rc.suites()


def test_reproducible_and_disjoint_from_prior_training(data):
    assert len(set(rc.SEEDS.values())) == len(data)
    legacy = control.twice(32)
    for actual, expected in zip(data["twice"], legacy, strict=True):
        np.testing.assert_array_equal(actual, expected)
    seen = set()
    for name, (x, y) in rc.suites().items():
        np.testing.assert_array_equal(x, data[name][0])
        np.testing.assert_array_equal(y, data[name][1])
        prefixes = {row[:56].tobytes() for row in x}
        assert len(prefixes) == 64 and seen.isdisjoint(prefixes)
        seen.update(prefixes)
    for seed in mr.TRAIN_SEEDS:
        train, _ = mr.episodes(np.random.default_rng(seed), mr.TRAIN_PAIRS, 56)
        assert seen.isdisjoint(row.tobytes() for row in train)


def test_only_initial_focus_changes_and_labels_follow_depth(data):
    for name, (x, y) in data.items():
        assert x.shape == (64, 128, 12) and x.dtype == np.float32
        assert y.shape == (64, 128) and y.dtype == np.int64
        changed = x[::2] != x[1::2]
        assert np.all(changed.sum((1, 2)) == 2)
        assert np.all(changed[:, 0, 4:8].sum(1) == 2)
        assert np.all(x[:, :, 4:8].sum(2) == 1)
        assert np.all(x[:, :, 8:].sum(2) <= 1)
        assert np.all(x[:, 0, 8] == 1) and not x[:, 1:, 8].any()
        depth = np.cumsum(x[:, :, 9] - x[:, :, 11], axis=1).astype(int)
        assert depth.min() == 0 and not depth[:, -1].any()
        expect = {"nested2": 2, "nested3": 3}.get(name, 1)
        assert np.all(depth.max(1) == expect)
        assert np.all(x[:, :, 10].sum(1) >= 2)
        if name in ("dense", "serial", "occluded"):
            assert np.all(x[:, :, 11].sum(1) >= 2)
        if name == "dense":
            assert all(
                (np.diff(np.flatnonzero(row[:, 9:].any(1))) == 1).all()
                for row in x
            )
        # A target is the latest bind, push or replacement at the current
        # depth. Resumes select a depth without reading the distractor focus.
        for i, row in enumerate(x):
            goals = {}
            for t, frame in enumerate(row):
                level = depth[i, t]
                if frame[8:11].any():
                    goals[level] = int(frame[4:8].argmax())
                target = goals[level]
                assert y[i, t] == (target + 1 if frame[target] else 0)
                if level:
                    assert y[i, t] == y[i ^ 1, t]
                if frame[11] and not level:
                    j = t + (3 if name == "occluded" else 0)
                    assert y[i, j] == y[i, 0] != y[i ^ 1, j]


def test_exact_reference_and_wait_action_partition(data):
    for name, (x, y) in data.items():
        ideal = rc.score(x, y, y)
        json.dumps(ideal, allow_nan=False)
        assert ideal["exact"] == ideal["final_resume_correct"] == 64
        assert ideal["paired_resume"] == ideal["paired_final_resume"] == 32
        assert ideal["first_visible_correct"] == ideal["resume_total"]
        assert ideal["paired_first_visible"] == 32
        assert ideal["resume_total"] == 2 * ideal["paired_resume_events"]
        assert ideal["first_visible_missing"] == 0
        wait = rc.score(x, y, np.zeros_like(y))
        assert wait["missed_actions"] == int((y != 0).sum())
        assert wait["first_visible_correct"] == 0
        assert wait["paired_first_visible"] == 0
        if name == "occluded":
            assert wait["resume_correct"] == wait["resume_hidden_total"] > 0
        else:
            assert wait["resume_correct"] == 0


def test_each_pair_is_matched_by_time_across_multiple_pops(data):
    x, y = data["nested3"]
    pred = y.copy()
    a, b, _ = np.flatnonzero(x[0, :, 11])
    pred[0, a] = 0
    pred[1, b] = 1 + y[1, b] % 4
    result = rc.score(x, y, pred)
    assert result["exact"] == 62
    assert result["resume_correct"] == 190
    assert result["resume_missed_actions"] == result["resume_wrong_target"] == 1
    assert result["paired_resume"] == 31
    assert result["resume_nested_correct"] == 126
    assert result["resume_root_correct"] == 64
    assert result["paired_resume_events"] == 94
    assert result["final_resume_correct"] == 64
    assert result["paired_final_resume"] == 32


def test_hidden_resume_wait_and_reappearance_are_distinct(data):
    x, y = data["occluded"]
    pred = y.copy()
    t = np.flatnonzero(x[0, :, 11])[-1]
    pred[0, t] = 2
    pred[1, t + 3] = 0
    result = rc.score(x, y, pred)
    assert result["resume_false_actions"] == result["false_actions"] == 1
    assert result["missed_actions"] == 1
    assert result["first_visible_correct"] == result["resume_total"] - 1
    assert result["paired_first_visible"] == 31
    assert result["final_resume_correct"] == 63


def test_first_visible_does_not_cross_a_new_event(data):
    x, y = (v[:2].copy() for v in data["dense"])
    t = np.flatnonzero(x[0, :, 11])[0]
    assert x[0, t + 1, 9]
    x[:, t, :4] = 0
    y[:, t] = 0
    assert rc.score(x, y, y)["first_visible_missing"] == 2
    assert rc.score(x, y, y)["paired_first_visible"] == 0


def test_reject_unmatched_pairs_and_invalid_decisions(data):
    x, y = data["serial"]
    with pytest.raises(ValueError, match="unmatched"):
        rc.score(x[[0, 2]], y[:2], y[:2])
    with pytest.raises(ValueError, match="aligned"):
        rc.score(x, y, y[:, :-1])
    with pytest.raises(ValueError, match="aligned"):
        rc.score(x, y, y + 5)
