"""Evidence-age routing, command boundaries and the predeclared decision."""

import numpy as np
import pytest

from openskydive.flow import age_confirm as policy


def sample(*, offset=0):
    obs = np.zeros((1, 5, 12), np.float32)
    obs[0, 0, 11] = 1
    obs[0, :, :2] = 1
    clock = np.array([[0, 22000 + offset, 36000, 50000, 66000]])
    sources = np.array([[-1, 0, 10000, 20000, 30000]])
    actions = np.array([[0, 1, 1, 1, 1]])
    return obs, clock, sources, actions


def test_inclusive_30ms_includes_dispatch_and_bypasses_confirmation():
    assert policy.candidates(*sample(), "age") == [[0, 0, 22000, 0, 1]]
    late = sample(offset=1)
    assert policy.candidates(*late, "direct") == [[0, 0, 22001, 0, 1]]
    assert policy.candidates(*late, "drop") == []
    assert (
        policy.candidates(*late, "age")
        == policy.candidates(*late, "double")
        == [[0, 0, 36000, 10000, 1]]
    )
    with pytest.raises(ValueError):
        policy.candidates(*late, "free")


def test_duplicate_source_invisible_and_changed_predictions():
    obs, t, s, a = sample(offset=1)
    s[0, 2] = 0
    assert policy.candidates(obs, t, s, a, "age") == [[0, 0, 50000, 20000, 1]]
    s[0, 2] = 10000
    obs[0, 2, 0] = 0
    assert policy.candidates(obs, t, s, a, "age") == [[0, 0, 66000, 30000, 1]]
    a[0, 2:4] = 2
    assert policy.candidates(obs, t, s, a, "age") == [[0, 0, 50000, 20000, 2]]


def test_command_before_second_confirmation_and_suffix_invariance():
    obs, t, s, a = sample(offset=1)
    obs[0, 2, 10] = 1
    assert policy.candidates(obs, t, s, a, "age") == []
    assert policy.candidates(obs, t, s, a, "direct") == [[0, 0, 22001, 0, 1]]
    obs[0, 2, 10] = 0
    obs[0, 3, 10] = 1
    assert policy.candidates(obs, t, s, a, "age") == [[0, 0, 36000, 10000, 1]]


def test_gate_is_conjunctive_and_bound_is_inclusive():
    base = {"correct": 100, "wrong_target": 0, "false_actions": 10, "within_30ms": 50}
    better = {**base, "correct": 99, "false_actions": 9}
    assert policy.gate(base, better)
    for key, value in (
        ("correct", 98),
        ("wrong_target", 1),
        ("false_actions", 10),
        ("within_30ms", 49),
    ):
        assert not policy.gate(base, {**better, key: value})


def test_replay_from_saved_actions_matches_all_four_policies():
    data = policy.act.load(policy.BASE.with_name("age_confirm.json.gz"))
    assert policy.run(data) == data
    assert len(data["runs"]) == 3
    for run in data["runs"]:
        for cohort in ("old", "new"):
            assert len(run[cohort]) == 18
            for row in run[cohort].values():
                direct = {(i, r): t for i, r, t, _, _ in row["direct"]["items"]}
                for name in policy.MODES:
                    assert all(
                        t >= direct[i, r] for i, r, t, _, _ in row[name]["items"]
                    )
