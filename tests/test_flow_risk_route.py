"""Causality and decision controls for the frozen-policy risk comparison."""

import numpy as np
import pytest

from openskydive.flow import risk_replay as replay
from openskydive.flow import risk_route as risk


def run(events, shift=0):
    data = np.zeros((1, len(events), 12), dtype=np.float32)
    times = np.empty((1, len(events)), dtype=np.int64)
    sources = np.empty_like(times)
    actions = np.empty_like(times)
    for j, (drawn, now, command, bit, action) in enumerate(events):
        times[0, j] = now + shift
        sources[0, j] = drawn + shift if drawn >= 0 else -1
        actions[0, j] = action
        data[0, j, :4] = bit
        if command:
            data[0, j, command] = 1
    return risk.propose(data, times, sources, actions)


def test_age_threshold_and_anchor():
    for delay in (21999, 22000, 22001):
        events = [(-1, 0, 11, 0, 0), (1000, 1000 + delay, 0, 1, 1)]
        items, decisions = run(events)
        assert items["direct"] == [[0, 0, 1000 + delay, 1000, 1]]
        assert bool(decisions) == (delay > 22000)
        assert bool(items["age"]) == (delay <= 22000)
        if not decisions:
            assert all(v == items["direct"] for v in items.values())


def test_order_and_suffix_cannot_rewrite_first_choice():
    prefix = [(i * 6000, i * 6000, 0, i % 2, 0) for i in range(10)]
    prefix += [(-1, 60000, 11, 0, 0), (61000, 101000, 0, 1, 1)]
    initial, first = run(prefix)
    assert first[0][1]["actual"] >= risk.THRESHOLD
    assert not initial["actual"]
    old = [(61000, 102000, 0, 1, 1), (60001, 103000, 0, 1, 1)]
    assert run(prefix + old) == (initial, first)
    suffix = [(62000, 104000, 0, 1, 1)]
    done, decisions = run(prefix + old + suffix)
    assert decisions == first
    assert done["actual"] == [[0, 60000, 104000, 62000, 1]]
    assert done["direct"] == initial["direct"]
    cancelled, decisions = run(prefix + [(62000, 104000, 8, 1, 1)])
    assert decisions == first and not cancelled["actual"]
    assert cancelled["direct"] == initial["direct"]
    delta = 843527
    moved, other = run(prefix + old + suffix, delta)
    assert other[0][1] == first[0][1]
    for key, rows in done.items():
        assert moved[key] == [
            [i, s + delta, t + delta, u + delta, a] for i, s, t, u, a in rows
        ]


def test_negative_observation_clears_prior_confirmation():
    prefix = [
        (-1, 0, 11, 0, 0),
        (1000, 50000, 0, 1, 1),
        (2000, 51000, 0, 0, 0),
        (3000, 52000, 0, 1, 1),
    ]
    assert not run(prefix)[0]["age"]
    assert run(prefix + [(4000, 53000, 0, 1, 1)])[0]["age"] == [[0, 0, 53000, 4000, 1]]


def test_estimator_only_uses_visible_selected_action():
    items, decisions = run([(-1, 0, 11, 0, 0), (2000, 50000, 0, (1, 0, 1, 1), 2)])
    assert not decisions and not any(items.values())


def test_cancellation_tie_and_common_object_outcome():
    x = np.zeros((1, 5, 12), dtype=np.float32)
    x[0, 0, 11] = 1
    x[0, 3, 8] = 1
    x[0, :3, 0] = 1
    y = np.zeros((1, 5), dtype=np.int64)
    y[0, :3] = 2
    p = {k: 0.25 for k in risk.PROBES}
    assert replay.diagnostics(x, y, [([0, 0, 40000, 0, 1], p)])["cancelled"] == 1
    row = replay.diagnostics(x, y, [([0, 0, 39999, 0, 1], p)])
    assert row["eligible"] == 1 and row["absent"] == 0
    assert row["squared_actual"] == 0.0625


@pytest.mark.parametrize(
    "correct,errors,expected", [(99, 1, True), (98, 0, False), (100, 2, False)]
)
def test_require_independent_gain_over_fixed(correct, errors, expected):
    def counts(n, e):
        return {"correct": n, "false_actions": e, "wrong_target": 0, "within_30ms": 25}

    rows = {
        "direct": counts(100, 3),
        "fixed": counts(100, 2),
        "actual": counts(correct, errors),
    }
    assert replay.gate(rows) is expected
