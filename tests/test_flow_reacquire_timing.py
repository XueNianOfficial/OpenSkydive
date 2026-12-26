"""Deterministic callback and clock checks for paired CPU measurements."""

import json
from itertools import pairwise, permutations

import pytest

from openskydive.flow import reacquire_timing as timing

HISTORY = ((1, 2, 1, 2),) * 3
ITEMS = [(HISTORY, (3, 2)), (HISTORY, (8, 4))]


def route(name, history, residual):
    return residual, name == "dense" or (name == "routed" and residual[0] > 5)


def test_balanced_order_and_paired_report(monkeypatch):
    clock = 0
    calls = []

    def timed(name, history, residual):
        nonlocal clock
        calls.append(name)
        clock += {"unit": 1, "analytic": 2, "dense": 5, "routed": residual[0]}[name]
        return route(name, history, residual)

    monkeypatch.setattr(timing, "perf_counter_ns", lambda: clock)
    data = json.loads(json.dumps(timing.measure(ITEMS, timed)))
    assert len(calls) == 2 * 4 * 5  # One warm-up plus four measured passes.
    orders = [tuple(c[0] for c in row[2]) for row in data["samples"][::2]]
    assert all(set(column) == set(timing.ARMS) for column in zip(*orders, strict=True))
    assert {p for names in orders for p in pairwise(names)} == set(
        permutations(timing.ARMS, 2)
    )
    result = timing.report(ITEMS, route, data)
    assert result["pairs"] == 8 and result["routed_faster"] == 4
    assert result["median_routed_minus_dense_ns"] == 0.5
    assert result["arms"]["routed"] == {
        "n": 8,
        "total_ns": 44,
        "invoked": 4,
        "p50_ns": 5.5,
        "p95_ns": 8,
    }


def test_non_deterministic_route_and_incomplete_block():
    count = 0

    def changed(name, history, residual):
        nonlocal count
        count += 1
        return (count, 0), False

    with pytest.raises(ValueError, match="warm-up"):
        timing.measure(ITEMS, changed)
    with pytest.raises(ValueError, match="four-round"):
        timing.measure(ITEMS, route, rounds=3)


def test_invalid_record_and_changed_inputs():
    data = timing.measure(ITEMS, route)
    with pytest.raises(ValueError):
        timing.report(ITEMS[::-1], route, data)
    for field, bad in enumerate(("dense", -1, True)):
        changed = json.loads(json.dumps(data))
        changed["samples"][0][2][0][field] = bad
        with pytest.raises(ValueError):
            timing.report(ITEMS, route, changed)
    data["samples"].pop()
    with pytest.raises(ValueError):
        timing.report(ITEMS, route, data)
