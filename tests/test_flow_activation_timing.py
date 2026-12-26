"""Mock timing, balanced order and replay integrity for Flow activation."""

import copy
import json
from itertools import pairwise, permutations

import pytest
import torch

from openskydive.flow import activation_timing as clock


def episodes():
    return [
        [(torch.zeros(12), 0, -1), (torch.ones(12), 2, 1), (torch.ones(12), 4, 3)],
        [(torch.zeros(12), 0, 0), (torch.zeros(12), 5, 3)],
    ]


class Fake:
    elapsed = 0

    def __init__(self, mode):
        self.mode = mode
        self.previous = None
        Fake.elapsed += 100  # Stream construction must not enter the timing.

    def step(self, obs, now, source):
        Fake.elapsed += {
            "full": 10,
            "masked": 12,
            "skip": 6,
            "blind": 4,
            "refresh16": 7,
            "refresh32": 6,
            "refresh64": 6,
            "raw": 9,
        }[self.mode]
        self.reused = (
            self.mode not in ("full", "raw")
            and self.previous is not None
            and torch.equal(obs, self.previous)
        )
        self.executed = self.mode == "masked" or not self.reused
        self.previous = obs
        return torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])


def test_balanced_per_episode():
    for i in (0, 1):
        orders = [clock.order(i, r) for r in range(clock.ROUNDS)]
        assert all(set(v) == set(clock.MODES) for v in zip(*orders, strict=True))
        assert {pair for seq in orders for pair in pairwise(seq)} == set(
            permutations(clock.MODES, 2)
        )


def test_costs_and_action_checks(monkeypatch):
    monkeypatch.setattr(clock, "perf_counter_ns", lambda: Fake.elapsed)
    data = json.loads(json.dumps(clock.measure(episodes(), Fake)))
    assert len(data["samples"]) == 128
    result = clock.report(episodes(), Fake, data)
    assert result["arms"]["skip"] == {
        "n": 40,
        "reused": 16,
        "executed": 24,
        "p50_ns": 6,
        "p95_ns": 6,
        "total_ns": 240,
    }
    assert result["arms"]["masked"]["executed"] == 40
    assert result["arms"]["full"]["reused"] == 0
    assert result["paired"]["full"] == {
        "pairs": 16,
        "median_skip_minus_control_ns": -10,
        "skip_faster": 16,
        "win_rate": 1.0,
    }
    assert result["paired"]["masked"]["median_skip_minus_control_ns"] == -15


def test_changed_order_count_inputs_decisions():
    rows = episodes()
    data = clock.measure(rows, Fake)
    for key, bad in (
        ("inputs", ""),
        ("decisions", ""),
        ("samples", data["samples"][1:]),
    ):
        with pytest.raises(ValueError):
            clock.report(rows, Fake, {**data, key: bad})
    for field, bad in (
        (0, False),
        (1, 9),
        (2, "wrong"),
        (3, [1, 2]),
        (3, [1, False, 3]),
        (3, [1, -1, 3]),
    ):
        damaged = copy.deepcopy(data)
        damaged["samples"][0][field] = bad
        with pytest.raises(ValueError):
            clock.report(rows, Fake, damaged)
    rows[0][-1][0][0] = 2
    with pytest.raises(ValueError):
        clock.report(rows, Fake, data)


@pytest.mark.parametrize("now,source", [(False, 0), (1, 3), (-1, -1), (4, 1)])
def test_invalid_or_padded_arrival(now, source):
    rows = episodes()
    rows[0].append((torch.ones(12), now, source))
    with pytest.raises(ValueError, match="unpadded"):
        clock.measure(rows, Fake)


def test_skip_must_match_masked_and_timed_samples_must_match_warmup():
    class Different(Fake):
        def step(self, *args):
            result = super().step(*args)
            if self.mode == "masked":
                result[2] = 3
            return result

    with pytest.raises(ValueError, match="skip and masked"):
        clock.measure(episodes(), Different)

    n = 0

    def changing(mode):
        nonlocal n
        n += 1
        return (Different if n > 16 else Fake)(mode)

    with pytest.raises(ValueError, match="timed actions"):
        clock.measure(episodes(), changing)
