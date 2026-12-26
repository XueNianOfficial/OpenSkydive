"""Regression and causal checks for the CPU-only gap experiment."""

import json
from pathlib import Path

import numpy as np
import pytest

from openskydive.flow import gap_clock as gc
from openskydive.flow import time_policy as tp

ARCHIVE = Path(__file__).resolve().parents[1] / "research" / "flow"


def test_hidden_disappearance_changes_truth_but_not_passive_output():
    x = np.zeros((2, 9, 4), dtype=np.float32)
    x[:, 0, 2] = 1
    x[:, :, 0] = 1
    x[1, 4, 0] = 0
    dt = np.full((2, 9), 50)
    dt[:, 0] = 0
    mask = np.ones_like(dt, dtype=bool)
    mask[:, 4] = False
    truth = tp.labels(x, dt)
    assert truth[:, -1].tolist() == [1, 0]
    for arm in gc.PASSIVE:
        pred, seen, *_ = gc.simulate(arm, x, dt, mask, mask)
        np.testing.assert_array_equal(seen, mask)
        np.testing.assert_array_equal(pred[0], pred[1])
    pred, seen, _, cost = gc.simulate("track", x, dt, mask, mask)
    assert seen.all() and cost["extra_reads"] == 2
    np.testing.assert_array_equal(pred, truth)
    pred, seen, _, cost = gc.simulate("track_lossy", x, dt, mask, mask)
    assert not pred.any() and cost["failed_extra_reads"] == 2
    np.testing.assert_array_equal(seen, mask)


@pytest.mark.parametrize("goal", [1, 2])
def test_pending_confirmation_cannot_survive_a_command(goal):
    clock = gc.Clock("confirm")
    both = (1, 1)
    clock.observe(both, 1, 0, False)
    assert clock.observe(both, 0, 400, True) == (0, False, True)
    assert (clock.low, clock.high) == (0, 400)
    assert clock.observe(both, goal, 80, False)[0] == 0
    assert (clock.low, clock.high) == (0, 0)
    assert clock.observe(both, 0, 399, False)[0] == 0
    assert clock.observe(both, 0, 1, False)[0] == goal
    assert clock.observe(both, 0, 30, False)[0] == 0


def test_uncertain_first_sighting_requests_only_future_frames():
    clock = gc.Clock("gap_probe")
    assert clock.observe((0, 1), 1, 0, False) == (0, False, False)
    assert clock.observe((1, 1), 0, 430, True) == (0, True, True)
    assert (clock.low, clock.high) == (0, 430)
    assert clock.observe((0, 1), 0, 45, False) == (0, False, False)
    assert clock.low == clock.high == 0


def test_commands_are_not_droppable():
    _, _, x, dt, mask, available = next(gc.datasets())
    mask[:, 0] = False
    with pytest.raises(ValueError, match="lossless"):
        gc.simulate("track", x, dt, mask, available)


def test_no_fractional_timing_or_implicit_mask_casts():
    _, _, x, dt, mask, available = next(gc.datasets())
    with pytest.raises(ValueError, match="integer"):
        gc.simulate("track", x, dt.astype(float), mask, available)
    with pytest.raises(ValueError, match="masks"):
        gc.simulate("track", x, dt, mask.astype(int), available)


def test_causal_prefix_and_exact_interval_enclosure():
    _, _, x, dt, mask, available = next(gc.datasets())
    for arm in gc.ARMS:
        full = gc.simulate(arm, x, dt, mask, available)
        prefix = gc.simulate(arm, *(z[:, :13] for z in (x, dt, mask, available)))
        for index in range(3):
            np.testing.assert_array_equal(full[index][:, :13], prefix[index])
    # Reconstruct true age only for this offline invariant check.
    for row, times, retained in zip(x, dt.cumsum(1), mask, strict=True):
        clock = gc.Clock("reset")
        start = None
        last = 0
        for t, obs in enumerate(row):
            pulse = int(obs[2]) + 2 * int(obs[3])
            if pulse:
                goal = pulse
                start = None
            if not obs[goal - 1]:
                start = None
            elif start is None:
                start = times[t]
            if retained[t]:
                clock.observe(obs[:2], pulse, times[t] - times[last], t > last + 1)
                if not clock.done:
                    age = 0 if start is None else times[t] - start
                    assert clock.low <= age <= clock.high
                last = t


def test_published_replay_and_frozen_gate_baseline():
    report = gc.run()
    assert report == json.loads((ARCHIVE / "gap_clock.json").read_text("utf8"))
    old = json.loads((ARCHIVE / "time.json").read_text("utf8"))
    historical = report["suites"]["legacy"]["arms"]["direct"]["full_at_kept"]
    _, _, x, _, mask, _ = next(gc.datasets())
    gates = tp.symbols(tp.visibility_labels(x)[mask].reshape(len(x), -1))
    for run in old["explicit_clock"]["runs"]:
        suite = run["suites"]["dropped"]
        assert suite["gate_errors"] == 0 and suite["gate"] == gates
        expected = suite["thresholds"]["400"]["against_full_at_kept"]
        assert {k: historical[k] for k in expected} == expected
    cases = report["legacy_false_review"]
    assert len(cases) == historical["false_actions_on_wait"] == 8
    assert sum(bool(r["eligible_steps"]) for r in cases) == 3
    assert all(r["fired_steps"]["track"] == r["eligible_steps"][:1] for r in cases)
    for suite in report["suites"].values():
        arms = suite["arms"]
        for left, right in (
            ("lossy_direct", "track_lossy"),
            ("random_direct", "random_reset"),
        ):
            assert arms[left]["read_mask"] == arms[right]["read_mask"]
            assert arms[left]["cost"] == arms[right]["cost"]
        for key in ("track", "track_lossy", "gap_probe", "reset", "random_reset"):
            assert arms[key]["full"]["unsafe_at_fire"] == 0
        for row in arms.values():
            data, cost = row["full"], row["cost"]
            total = data["action_exact"] + sum(data["action_errors"].values())
            assert total == data["action_requests"]
            assert cost["reads"] == suite["base_reads"] + cost["extra_reads"]
            assert cost["reads"] == sum(s.count("+") for s in row["read_mask"])
