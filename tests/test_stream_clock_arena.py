"""V2 protocol tests. No outside files, sequestered schedules or OS input."""
from dataclasses import replace

import numpy as np
import pytest

from openskydive.stream_clock.arena import (
    CANCEL, DOWN, IGNORE, MOVE, TASKS, TRAIN_DT, TRAIN_MS, UP, WAIT, Arena,
    _TILES, _commands, demonstrations, layout_fold, make_schedule,
)
from openskydive.stream_clock.evaluate import (
    ReleaseGuard, development_plan, rollout, summarize, timing,
)


def demo_predictor(d):
    def predict(rgb, text, dt, prev, state):
        t = state or 0
        return d["action"][:, t], d["target"][:, t], t + 1
    return predict


def test_disjoint_layouts_and_crossed_timed_events():
    train = make_schedule(512, np.random.default_rng(91))
    dev = development_plan()
    assert set(layout_fold(train.objects)).isdisjoint(layout_fold(dev.objects))
    assert set(train.hold_ms) == {0, *TRAIN_MS}
    assert set(train.dt_ms[:, 1:].ravel()) == set(TRAIN_DT)
    assert not set(train.dt_ms[:, 1:].ravel()) & set(dev.dt_ms[:, 1:].ravel())
    assert not set(train.hold_ms[train.hold_ms > 0]) & set(dev.hold_ms)
    assert len(dev) == 224
    for k in range(len(TASKS)):
        assert np.bincount(dev.hold_ms[dev.task == k]).max() == 8
        assert set(dev.hold_ms[dev.task == k]) == {0, 90, 150, 190}


@pytest.mark.parametrize("guard", [False, True])
def test_all_development_teacher_replays_account_for_duration_and_cancellation(guard):
    plan = development_plan()
    demo = demonstrations(plan)
    h = rollout(plan, demo_predictor(demo), guard=guard)
    s = summarize(plan, h)
    assert s["n"] == s["success"] == 224
    assert s["correct_cancel"] == s["immediate_cancel"] == 64
    assert s["timed"]["first_eligible"] == s["timed"]["success"] == 120
    assert not s["too_early"] and not s["blocked_frames"] and not s["extra_frames"]
    assert not s["residual_held"] and not s["stale_move"]
    assert np.array_equal(h["raw_action"], h["action"])
    assert np.all(timing(plan, h)["extra_frames"][h["released"]] == 0)


def test_long_pause_and_fast_timing_horizon_can_exceed_attention_window():
    plan = make_schedule(2, np.random.default_rng(733), split="dev", dt_choices=[2],
                         tasks=["resume", "occlude"], hold_ms=[150, 190], horizon=135)
    plan = replace(plan, pause_steps=np.array([70, 76]))
    d = demonstrations(plan)
    h = rollout(plan, demo_predictor(d))
    assert summarize(plan, h)["success"] == 2
    assert (h["returned_at"] - h["changed_at"] == plan.pause_steps).all()
    assert (timing(plan, h)["elapsed_ms"] == plan.hold_ms).all()
    for idx in range(2):
        a = h["action"][idx, h["changed_at"][idx]:h["returned_at"][idx]]
        assert (a == WAIT).all()


def test_guard_only_overrides_early_up_and_feedback_is_executed_action():
    plan = make_schedule(1, np.random.default_rng(15), split="dev", hold_ms=190,
                         tasks=["stable"], dt_choices=[10], near_fraction=1)
    d = demonstrations(replace(plan, hold_ms=np.array([0])))
    steps = d["valid"].shape[1]
    received = []

    def impatient(rgb, text, dt, prev, state):
        t = state or 0
        received.append(prev[0])
        pos = min(t, steps-1)
        return d["action"][:, pos], d["target"][:, pos], t+1

    raw = rollout(plan, impatient)
    assert summarize(plan, raw)["wrong_accept"] == summarize(plan, raw)["too_early"] == 1
    assert not summarize(plan, raw)["success"]
    received.clear()
    safe = rollout(plan, impatient, guard=True)
    assert summarize(plan, safe)["success"] == 1
    blocked = np.flatnonzero(safe["blocked"][0])
    assert len(blocked) > 0
    assert np.all(safe["raw_action"][0, blocked] == UP)
    assert np.all(safe["action"][0, blocked] == WAIT)
    assert np.all(np.asarray(received)[blocked+1] == WAIT)
    assert timing(plan, safe)["elapsed_ms"][0] == 190
    g = ReleaseGuard(1)
    actual = g(np.array([CANCEL]), ["至少 200 毫秒"], np.array([3]), np.array([DOWN]))
    assert actual[0] == CANCEL


def test_external_rendering_and_text_can_change_without_privileged_policy_inputs():
    p = make_schedule(2, np.random.default_rng(10), tasks=["stable", "revise"], hold_ms=80)
    one = p.subset([1])
    original = Arena(one).observe()
    text = _commands(one)
    text[0][0] = "拖到蓝色框，按住80毫秒。"
    rgb, msg, dt, prev = Arena(one, commands=text, tiles=255 - _TILES).observe()
    assert np.array_equal(rgb, 255 - original[0])
    assert msg == [text[0][0]]
    assert dt.tolist() == [0] and prev.tolist() == [WAIT]
    assert one.objects.shape == (1, 5)
    with pytest.raises(ValueError, match="integer action"):
        Arena(one).step(np.array([MOVE], dtype=float), np.array([IGNORE]))
