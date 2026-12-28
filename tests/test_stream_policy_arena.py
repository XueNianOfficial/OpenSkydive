"""Pure NumPy controls. No model or final test seed."""
from dataclasses import replace

import numpy as np
import pytest

from openskydive.stream_policy import arena as a
from openskydive.stream_policy import evaluate as e


def _script(d, log=None):
    def act(rgb, text, dt, prev, t):
        t = t or 0
        if log is not None:
            log.append((rgb.copy(), list(text), dt.copy(), prev.copy()))
        return d["action"][:, t], d["target"][:, t], t + 1
    return act


@pytest.mark.parametrize("split", ["train", "dev"])
def test_expert(split):
    p = a.make_schedule(64, np.random.default_rng(51), split=split, tasks=a.TASKS)
    d = a.demonstrations(p)
    folds = a.layout_fold(p.objects)
    assert np.isin(folds, a._FOLDS[split]).all()
    assert np.array_equal(folds, a.layout_fold(p.objects[:, ::-1]))
    assert d["rgb"].shape == (64, a.T, 64, 96, 3)
    assert d["rgb"].dtype == np.uint8
    assert np.all((d["action"] == a.MOVE) == (d["target"] >= 0))
    ok = d["valid"][:, 1:]
    assert np.array_equal(d["prev_action"][:, 1:][ok], d["action"][:, :-1][ok])
    s = e.summarize(p, e.rollout(p, _script(d)))
    assert (s["success"], s["accepted"], s["correct_cancel"]) == (64, 48, 16)
    assert s["immediate_cancel"] == 16
    assert s["stale_move"] == s["residual_held"] == 0
    with pytest.raises(ValueError):
        a.demo_batch(4, np.random.default_rng(73), split="test")


def test_wrong_drop_is_accepted_but_fails_intent():
    p = a.make_schedule(1, np.random.default_rng(35), split="dev", tasks=("stable",))
    d = a.demonstrations(replace(p, first=p.second))
    s = e.summarize(p, e.rollout(p, _script(d)))
    assert s["wrong_accept"] == s["bad_release"] == 1
    assert s["success"] == 0


def test_clock_counterfactual_does_not_change_pixels():
    p = a.make_schedule(1, np.random.default_rng(995), split="dev", tasks=("timed",))
    near = a._distance(p.objects[:, :1], p.objects[:, 1:5]).argmin(axis=1)
    slow = replace(p, first=near, dt_ms=np.array([[0] + [12] * (a.T - 1)]))
    fast = replace(slow, dt_ms=np.array([[0] + [52] * (a.T - 1)]))
    expert = a.demonstrations(fast)
    x, y = [], []
    b = e.rollout(fast, _script(expert, x), mode="no_clock")
    c = e.rollout(slow, _script(expert, y), mode="no_clock")
    for a1, a2 in zip(x, y, strict=True):
        assert all(np.array_equal(l, r) for l, r in zip(a1, a2, strict=True))
    assert b["accepted"][0] == c["accepted"][0] >= 0
    assert e.summarize(slow, c)["too_early"] == 1
    assert e.summarize(fast, b)["success"] == 1


def test_blind_drop_on_stop_invalid_swap_revise():
    p = a.make_schedule(4, np.random.default_rng(112), split="dev",
                        tasks=("stop", "invalid", "swap", "revise"))
    d = a.demonstrations(replace(p, task=np.full(4, a.STABLE)))
    h = e.rollout(p, _script(d))
    s = e.summarize(p, h)
    assert s["bad_release"] == 4 and s["accepted"] == 3
    assert s["success"] == s["immediate_cancel"] == 0
    assert not h["held"].any()

