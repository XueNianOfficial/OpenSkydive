"""Offline causal and action equivalence checks for one delayed retry."""

import gzip
import json
from collections import Counter

import numpy as np
import pytest

from openskydive.flow import reacquire as study
from openskydive.flow import reacquire_expert, reacquire_timing
from openskydive.flow.reacquire_control import Recovery, Router, confirm, least_squares
from openskydive.flow.servo_pixels import render


@pytest.fixture(scope="module")
def replay():
    data, items, router = study.experiment()
    raw = gzip.decompress(study.BASE.with_name("reacquire.json.gz").read_bytes())
    assert raw == study.encode(data)
    return data, items, router


def test_replay_and_no_trajectory_reuse_in_training(replay):
    data, items, _ = replay
    assert len(data["cases"]) == 768
    assert len(items) == 396 and len(set(items)) == 204
    inputs = {tuple(np.asarray(h).ravel()) for h, _ in items}
    for seed in study.SEEDS:
        training, _ = reacquire_expert._training(np.random.default_rng(seed), 16384)
        assert inputs.isdisjoint(map(tuple, training.reshape(-1, 12)))


def test_identity_really_skips_and_masked_control_computes():
    class Spy:
        calls = 0

        def scale(self, history):
            self.calls += 1
            return 1.25

    expert = Spy()
    route = Router(expert)
    h = ((10, 0, 8, 0),) * 3
    assert least_squares(h) == 1.25
    assert route("routed", h, (8, -8)) == ((8, -8), False)
    assert expert.calls == 0
    assert route("masked", h, (8, -8)) == ((8, -8), True)
    assert route("dense", h, (8, -8)) == ((10, -10), True)
    assert route("routed", h, (-9, 0)) == ((-11, 0), True)
    assert expert.calls == 3
    with pytest.raises(ValueError):
        route("unknown", h, (0, 0))


def test_unobservable_change_cannot_rewrite_actions(replay):
    data, _, _ = replay
    groups = {
        s: [c for c in data["cases"] if c["scene"] == s]
        for s in ("turn", "drift", "late")
    }
    for turn, drift, late in zip(*groups.values(), strict=True):
        assert turn["request"] == drift["request"] == late["request"]
        for a, b, c in zip(turn["runs"], drift["runs"], late["runs"], strict=True):
            for name, r in a.items():
                assert r["command"] == b[name]["command"] == c[name]["command"]
                expected = "miss" if r["click_ms"] else "abstain"
                assert c[name] == {**r, "outcome": expected}


def test_actions_rechecked_and_first_click_is_final(replay):
    data, _, _ = replay
    clicks = Counter()
    for case in data["cases"]:
        if case["guard"]["click_ms"] is not None:
            assert case["guard"]["click_ms"] == 116
            assert case["request"] is None and "runs" not in case
            clicks[case["guard"]["outcome"]] += 1
        if case["request"] is None:
            continue
        for policies in case["runs"]:
            assert policies["masked"] == {**policies["routed"], "invoked": True}
            assert all(
                r["move_ms"] == 132 and r["click_ms"] in (164, None)
                for r in policies.values()
            )
    assert clicks == {"hit": 276, "miss": 84}


def test_drop_uses_visible_history_and_preserves_out_of_bounds_aim(replay):
    data, _, _ = replay
    case = next(c for c in data["cases"] if c["index"] == 514 and c["scene"] == "drop")
    history, residual = case["request"]
    assert residual == (1, 6)
    assert len(history) == 3
    r = case["runs"][0]["routed"]
    # Aim y=69 exceeds the screen. A later recheck uses the observed edge.
    assert not r["invoked"] and r["position"] == (59, 63) and r["outcome"] == "hit"


def test_missing_feedback_fails_closed():
    recovery = Recovery((10, 10))
    image = render((10, 10), (10, 10), "hotspot")
    recovery.observe(7, image)
    assert recovery.request() is None
    assert confirm(image, image)
    assert not confirm(image, render((10, 10), (10, 10), "hidden"))
    assert not confirm(render(None, (10, 10), "hotspot"), image)


@pytest.mark.parametrize("matched", [False, True])
def test_paired_timing_replay(replay, matched):
    _, items, router = replay
    name = "reacquire_matched.json.gz" if matched else "reacquire_timing.json.gz"
    archive = json.loads(gzip.decompress(study.BASE.with_name(name).read_bytes()))
    if matched:
        items = list(dict.fromkeys(items))
    arms = reacquire_timing.MATCHED if matched else reacquire_timing.ARMS
    report = reacquire_timing.report(items, router, archive, arms=arms)
    assert report["pairs"] == len(items) * 4
    assert report["arms"][arms[2]]["invoked"] == len(items) * 4
    assert report["arms"]["routed"]["invoked"] == (584 if matched else 1240)
    archive["samples"][0][2][0][0] = "unknown"
    with pytest.raises(ValueError, match="invalid call"):
        reacquire_timing.report(items, router, archive, arms=arms)
