"""Regression tests for the production stream pipeline. No GPU, weights or browser required."""

import asyncio
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openskydive.relay.desk import render, sample
from openskydive.relay.evaluate import CASES, score
from openskydive.relay.model import View
from openskydive.relay.runtime import MODES, Pipeline
from openskydive.relay.streams import instruction, plan


def test_literal_isolated_from_planner():
    assert instruction("打开相机，记录「不要点主页」") == ("打开相机", "不要点主页")
    assert instruction("打开邮件") == ("打开邮件", None)
    for text in ["记录「丢失", "打开相机，写下「」", "点击「邮件」"]:
        with pytest.raises(ValueError):
            instruction(text)


@pytest.mark.parametrize("seed", [1, 23, 161, 99801])
def test_render_grid_aligned_with_hit_map(seed):
    rgb, hits, grid = render(sample(seed))
    assert rgb.shape == (576, 960, 3)
    assert len(hits) == 7 and np.count_nonzero(grid) == 9
    scores = torch.nn.functional.one_hot(torch.from_numpy(grid.copy()).long(), 30)
    score_map, indices = scores.view(-1, 30).max(0)
    view = View(score_map[1:], indices[1:])
    for k in "ABCDEFGHIJKL":
        kind, (x, y) = view.locate(k)
        px, py = hits.get(k, hits[">"])
        assert max(abs(x - px), abs(y - py)) < 10
        assert kind == ("open" if k in hits else "page")


class Language:
    tok = SimpleNamespace(apply_chat_template=lambda rows, **kw: rows[-1]["content"])

    def __init__(self, fn):
        self.generate_stream_json = fn


def test_partial_token_not_a_goal_and_no_forbidden_prefix():
    seen = []

    def emit(prompt, n, prefix, cancel):
        prefix("相")
        assert not seen
        prefix("相机|邮")
        assert seen == ["F"]
        prefix("相机|邮件")
        return "相机|邮件", 4

    plan(Language(emit), "x", True, seen.append, lambda: False)
    assert seen == ["F", "D"]
    with pytest.raises(ValueError):
        plan(Language(lambda *args: ("记住", 1)), "x", True, seen.append, lambda: False)


class Frames:
    def __init__(self, answers=None):
        self.seq = 0
        self.vision = self
        self.receipt = self
        self.answers = iter(answers or [])

    async def get(self, after, seq=0):
        self.seq += 1
        assert seq < self.seq
        return SimpleNamespace(
            view=self,
            frame=SimpleNamespace(rgb=None, ms=1, seq=self.seq),
            start=0,
            end=0.001,
        )

    def locate(self, key):
        return "open", key

    def judge(self, *args):
        return next(self.answers, "accept"), [1, 0, 0]

    def changed(self, *args):
        return 0


def test_real_overlap_and_preempt_during_click():
    async def test():
        entered = threading.Event()
        new_started = threading.Event()
        calls = []

        def generate(prompt, n, prefix, cancel):
            if prompt == "旧任务":
                prefix("相机|")
                assert entered.wait(2), "click must run before generation completes"
                return "相机|邮件", 4
            new_started.set()
            return "主页", 1

        async def dispatch(kind, value, valid, preview):
            calls.append(value)
            if value == "F":
                entered.set()
                assert await asyncio.to_thread(new_started.wait, 2)
                assert not valid()

        p = Pipeline(Language(generate), Frames(), dispatch, MODES["parallel"])
        old = p.submit("旧任务，记录「禁止保存」")
        await old.first_open.wait()
        new = p.submit("新任务")
        await p.finish()
        assert calls == ["F", "B"]
        assert old.status == "cancelled" and new.status == "complete"
        assert p.actions[0]["interrupted"]

    asyncio.run(asyncio.wait_for(test(), 5))


def test_late_result_cannot_click_after_hard_stop():
    async def test():
        started = threading.Event()

        def generate(prompt, n, prefix, cancel):
            started.set()
            assert release.wait(2)
            assert cancel()
            return "相机", 1

        release = threading.Event()
        p = Pipeline(Language(generate), Frames(), None, MODES["parallel"])
        old = p.submit("打开相机")
        assert await asyncio.to_thread(started.wait, 1)
        stop = p.submit("暂停")
        release.set()
        await p.finish()
        assert not p.actions and stop.status == "stopped" and old.status == "cancelled"

    asyncio.run(asyncio.wait_for(test(), 5))


def test_wait_does_not_reclick_and_retries_bounded():
    async def test(answers):
        calls = []

        async def dispatch(kind, value, *args):
            calls.append(value)

        p = Pipeline(
            Language(lambda *args: ("邮件", 1)),
            Frames(answers),
            dispatch,
            MODES["parallel"],
        )
        req = p.submit("邮件")
        await p.finish()
        return req.status, calls

    assert asyncio.run(test(["wait", "wait", "accept"])) == ("complete", ["D"])
    assert asyncio.run(test(["retry"] * 7)) == ("failed", ["D"] * 3)


def test_no_save_after_truncated_or_invalid_plan():
    async def test():
        async def dispatch(kind, *args):
            assert kind != "save"

        p = Pipeline(
            Language(lambda *args: ("邮件", 32)), Frames(), dispatch, MODES["parallel"]
        )
        req = p.submit("打开邮件，记录「测试」")
        await p.finish()
        assert req.status == "failed" and not p.actions

    asyncio.run(test())


def test_evaluator_counts_wrong_window_and_stale_actions():
    desk = SimpleNamespace(
        log=[
            {"event": "E", "outcome": "applied", "redirected": "H"},
            {"event": "E", "outcome": "applied"},
            {"event": "I", "outcome": "applied"},
        ],
        notes={},
        saves=[],
        opens="HEI",
        scene=SimpleNamespace(window="I"),
    )
    assert score(desk, CASES[5], 0, True, False) == (True, False)
    assert score(desk, CASES[5], 1, True, False) == (False, False)
    assert score(desk, CASES[5], 0, False, False) == (False, False)
