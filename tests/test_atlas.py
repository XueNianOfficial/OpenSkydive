import asyncio
from types import SimpleNamespace

import pytest
import torch

from openskydive.atlas import CODES, HEIGHT, WIDTH
from openskydive.atlas.agent import Agent, Proposal, Unresolved
from openskydive.atlas.model import Archive, Pointer
from openskydive.atlas.screens import render
from openskydive.atlas.semantic import Qwen, parse


def test_plan_parser_preserves_order_and_multiplicity():
    assert parse("邮件 | 主页 | 邮件 | 常用\n") == "DBDX"
    assert parse("相机 | 记住 | 主页 | 常用") == "FMBX"
    assert parse("-") == ""
    for raw in ("", "邮件|", "天气", "邮件\n点击相机", "|".join(["主页"] * 9)):
        with pytest.raises(ValueError):
            parse(raw)


def test_update_is_soft_and_scoped_to_alias():
    bank = Archive()
    a, b = torch.eye(2)
    with pytest.raises(LookupError):
        bank.read("A")
    bank.write("A", a, 0.99)
    bank.write("B", a, 0.01)
    with pytest.raises(LookupError):
        bank.read("B")
    # Repeated sub-deadzone writes must not decay stored memory.
    for _ in range(500):
        bank.write("A", b, 0.003)
    assert float(bank.read("A")[0]) > 0.999
    bank.write("A", b, 0.1)
    assert 0 < float(bank.read("A")[1]) < 0.2
    bank.write("B", b, 0.98)
    assert int(bank.read("B").argmax()) == 1
    assert int(bank.read("A").argmax()) == 0


def test_fast_interrupt_and_transition_verification():
    import numpy as np

    from openskydive.atlas.actions import (
        FastInterrupt,
        StagnationTracker,
        frame_delta,
        verify_transition,
    )

    assert FastInterrupt.is_hard_stop("算了")
    assert FastInterrupt.is_hard_stop("停下！")
    assert FastInterrupt.is_hard_stop("-")
    assert not FastInterrupt.is_hard_stop("打开相机")
    assert FastInterrupt.is_preempt_cue("等一下，改成打开邮件")

    frame_a = np.zeros((100, 100, 3), dtype=np.uint8)
    frame_b = frame_a.copy()
    ok_same, stats_same = verify_transition(frame_a, frame_b, [50, 50])
    assert not ok_same and stats_same["local_l1"] == 0.0
    assert frame_delta(frame_a, frame_b)["changed"] is False
    frame_b[40:60, 40:60] = 200
    ok_diff, stats_diff = verify_transition(frame_a, frame_b, [50, 50])
    assert ok_diff and stats_diff["local_l1"] > 10.0
    assert frame_delta(frame_a, frame_b)["changed"] is True

    tracker = StagnationTracker(limit=2)
    assert not tracker.record("key_press:up", False)
    assert not tracker.record("key_press:left", False)
    # A-B-A oscillation must still be caught after the second failure of 'up'.
    assert tracker.record("key_press:up", False)
    assert set(tracker.blocked_actions()) == {"key_press:up", "key_press:left"}
    tracker.record("key_press:right", True)
    assert tracker.blocked_actions() == []


def test_session_preempt_and_verify_retry(monkeypatch):
    import numpy as np

    from openskydive.atlas.model import Update
    from openskydive.atlas.runtime import Session

    monkeypatch.setattr(Update, "load", lambda: None)
    cancelled = []
    clicks = []
    frames = [
        np.zeros((100, 100, 3), dtype=np.uint8),
        np.zeros((100, 100, 3), dtype=np.uint8),  # unchanged -> triggers retry
        np.zeros((100, 100, 3), dtype=np.uint8),
        np.full((100, 100, 3), 255, dtype=np.uint8),  # changed -> commits
    ]

    class Env:
        def __init__(self):
            self.idx = 0

        async def observe(self):
            rgb = frames[min(self.idx, len(frames) - 1)]
            self.idx += 1
            return SimpleNamespace(rgb=rgb, seq=self.idx, ms=1.0)

        async def click(self, xy):
            clicks.append(xy)

        async def cancel_active(self):
            cancelled.append(True)

    run = Session(Env(), None, verify=True)
    run.install("打开邮件", "邮件")
    run.agent.propose = lambda frame, source=None: Proposal(
        run.agent.epoch, "D", False, [50, 50], torch.ones(96), {}
    )
    asyncio.run(run.one())
    assert len(clicks) == 1
    assert run.agent.pending == "D"
    assert run.events[-1]["type"] == "verify_retry"
    asyncio.run(run.one())
    assert len(clicks) == 2
    assert run.agent.pending == ""
    assert run.history[-1]["verified"] is True

    epoch, ms = asyncio.run(run.preempt("算了"))
    assert cancelled == [True]
    assert ms < 50.0
    assert run.events[-1]["type"] == "preempt" and run.events[-1]["hard_stop"] is True


def test_superseded_plan_and_device_event_are_discarded(monkeypatch):
    from openskydive.atlas.model import Update

    monkeypatch.setattr(Update, "load", lambda: None)
    a = Agent(SimpleNamespace())
    epoch = a.interrupt()
    assert a.install(epoch, "搜索|邮件")
    p = Proposal(epoch, "A", False, [16, 16], torch.ones(96), {})
    assert a.valid(p)
    fresh = a.interrupt()
    assert not a.install(epoch, "邮件")
    assert a.install(fresh, "搜索|主页")
    with pytest.raises(Unresolved, match="stale action"):
        a.commit(p)
    assert a.pending == "AB"
    p.epoch = fresh
    p.navigate = True
    a.commit(p)
    assert a.pending == "AB" and a.last is None
    assert not a.valid(p)
    p.epoch = a.epoch
    p.navigate = False
    a.commit(p)
    assert a.pending == "B" and a.last is not None


def test_no_fixed_attention_peak_or_permuted_readout():
    q = torch.eye(4)
    z = q[torch.tensor([3, 1, 0, 2])][None]
    assert Pointer.scores(q, z).argmax(-1).tolist() == [[2, 1, 3, 0]]
    assert Pointer.scores(q.flip(0), z).argmax(-1).tolist() == [[0, 3, 1, 2]]


def test_stronger_check_only_after_refusal_and_no_old_click(monkeypatch):
    from openskydive.atlas.model import Update
    from openskydive.atlas.runtime import Session

    monkeypatch.setattr(Update, "load", lambda: None)
    teacher = object()
    calls = []

    class Env:
        async def observe(self):
            return SimpleNamespace(rgb=None)

        async def click(self, xy):
            raise AssertionError("obsolete action executed")

    run = Session(Env(), None, teacher=teacher)
    run.install("first", "邮件")

    def propose(frame, source=None):
        calls.append(source)
        if source is None:
            raise Unresolved("low confidence")
        return Proposal(run.agent.epoch, "D", False, [50, 32], torch.ones(96), {})

    run.agent.propose = propose
    asyncio.run(run.one(replace=("replacement", "相机")))
    assert calls == [None, teacher]
    assert run.agent.pending == "F"
    assert run.events[-1]["type"] == "discard"


@pytest.mark.parametrize("style", ["grid", "bar", "rail", "orbit"])
def test_screen_matches_physical_hit_area(style):
    rgb, points = render(7, CODES[:6], style)
    assert rgb.shape == (HEIGHT, WIDTH, 3)
    assert set(points) == set(CODES[:6] + ">")
    for a, (x, y) in points.items():
        assert 30 <= x < WIDTH - 30 and 30 <= y < HEIGHT - 30
        assert all(
            (x - p) ** 2 + (y - q) ** 2 > 60**2
            for b, (p, q) in points.items()
            if b != a
        )


def test_qwen_encode_goal_normalizes_and_caches():
    q = Qwen.__new__(Qwen)
    calls = []

    def fake_text(strings, prefix=None):
        calls.append(list(strings))
        if strings[0] == "打开邮件":
            return torch.tensor([[3.0, 4.0, 0.0]], dtype=torch.float32)
        return torch.tensor([[0.0, 5.0, 12.0]], dtype=torch.float32)

    q.text = fake_text

    v1 = q.encode_goal("打开邮件")
    assert v1.device.type == "cpu"
    assert v1.shape == (3,)
    assert torch.allclose(v1.norm(), torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(v1, torch.tensor([0.6, 0.8, 0.0]), atol=1e-6)
    assert calls == [["打开邮件"]]

    # Repeated goal (even with surrounding whitespace) hits cache.
    v2 = q.encode_goal("  打开邮件  ")
    assert calls == [["打开邮件"]]
    assert torch.allclose(v2, v1)

    # Mutating returned tensor must not corrupt cached embedding.
    v1[0] = 99.0
    v3 = q.encode_goal("打开邮件")
    assert torch.allclose(v3, v2)

    # New goal triggers a fresh encode.
    v4 = q.encode_goal("切回2048")
    assert len(calls) == 2 and calls[-1] == ["切回2048"]
    assert torch.allclose(v4, torch.tensor([0.0, 5.0 / 13.0, 12.0 / 13.0]), atol=1e-6)


def test_qwen_generate_stream_json_eos_stop_cancel_and_cap():
    vocab = {
        1: "{",
        2: '"a":',
        3: "1",
        4: "}",
        5: "extra",
        6: "tail",
        99: "<eos>",
    }

    class FakeTok:
        def __call__(self, prompt, return_tensors="pt", add_special_tokens=False):
            return {
                "input_ids": torch.tensor([[10, 11]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1]], dtype=torch.long),
            }

        def decode(self, ids, skip_special_tokens=True):
            return "".join(vocab[i] for i in ids if not (skip_special_tokens and i == 99))

    def make_qwen(token_stream):
        q = Qwen.__new__(Qwen)
        q.tok = FakeTok()
        q._eos_ids = {99}
        state = {"step": 0, "lm_calls": 0}

        def fake_lm(**kwargs):
            idx = state["step"]
            state["step"] += 1
            state["lm_calls"] += 1
            tok_id = token_stream[min(idx, len(token_stream) - 1)]
            hidden = torch.zeros((1, 1, 100), dtype=torch.float32)
            hidden[0, 0, tok_id] = 10.0
            return SimpleNamespace(last_hidden_state=hidden, past_key_values=("kv", idx))

        q._lm = fake_lm
        q._head = lambda h: h
        return q, state

    # 1. Normal EOS stop.
    q, state = make_qwen([1, 2, 3, 4, 99])
    text, count = q.generate_stream_json("prompt", max_new_tokens=16)
    assert text == '{"a":1}'
    assert count == 4

    # 2. Early stop via stop_fn before trailing tokens.
    q, state = make_qwen([1, 2, 3, 4, 5, 6, 99])
    text, count = q.generate_stream_json(
        "prompt", max_new_tokens=16, stop_fn=lambda s: s.endswith("}")
    )
    assert text == '{"a":1}'
    assert count == 4
    assert state["lm_calls"] == 4

    # 3. Mid-generation cancel_check.
    q, state = make_qwen([1, 2, 3, 4, 5, 6, 99])
    checks = {"n": 0}

    def cancel_after_two():
        checks["n"] += 1
        # Check #1 is pre-prefill, #2 is before tok 1, #3 is before tok 2, #4 is before tok 3.
        return checks["n"] >= 4

    text, count = q.generate_stream_json(
        "prompt", max_new_tokens=16, cancel_check=cancel_after_two
    )
    assert text == '{"a":'
    assert count == 2

    # 4. Pre-prefill cancel_check avoids any LM call.
    q, state = make_qwen([1, 2, 3, 4, 99])
    text, count = q.generate_stream_json(
        "prompt", max_new_tokens=16, cancel_check=lambda: True
    )
    assert text == "" and count == 0 and state["lm_calls"] == 0

    # 5. max_new_tokens cap stops cleanly without extra decode pass.
    q, state = make_qwen([1, 2, 3, 4, 5, 6])
    text, count = q.generate_stream_json("prompt", max_new_tokens=3)
    assert text == '{"a":1'
    assert count == 3
    assert state["lm_calls"] == 3
