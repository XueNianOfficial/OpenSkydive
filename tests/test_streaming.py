"""State boundaries, interrupt ordering, held-out splits, and optional real CUDA replay."""

import os
from threading import RLock
from types import SimpleNamespace

import pytest
import torch

from openskydive.recurrent.agent import Agent
from openskydive.streaming.cache import Hybrid, matching
from openskydive.streaming.controller import Controller
from openskydive.streaming.data import HOLD, samples
from openskydive.streaming.runtime import Result, Session


def test_splits_and_balance():
    sets = [{s for _, s, _ in samples(split)} for split in range(3)]
    assert not sets[0] & sets[2] and not sets[1] & sets[2]
    for band in range(3):
        assert [
            sum(k == band and label == a for k, _, label in samples(2))
            for a in range(3)
        ] == [12] * 3


def test_rewind_on_retokenization_or_shortening():
    checkpoints = {2: ([1, 2], None), 4: ([1, 2, 3, 4], None)}
    assert matching([1, 2, 3, 4, 5], checkpoints) == 4
    assert matching([1, 2, 3, 9, 5], checkpoints) == 2
    assert matching([1, 2], checkpoints) == 2
    assert matching([1, 7], checkpoints) == 0


def test_static_recurrent_and_kv_state():
    cfg = SimpleNamespace(
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=1,
        linear_key_head_dim=1,
        linear_num_value_heads=1,
        linear_value_head_dim=1,
        linear_conv_kernel_dim=2,
        num_key_value_heads=1,
        head_dim=1,
    )
    c = Hybrid(SimpleNamespace(config=cfg, embed_tokens=torch.nn.Embedding(3, 1)))
    addresses = [x.data_ptr() for x in c.buffers]
    c.positions = torch.tensor([1, 2])
    y = torch.ones(1, 1, 2, 1)
    c.update(y, y * 3, 1)
    c.update_recurrent_state(y[:, :, :1], 0)
    c.update_conv_state(torch.ones(1, 3, 2), 0)
    saved = c.snapshot()
    c.reset()
    c.restore(saved)
    assert c.kv.sum() == 8 and c.conv.sum() == 6 and c.rec.sum() == 1
    assert [x.data_ptr() for x in c.buffers] == addresses
    assert c.update_conv_state(torch.zeros(1, 3, 2), 0)[..., :2].sum() == 6


def fake():
    agent = Agent(None, None, SimpleNamespace(intent=lambda x, h: (None, x)), None)
    engine = SimpleNamespace(lock=RLock(), thresholds={32: 0.95}, prefix=([], None))
    c = Controller(engine, agent, mode="stream")
    return agent, c


def choice(p=0.99):
    return Result(torch.tensor([0.0, p, 1 - p]), 16, 54, 28, 0)


def test_partial_stop_and_weak_commands_never_commit():
    agent, c = fake()
    c.session.replace = lambda s: choice()
    assert not c.submit("去主站", final=False)[1]
    assert not agent.listened
    assert not c.submit("去备用站这事先停一停", final=True)[1]
    assert c.submit("换到备用站领取", final=True)[1]
    c.session.replace = lambda s: choice(0.84)
    assert not c.submit("改道", final=True)[1]
    assert not agent.listened and not c.session.text


def test_retracted_target_needs_a_fresh_destination():
    agent, c = fake()
    c.session.replace = lambda s: choice()
    assert not c.submit("去备用站的要求作废", final=True)[1]
    assert not c.submit("去备用站的要求作废，去主站", final=True)[1]
    assert c.submit("先前的计划作废，改去备用站", final=True)[1]
    assert not c.submit("先前的计划作废，改去备用站，先停一下", final=True)[1]
    assert not agent.listened


def test_late_result_cannot_supersede_new_interrupt():
    agent, c = fake()

    def submit_new(s):
        agent.interrupt()
        return choice()

    c.session.replace = submit_new
    assert not c.submit("前往主站", final=True)[1]
    assert not agent.listened
    assert Result(torch.full((3,), float("nan")), 32, 50, 0, 0).label == HOLD


@pytest.mark.skipif(
    os.environ.get("OPENSKYDIVE_CUDA_TEST") != "1",
    reason="Opt-in local Qwen CUDA integration",
)
def test_real_qwen_stream():
    from openskydive.streaming.runtime import Engine

    torch.set_num_threads(1)
    e = Engine()
    s = Session(e)
    text = samples(2)[-1][1]
    s.append(text[:-3])
    r = s.append(text[-3:])
    assert r.reused > 28
    assert torch.allclose(r.probs, Session(e).replace(text).probs, atol=1e-4)
    for phrase in ("换到主站领取", "换到备用站领取", "停一下"):
        a = Session(e, "eager").replace(phrase)
        b = Session(e, "graph").replace(phrase)
        c = Session(e, "reuse").replace(phrase)
        assert a.label == b.label == c.label
    with pytest.raises(ValueError):
        s.replace("操作" * 400)
