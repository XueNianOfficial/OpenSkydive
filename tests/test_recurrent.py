"""Regression tests for the stage-four memory, attention and transaction boundary."""

import numpy as np
import pytest
import torch

from openskydive.pixels.evaluate import Panel, words
from openskydive.recurrent.agent import CENTER, SIDE, Agent, align, load_models
from openskydive.recurrent.evaluate import episode
from openskydive.recurrent.model import OUT, RecurrentTransformer, gather_index
from openskydive.recurrent.retention import screens


@pytest.fixture(scope="module")
def trained():
    if not (OUT / "memory.safetensors").exists():
        pytest.skip("Run stage-four training first")
    torch.set_num_threads(1)
    return load_models(), words()


def test_motion_never_wraps():
    data = torch.zeros(SIDE**2, 1)
    data[0] = data[CENTER] = 1
    shifted = align(data, (1, 0))
    assert shifted.sum() == shifted[CENTER - 1] == 1
    assert data.sum() == 2


def test_masked_attention_and_batch_isolation():
    model = RecurrentTransformer()
    h = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    edges = torch.tensor([[[-1, -1], [0, -1], [1, -1]]]).expand(2, -1, -1)
    nxt = model(h, gather_index(edges), edges >= 0, h.bool())
    assert torch.isfinite(nxt).all()
    assert nxt[0, 0] == 1 and nxt[0, 2] == 0
    assert torch.equal(nxt[1], torch.zeros(3))


def test_stale_thought_screen_and_message(trained):
    models, text = trained
    agent, env = Agent(*models), Panel(3000)
    assert not any(hasattr(agent, k) for k in ("pos", "cells", "cargo", "desired"))
    assert agent.see(env.screen()) and agent.instruct(text[0, 0])
    action = agent.propose()
    assert agent.begin(action)
    assert agent.see(env.screen().copy()) and agent.held is action
    plan = agent.plan
    assert not agent.advance(agent.interrupt)
    assert agent.plan is plan and agent.commit(action) is None
    old, latest = agent.interrupt(), agent.interrupt()
    assert not agent.instruct(text[0, 0], old)
    assert agent.instruct(text[0, 1], latest)
    assert not agent.advance(lambda: agent.see(np.zeros((1, 1, 3), dtype=np.uint8)))
    assert agent.propose() is None


def test_same_final_rgb_opposite_decisions(trained):
    models, text = trained
    last = []
    for swap in (0, 1):
        a = Agent(*models)
        assert a.instruct(text[0, 0])
        for delay, frame in screens(6112, swap):
            assert a.see(frame)
            if delay == 128:
                break
        last.append(frame)
        assert a.propose().xy == (72 + 96 * swap, 120)
    assert np.array_equal(*last)


def test_changed_pixels_cancel_pending_action(trained):
    models, text = trained
    for seed in range(3010, 3040):
        a, env = Agent(*models), Panel(seed)
        assert a.instruct(text[0, 0]) and a.see(env.screen())
        pending = a.propose()
        assert a.begin(pending)
        if env.close_if_possible(pending.xy):
            break
    else:
        pytest.fail("No closable exit")
    assert not a.advance(lambda: a.see(env.screen()))
    assert a.commit(pending) is None
    assert a.plan.depth == 0 and a.propose().xy != pending.xy


def test_three_switches_and_negative_control(trained):
    models, text = trained
    row = episode(models, text, 3000, 1, "three_switches")
    assert row["success"] and row["stale"] == 0 and row["closed"]
    assert [e["new"] for e in row["events"]] == [1, 0, 1]
    assert all(e["changed"] for e in row["events"])
    assert not episode(models, text, 3000, 1, "ignore_changes")["success"]
    assert not episode(models, text, 3000, 1, "one_step")["success"]


def test_adaptive_precomputation_finishes_before_the_next_message(trained):
    models, text = trained
    a = Agent(*models)
    assert a.instruct(text[0, 0])
    for delay, frame in screens(6114, 0):
        assert a.see(frame)
        if delay == 0:
            break
    for _ in range(8):
        if not a.advance(until_ready=True):
            break
    assert not a.advance(until_ready=True)
    before = a.rounds
    left = a.propose()
    assert left.xy == (72, 120) and a.begin(left)
    token = a.interrupt()
    assert a.instruct(text[0, 1], token) and a.commit(left) is None
    assert a.propose().xy == (168, 120) and a.rounds == before
