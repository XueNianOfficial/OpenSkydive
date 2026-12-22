"""Checks for partial observations, camera registration and asynchronous corrections."""

import numpy as np
import pytest
import torch

from openskydive.pixels.agent import Agent, load_models
from openskydive.pixels.evaluate import run, words
from openskydive.pixels.net import OUT, ROOT
from openskydive.pixels.panel import Panel, plus


@pytest.fixture(scope="module")
def resources():
    if not all(
        f.exists()
        for f in (
            OUT / "pixel.safetensors",
            ROOT / "artifacts/routes/planner.safetensors",
            ROOT / "artifacts/routes/inputs.safetensors",
        )
    ):
        pytest.skip("Needs trained stage 2 and stage 3 models")
    torch.set_num_threads(1)
    return load_models(), words()


def test_observe_only_pixels(resources):
    models, vocab = resources
    env = Panel(3000)
    agent = Agent(*models)
    frame = env.screen()
    assert agent.see(frame)
    assert agent.pos == (0, 0) and all(r == 1 for r, _ in agent.cells.values())
    assert len(agent.cells) < len(env.adj)
    assert agent.instruct(vocab[0, 0])
    move = agent.propose()
    assert move.purpose == "explore"
    assert agent.begin(move)
    assert agent.see(frame.copy()) and agent.commit(move) == move.xy
    # The first click was deliberately never applied to the panel.
    assert agent.propose() is None
    assert agent.see(frame.copy()) and agent.pos == (0, 0)
    again = agent.propose()
    assert again.xy == move.xy and agent.begin(again)
    env.click(agent.commit(again))
    assert agent.see(env.screen())
    assert agent.pos != (0, 0) and plus(env.start, agent.pos) == env.pos


def test_screen_invalidates_and_repeated_frame_does_not(resources):
    models, vocab = resources
    env = Panel(3000)
    a = Agent(*models)
    a.instruct(vocab[0, 0])
    assert a.see(env.screen())
    move = a.propose()
    assert a.begin(move)
    assert a.see(env.screen())
    assert a.held is move
    assert not a.see(np.zeros((240, 240, 3), np.uint8))
    assert a.commit(move) is None and a.propose() is None


def test_text_encoder_race(resources):
    models, vocab = resources
    a = Agent(*models)
    assert a.instruct(vocab[0, 0]) and a.see(Panel(3002).screen())
    pending = a.propose()
    assert a.begin(pending)
    first = a.interrupt()
    last = a.interrupt()
    assert a.commit(pending) is None and a.propose() is None
    assert not a.instruct(vocab[0, 0], first)
    assert a.instruct(vocab[0, 1], last)
    assert not a.instruct(vocab[0, 0], last)
    assert a.desired == 1


def test_counterfactual_history_and_closure(resources):
    models, vocab = resources
    pairs = [run(3000, i, models, vocab, trace=True) for i in (0, 1)]
    first, second = pairs
    assert all(
        r["success"]
        and r["closure"]
        and not r["bad_cells"]
        and not r["pose_errors"]
        and not r["old_screen_commits"]
        for r in pairs
    )
    k = next(i for i, d in enumerate(second["trace"]) if d.get("event") == "switch")
    assert first["trace"][:k] == second["trace"][:k]
    assert first["trace"][k]["xy"] == second["trace"][k]["xy"]
    assert first["trace"][k + 1]["xy"] != second["trace"][k + 1]["xy"]
    blind = run(3000, 1, models, vocab, mode="blind_commit")
    assert blind["old_screen_commits"] == blind["rejected_actions"] == 1
    assert blind["success"]


def test_new_pixels_supersede_inflight_plan(resources):
    models, vocab = resources
    # A new camera frame arrives after the background computation and before
    # publication. Neither the old state nor its pending click may survive.
    for seed in range(3000, 3020):
        env = Panel(seed)
        a = Agent(*models)
        assert a.instruct(vocab[0, 0]) and a.see(env.screen())
        action = a.propose()
        if env.close_if_possible(action.xy):
            break
    else:
        pytest.fail("No closable exit")
    assert a.begin(action)
    previous = a.cache
    assert not a.advance(lambda: a.see(env.screen()))
    assert a.cache is not previous and a.commit(action) is None
    replacement = a.propose()
    assert replacement is not None and replacement.xy != action.xy


def test_unknown_motion_fails_closed(resources):
    models, vocab = resources
    a = Agent(*models)
    env = Panel(3000)
    assert a.see(env.screen()) and a.instruct(vocab[0, 0])
    pending = a.propose()
    assert a.begin(pending)
    # Simulate a frame discontinuity outside the one-hop camera assumption.
    env.pos = max(
        env.adj, key=lambda p: abs(p[0] - env.start[0]) + abs(p[1] - env.start[1])
    )
    assert not a.see(env.screen())
    assert a.commit(pending) is None and a.propose() is None
