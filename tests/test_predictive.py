"""Checks for predictions, error correction and motion-conditioned visual reuse."""

import pytest
import torch

from openskydive.pixels.panel import Panel
from openskydive.predictive.agent import Agent, load_models, match
from openskydive.predictive.evaluate import Disturbed, Pulse
from openskydive.predictive.model import OUT, STAY, load_transition
from openskydive.recurrent.evaluate import episode, words


@pytest.fixture(scope="module")
def trained():
    if (
        not (OUT / "adapted.safetensors").exists()
        or not (OUT / "transition.safetensors").exists()
    ):
        pytest.skip("Run predictive.train and predictive.adapt")
    torch.set_num_threads(1)
    return load_models(), load_transition(), words()


def test_no_guess_on_ambiguous_screen():
    with pytest.raises(ValueError):
        match(
            torch.zeros(5, 25, 153),
            torch.zeros(25, 153),
            torch.ones(5, 25, dtype=torch.bool),
        )


def test_missed_click_does_not_move_memory(trained):
    models, net, text = trained
    a = Agent(*models, transition=net, sparse=True)
    env = Panel(19204)
    assert a.instruct(text[0, 0]) and a.see(env.screen())
    first = a.propose()
    assert a.begin(first) and a.commit(first) == first.xy
    assert not a.ready and a.propose() is None
    assert a.see(env.screen())
    assert a.last_motion == STAY and a.events["no_effect"] == 1
    assert a.verified is None and a.propose().xy == first.xy


def test_rewrite_during_flight_does_not_publish_old_subgoal(trained):
    models, net, text = trained
    a = Agent(*models, transition=net, sparse=True)
    env = Panel(19003)
    assert a.instruct(text[1, 0]) and a.see(env.screen())
    first = a.propose()
    assert a.begin(first)
    env.click(a.commit(first))
    token = a.interrupt()
    assert a.instruct(text[1, 1], token)
    assert a.see(env.screen()) and a.verified is None
    assert a.goal() == 1 and a.events["reused_tiles"] > 0


def test_reject_jump_and_preserve_anchor(trained):
    models, net, text = trained
    a = Agent(*models, transition=net, sparse=True)
    env = Panel(19119)
    assert a.instruct(text[0, 0]) and a.see(env.screen())
    first = a.propose()
    assert a.begin(first)
    saved = a.past_logits
    env.pos = max(
        env.adj, key=lambda p: abs(p[0] - env.start[0]) + abs(p[1] - env.start[1])
    )
    assert not a.see(env.screen()) and a.commit(first) is None
    assert a.past_logits is saved and a.propose() is None
    env.pos = env.start
    assert a.see(env.screen()) and a.propose().xy == first.xy


@pytest.mark.parametrize("panel", [Disturbed, Pulse])
def test_correct_slip_pickup_and_road_change(trained, panel):
    models, net, text = trained

    def run(sparse):
        def factory(*args, **kwargs):
            nonlocal agent
            agent = Agent(*args, transition=net, sparse=sparse, **kwargs)
            return agent

        agent = None
        row = episode(
            models,
            text,
            19261,
            1,
            "three_switches",
            agent_factory=factory,
            panel_factory=panel,
        )
        assert row["success"] and row["stale"] == row["rejected"] == 0
        assert agent.events["unexpected_move"] == agent.events["road_change"] == 1
        assert agent.events["no_effect"] == 2
        return row["trace"]

    assert run(True) == run(False)
