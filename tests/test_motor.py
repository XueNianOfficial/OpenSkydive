import json

import pytest
import torch

from openskydive.grounding.net import Grounder
from openskydive.motor import ACTIONS, OUT
from openskydive.motor.agent import POINTERS, WRITERS, Agent
from openskydive.motor.features import read_frame
from openskydive.motor.joint import propagate
from openskydive.motor.live import load
from openskydive.motor.policy import Motor, memory_weights


def test_gate_training_matches_online_and_has_delayed_gradients():
    torch.manual_seed(35)
    g = torch.rand(2, 13, 3, requires_grad=True)
    v = torch.randn(2, 13, 3, 7, 19, requires_grad=True)
    actual = propagate(memory_weights(g), v)
    previous = torch.zeros_like(v[:, 0])
    for i in range(g.shape[1]):
        previous = torch.lerp(previous, v[:, i], g[:, i, :, None, None])
        torch.testing.assert_close(previous, actual[:, i], atol=1.0e-5, rtol=1.0e-5)
    actual[:, -1].square().mean().backward()
    assert g.grad[:, 0].abs().sum() > 0
    assert v.grad[:, 0].abs().sum() > 0


def test_overwrite_does_not_change_earlier_steps():
    gates = torch.tensor(
        [
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        ]
    )
    weight = memory_weights(gates)
    torch.testing.assert_close(
        weight[0, -1, :, 2],
        torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0]),
        atol=2.0e-6,
        rtol=0.0,
    )
    torch.testing.assert_close(
        weight[0, 3, :, 2], torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0])
    )
    assert weight[0, 4, 0, 0] == 1 and weight[0, 4, 1, 1] == 1


@pytest.mark.parametrize("variant", ["full", "no_attention", "no_gru", "local"])
def test_no_future_frame_leaks(variant):
    torch.manual_seed(74)
    m = Motor(torch.randn(9, 6, 24), variant, width=16).eval()
    x = torch.randn(2, 12, 54)
    p = torch.randint(len(ACTIONS), (2, 12))
    with torch.inference_mode():
        a, g = m(x, p)
        aa, gg = m(x[:, :6], p[:, :6])
    torch.testing.assert_close(a[:, :6], aa, atol=1.0e-5, rtol=1.0e-5)
    torch.testing.assert_close(g[:, :6], gg, atol=1.0e-5, rtol=1.0e-5)


def test_vocabulary_has_only_single_action_decoders():
    assert len(set(ACTIONS)) == len(ACTIONS)
    assert set(ACTIONS) == set(POINTERS) | set(WRITERS) | {
        "stop",
        "wait.850",
        "wait.1000",
        "key.Enter",
        "key.Escape",
        "key.Control+a",
        "key.Home",
        "key.ArrowDown",
    }


@pytest.mark.skipif(
    not (OUT / "joint.pt").is_file() or not (OUT / "dev.pt").is_file(),
    reason="requires trained checkpoints",
)
def test_held_out_sequence_uses_predicted_history():
    folder = OUT / "dev" / "recall-9057"
    if not (folder / "actions.json").is_file():
        pytest.skip("requires collected development screens")
    prev_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        model, reader = load("cpu")
        agent = Agent(None, model, reader, Grounder.load("cpu"))
        # Cached frozen image tokens only. Neither commands nor object labels enter the policy.
        pixels = next(
            row[1]
            for row in torch.load(OUT / "dev.pt", weights_only=True)
            if row[0] == folder.name
        )
        truth = json.loads((folder / "actions.json").read_text())
        for i, (op, value) in enumerate(truth):
            result = agent.act(read_frame(folder, i), shared=pixels[i : i + 1])
            assert agent.trace[-1]["op"] == op
            if op in WRITERS:
                assert result == ["type_text", value]
            if op in POINTERS:
                assert result[0] == "click" and len(result[1]) == 2
        assert result == ["stop"]
    finally:
        torch.set_num_threads(prev_threads)
