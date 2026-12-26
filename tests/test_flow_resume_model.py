"""Small CPU checks for explicit slow-state suspension and restoration."""

import numpy as np
import pytest
import torch

from openskydive.flow import multirate as mr
from openskydive.flow.resume_model import ResumePolicy, ResumeStream, fit


@pytest.fixture(autouse=True)
def cpu_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            yield
    finally:
        torch.set_num_threads(before)


def sequence(kinds):
    # Event IDs are 1=bind, 2=interrupt, 3=revise, 4=resume. Adjacent
    # events and changing nuisance focus are deliberate.
    x = np.zeros((len(kinds), 12), np.float32)
    for t, event in enumerate(kinds):
        x[t, :4] = [1, 0, t % 2, 1]
        x[t, 4 + (t % 4)] = 1
        if event:
            x[t, 7 + event] = 1
    return x


def packed(net, x):
    values, index = mr.schedule(x, "events")
    return net(torch.from_numpy(x[:, :, :4]), values, index)


@pytest.mark.parametrize("stack", [False, True])
def test_preserves_all_parameters_and_initial_values(stack):
    torch.manual_seed(714)
    base = mr.Policy()
    torch.manual_seed(714)
    candidate = ResumePolicy(stack)
    assert candidate.state_dict().keys() == base.state_dict().keys()
    for k, w in base.state_dict().items():
        assert torch.equal(w, candidate.state_dict()[k])


@pytest.mark.parametrize("stack", [False, True])
@torch.inference_mode()
def test_dense_nested_calls_and_multiple_revisions(stack):
    x = sequence([1, 2, 3, 3, 2, 3, 4, 4, 4, 0])
    net = ResumePolicy(stack)
    stream = ResumeStream(net)
    calls = []
    handle = net.slow.register_forward_hook(lambda mod, args, out: calls.append(out[0]))
    states = []
    try:
        for frame in torch.from_numpy(x):
            assert stream.step(frame).shape == (5,)
            states.append(stream.slow)
    finally:
        handle.remove()
    assert len(calls) == 6
    assert states[6] is (states[3] if stack else states[5])
    assert states[7] is (states[0] if stack else states[5])
    assert states[8] is states[9] is states[7]
    assert stream.parents == ([] if stack else None)
    # Every binding runs exactly once from zero, independently of history.
    for t in range(6):
        standalone, _ = net.slow(torch.from_numpy(x[t, 4:]).view(1, 1, 8))
        torch.testing.assert_close(standalone, states[t])


@pytest.mark.parametrize("stack", [False, True])
@torch.inference_mode()
def test_mixed_depth_padding_and_online_agree_without_future_information(stack):
    net = ResumePolicy(stack)
    x = np.stack(
        [
            sequence([1, 2, 3, 2, 4, 4, 2, 4, 0]),
            sequence([1, 0, 0, 2, 0, 0, 4, 0, 0]),
            sequence([0, 0, 0, 0, 0, 0, 0, 0, 0]),
            sequence([1, 2, 2, 1, 4, 0, 3, 0, 0]),
        ]
    )
    logits = packed(net, x)
    for row, expected in zip(x, logits, strict=True):
        stream = ResumeStream(net)
        online = torch.stack([stream.step(frame) for frame in torch.from_numpy(row)])
        torch.testing.assert_close(online, expected)
        assert not stream.parents
        assert torch.isfinite(online).all()
    for width in (1, 3, 5, 7):
        torch.testing.assert_close(packed(net, x[:, :width]), logits[:, :width])
    changed = x.copy()
    changed[:, 6:] = 0
    torch.testing.assert_close(packed(net, changed)[:, :6], logits[:, :6])


@pytest.mark.parametrize("stack", [False, True])
@torch.inference_mode()
def test_resume_never_reads_the_focus_even_if_the_packed_input_is_noisy(stack):
    net = ResumePolicy(stack)
    x = sequence([1, 2, 3, 4, 0])[None]
    values, index = mr.schedule(x, "events")
    values[0, -1, :4] = float("nan")
    expected = packed(net, x)
    torch.testing.assert_close(
        net(torch.from_numpy(x[:, :, :4]), values, index), expected
    )
    x[0, 3, 4:8] = float("nan")
    stream = ResumeStream(net)
    observed = torch.stack([stream.step(o) for o in torch.from_numpy(x[0])])
    torch.testing.assert_close(observed, expected[0])


@pytest.mark.parametrize("stack", [False, True])
def test_gradient_from_restored_slow_projection_reaches_the_correct_binding(stack):
    net = ResumePolicy(stack)
    x = sequence([1, 2, 3, 4])[None]
    values, index = mr.schedule(x, "events")
    values.requires_grad_(True)
    seen = []
    handle = net.fast.register_forward_pre_hook(lambda mod, args: seen.append(args[0]))
    try:
        net(torch.from_numpy(x[:, :, :4]), values, index)
    finally:
        handle.remove()
    # Inspect the slow projection before continuous fast recurrence.
    seen[0][0, -1, 4:].sum().backward()
    touched = values.grad[0].abs().sum(-1).nonzero().flatten().tolist()
    assert touched == ([0] if stack else [2])


def test_multibit_pulse_is_rejected_by_both_paths():
    net = ResumePolicy(True)
    x = sequence([1])[None]
    x[0, 0, 9] = 1
    with pytest.raises(ValueError, match="event"):
        packed(net, x)
    with pytest.raises(ValueError, match="event"):
        ResumeStream(net).step(torch.from_numpy(x[0, 0]))


def test_fit_smoke_is_seeded_and_returns_eval_mode(monkeypatch):
    monkeypatch.setattr(mr, "UPDATES", 2)
    monkeypatch.setattr(mr, "BATCH", 4)
    x, y = mr.episodes(np.random.default_rng(7), 4, 56)
    for stack in (False, True):
        net = fit(11, x, y, stack)
        other = fit(11, x, y, stack)
        assert not net.training and net.stack is stack
        for a, b in zip(net.parameters(), other.parameters(), strict=True):
            assert torch.equal(a, b) and torch.isfinite(a).all()
