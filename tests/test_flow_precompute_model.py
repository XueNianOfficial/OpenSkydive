"""CPU-only checks on command memory and prospective action lookup."""

import numpy as np
import pytest
import torch

from openskydive.flow import resume_model as rm
from openskydive.flow.precompute_model import tables


@pytest.fixture
def net():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        return rm.ResumePolicy(True).eval()


def sequence():
    # Each binding focuses on a different button. Include an unmatched
    # resume, a revision, two nested interrupts, and a bind clearing a stack.
    x = np.zeros((1, 13, 12), dtype=np.float32)
    for t, event, button in (
        (0, rm.RESUME, 0),
        (1, rm.BIND, 0),
        (2, rm.INTERRUPT, 1),
        (3, rm.REVISE, 2),
        (4, rm.INTERRUPT, 3),
        (6, rm.RESUME, 1),
        (7, rm.RESUME, 3),
        (8, rm.INTERRUPT, 1),
        (9, rm.BIND, 2),
        (10, rm.RESUME, 0),
    ):
        x[0, t, 4 + button] = 1
        x[0, t, 7 + event] = 1
    return x


@torch.no_grad()
def focus_policy(net):
    # Set the candidate channels to propagate focus through the slow GRU,
    # then require both focus and visibility in the fast GRU. The fixture
    # makes stack errors observable even with an otherwise untrained net.
    for p in net.parameters():
        p.zero_()
    for i in range(4):
        net.slow.weight_ih_l0[2 * net.slow.hidden_size + i, i] = 3
        net.project.weight[i, i] = 2
        channel = 2 * net.fast.hidden_size + i
        net.fast.weight_ih_l0[channel, i] = 3
        net.fast.weight_ih_l0[channel, 4 + i] = 3
        net.fast.bias_ih_l0[channel] = -4.5
        net.head.weight[i + 1, i] = 1
    return net


@pytest.mark.parametrize("mode,targets", [("stack", (3, 1, 3)), ("flat", (4, 4, 3))])
def test_nested_suspension_revision_and_stack_reset(net, mode, targets):
    x = sequence()
    actual = tables(focus_policy(net), x, mode)
    assert net.stack and not net.training and actual.dtype == np.uint8
    expected = np.zeros((1, 13, 16), dtype=np.uint8)
    for t, button in zip((6, 7, 10), targets, strict=True):
        expected[0, t, np.arange(16) & (1 << (button - 1)) != 0] = button
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("mode", ["stack", "flat"])
@torch.inference_mode()
def test_matches_online_reference_with_independent_single_step_branches(net, mode):
    net.stack = mode == "stack"
    x = sequence()
    out = tables(net, x, mode)
    stream = rm.ResumeStream(net)
    for t, frame in enumerate(torch.from_numpy(x[0])):
        stream.step(frame)
        if frame[11]:
            for mask in range(16):
                visible = torch.tensor([(mask >> i) & 1 for i in range(4)])
                stream.fast = None
                action = stream.step(torch.cat((visible, torch.zeros(8)))).argmax()
                assert out[0, t, mask] == int(action)


@pytest.mark.parametrize("mode", ["stack", "flat"])
def test_never_consumes_picture_idle_focus_or_resume_focus(net, mode):
    x = sequence()
    focus_policy(net)
    expected = tables(net, x, mode)
    x[:, :, :4] = np.nan
    x[:, :, 4:8][~x[:, :, 8:11].any(-1)] = np.nan
    np.testing.assert_array_equal(tables(net, x, mode), expected)


def test_counterfactual_suffix_and_cross_episode_isolation(net):
    x = sequence()
    focus_policy(net)
    expected = tables(net, x, "stack")
    alt = x.copy()
    alt[0, 7:] = 0
    alt[0, 7, [5, 8]] = 1
    alt[0, 8, 11] = 1
    out = tables(net, np.concatenate((alt, x)), "stack")
    np.testing.assert_array_equal(out[0, :7], expected[0, :7])
    np.testing.assert_array_equal(out[1], expected[0])
    assert out[0, 8, 15] == 2 and not out[0, 7].any()
    np.testing.assert_array_equal(tables(net, x[:, :7], "stack"), expected[:, :7])


def test_initial_cue_changes_only_restored_parent(net):
    x = sequence()
    focus_policy(net)
    pair = np.repeat(x, 2, axis=0)
    pair[1, 1, 4:6] = (0, 1)
    a, b = tables(net, pair, "stack")
    assert np.flatnonzero((a != b).any(-1)).tolist() == [7]
    assert (a[7, 15], b[7, 15]) == (1, 2)
    a, b = tables(net, pair, "flat")
    np.testing.assert_array_equal(a, b)


def test_invalid_memory_event_and_shape(net):
    x = sequence()
    with pytest.raises(ValueError, match="memory"):
        tables(net, x, "oracle")
    with pytest.raises(ValueError, match="arrivals"):
        tables(net, x[:, :, :11], "stack")
    x[0, 1, 11] = 1
    with pytest.raises(ValueError, match="event"):
        tables(net, x, "flat")
