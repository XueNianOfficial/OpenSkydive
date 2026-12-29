"""M4 synthetic invariants. No GPU, labels from a held-out domain or stored weights."""
from io import BytesIO

import numpy as np
import pytest
import torch

from openskydive.revision_memory.memory_action import (
    ACTION_ARMS, ACTION_FORMAT, CONTEXTS, ActionBundle, ActionNet, load_action_writer, make_action_episode,
)
from openskydive.revision_memory.memory_action_pilot import (
    CONDITIONS, PAIR, coverage, interaction, additive_residual, values,
)
from openskydive.revision_memory.memory_action_teacher import (
    evaluate_selected, gather_samples, normalize, offline_choices,
)
from openskydive.revision_memory.memory_dev_action import outcomes, summarize, compare
from openskydive.revision_memory.memory_fit_action import objective, schedule


@pytest.fixture(scope="module")
def actions():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(519)
        yield ActionBundle({m: ActionNet() for m in ACTION_ARMS})
    torch.set_num_threads(old)


def test_overlay_and_fade_never_change_fork_or_request_provenance():
    for seed in range(81000, 81004):
        reference = gather_samples(seed, "train", "clear")
        for name in ("overlay", "faded"):
            variants = gather_samples(seed, "train", name)
            for p, anchor in zip(variants, reference):
                assert p.evidence == anchor.evidence and p.sides == anchor.sides
                assert p.commands == anchor.commands and p.layout == anchor.layout
                assert np.array_equal(p.times_ms, anchor.times_ms)
                assert np.array_equal(p.current, anchor.current)
                assert not np.array_equal(p.frames, anchor.frames)
                if name == "overlay":
                    mask = np.any(p.frames != anchor.frames, axis=1)
                    assert 6 <= mask.any(axis=(1, 2)).sum() <= 16
                    assert 14*8 <= mask.sum(axis=(1, 2)).max() <= 28*18
            # No image outside the two flash groups can depend on history.
            old = set(sum(reference[0].evidence, ()))
            indices = sorted(set(range(24))-old)
            assert all(np.array_equal(p.frames[indices], variants[0].frames[indices]) for p in variants)


def test_constant_matrix_and_max_potential():
    raw = np.zeros((2, 3, len(PAIR)), np.float32)
    raw[0] = .75
    raw[1, :, 7] = .05
    labels, potential = normalize(raw)
    assert np.all(labels[0] == 0) and np.all(potential[0] == 0)
    assert labels[1].sum() == 3 and potential[1].sum() == 6
    assert np.array_equal(np.flatnonzero(potential[1, 0]), PAIR[7])
    assert (normalize(2*raw+.25)[0] == labels).all()
    with pytest.raises(ValueError):
        normalize(np.full(len(PAIR), np.nan))


def test_separate_role_identity_and_interaction_check():
    x = np.linspace(-.1, 1., 24)
    y = np.linspace(.2, .5, 24)
    additive = x[PAIR[:, 0]]+y[PAIR[:, 1]]
    assert additive_residual(additive)["max_abs"] < 1e-10
    changed = additive.copy()
    changed[24] += .8
    assert additive_residual(changed)["max_abs"] > .01
    assert np.array_equal(interaction(np.array([[1, 1, 0, 0], [1, 0, 0, 1]])), [0, 2])


def test_lookup_and_one_pair_per_history():
    answers = np.random.default_rng(95).integers(0, 2, size=(4, 24))
    success = np.random.default_rng(96).integers(0, 2, size=(4, len(CONDITIONS), 4))
    raw, mean = values(answers, success)
    assert np.array_equal(raw.mean(axis=(0, 1)), mean)
    for h in range(4):
        for k, (i, j) in enumerate(PAIR):
            assert np.array_equal(raw[h, :, k], success[h, :, 2*answers[h, i]+answers[h, j]])
    test = np.zeros_like(raw)
    for h in range(4):
        test[h, :11, h] = 1
        test[h, 11:, h+8] = 1
    shared, each = offline_choices(test)
    assert np.array_equal(each, np.arange(4))
    assert evaluate_selected(test, shared).sum() == 11
    assert evaluate_selected(test, each).sum() == 44
    assert test.max(axis=2).sum() == 80  # Impossible policy that reselects after the question.


def test_counts_include_failures_and_group_by_swap():
    table = np.zeros((2, 4, len(CONDITIONS), 4), np.int16)
    table[..., 1] = 1
    direction = np.ones((2, 4), np.int64)
    direction[0, 0] = 3
    chosen = outcomes(table, direction)
    assert chosen.sum() == 140
    blank = np.zeros_like(chosen)
    metrics = summarize(chosen, blank, blank, blank, blank, direction == 1, direction+1)
    assert metrics["total"] == 160 and metrics["static_total"] == 64
    assert metrics["all16"] == 2 and metrics["all16_total"] == 4 and metrics["all32"] == 1
    assert compare(chosen, blank)["gained"] == 140 and compare(blank, chosen)["lost"] == 140


@pytest.mark.parametrize("method", ACTION_ARMS)
def test_streaming_selected_frame_and_gradient_contract(actions, method):
    p = make_action_episode(81000, 1, condition="faded")
    writer = actions.new_writer(method)
    for x, t in zip(p.frames[:8], p.elapsed_ms[:8]):
        frame = x[None].copy()
        writer.push(frame, np.array([t]))
        frame.fill(0)
    cache, stamp, index = writer.snapshot()
    assert writer.state_bytes() == 23088
    assert np.array_equal(index[0], actions.select(p.frames[:8], p.elapsed_ms[:8]+90, method))
    assert np.array_equal(cache[0], p.frames[index[0]])
    assert np.array_equal(stamp[0], p.elapsed_ms[index[0]])
    net = actions.nets[method]
    images = torch.from_numpy(np.stack([q.frames for q in gather_samples(81000, "train", "faded")])[None])
    raw = np.stack([np.zeros(len(PAIR)), coverage(p)/2])[None]
    y, q = normalize(raw)
    batch = images, torch.from_numpy(y), torch.from_numpy(q)
    net.zero_grad(set_to_none=True)
    loss, terms = objective(net, method, batch, tuple(torch.tensor(x) for x in PAIR.T))
    assert terms.shape == (2,) and torch.isfinite(loss)
    loss.backward()
    assert all((v.grad is not None) == method.endswith("_pair") for v in net.residual.parameters())
    assert all(v.grad is not None for v in net.potential.parameters())
    assert all(v.grad is not None for v in net.role.parameters())


def test_action_bundle_loader_and_balanced_batch(actions):
    rows, checksum = schedule(69401)
    assert (rows % 3 == torch.tensor([0, 0, 1, 1, 2, 2])).all()
    assert checksum == schedule(69401)[1] and checksum != schedule(69402)[1]
    buf = BytesIO()
    torch.save(dict(format=ACTION_FORMAT, nets={k: v.state_dict() for k, v in actions.nets.items()}), buf)
    buf.seek(0)
    loaded = load_action_writer(buf)
    p = make_action_episode(82000, 1, "dev", CONTEXTS[2])
    assert np.array_equal(actions.select(p.frames, p.elapsed_ms), loaded.select(p.frames, p.elapsed_ms))
