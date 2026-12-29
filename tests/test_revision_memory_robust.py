"""M5 isolation and deployment checks on tiny generated inputs only."""
from io import BytesIO

import numpy as np
import pytest
import torch

from openskydive.revision_memory.memory import SHAPE
from openskydive.revision_memory.memory_fit_reader import augment, schedule
from openskydive.revision_memory.memory_fit_robust import augmented, loss
from openskydive.revision_memory.memory_reader import READER_FORMAT, READER_SEEDS, FlatReader
from openskydive.revision_memory.memory_robust import (
    ROBUST_ARMS, ROBUST_FORMAT, ROBUST_SEEDS, load_robust,
)
from openskydive.revision_memory.memory_shared import SharedNet


def checkpoint(seed, fmt, nets):
    handle = BytesIO()
    torch.save(dict(format=fmt, seed=seed, steps=0, nets=nets), handle)
    handle.seek(0)
    return handle


def fixtures(k=0):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(730)
        state, flat = SharedNet().state_dict(), FlatReader().state_dict()
    return (checkpoint(ROBUST_SEEDS[0], ROBUST_FORMAT, {name: state for name in ROBUST_ARMS}),
            checkpoint(READER_SEEDS[k], READER_FORMAT, {"flat_aug": flat}))


def inputs():
    rng = torch.Generator().manual_seed(402)
    x = torch.randint(0, 256, (4, 5, *SHAPE), dtype=torch.uint8, generator=rng)
    y = x[0, 4][None].repeat(4, 1, 1, 1)
    sides = torch.tensor([[i//2, i//2, i%2, -1, -1] for i in range(4)])
    valid = (sides >= 0).float()
    target = torch.zeros(4, 5, 5)
    target[:, :2, 2] = 1
    target[:, 2, :2] = 1
    return x, y, sides, valid, target


def test_family_uses_one_transform_including_fork_and_unchanged_targets():
    batch = inputs()
    moves = torch.tensor([[1, -1]])
    gain = torch.tensor([[1.01, .99, 1.]])
    bias = torch.tensor([[3., 2., -2.]])
    pixels = torch.cat((batch[0], batch[1][:, None]), 1)
    old = pixels.clone()
    out = augmented(batch, moves, gain, bias)
    assert torch.equal(torch.cat((out[0], out[1][:, None]), 1), augment(old, moves, gain, bias))
    assert torch.equal(out[1], out[1][0][None].expand_as(out[1]))
    assert torch.equal(out[0][0, 4], out[1][3])
    assert not torch.equal(out[1], batch[1])
    assert all(x is y for x, y in zip(batch[2:], out[2:]))
    assert torch.equal(pixels, old)


def test_schedule_has_complete_counterfactual_groups():
    (rows, move, gain, bias), hashes = schedule(ROBUST_SEEDS[0], steps=9)
    rows = rows.view(9, 6, 4)
    assert (rows[:, :, :1] % 4 == 0).all()
    assert torch.equal(rows-rows[:, :, :1], torch.arange(4).expand_as(rows))
    assert abs(move).max() <= 2 and gain.min() >= .94 and gain.max() <= 1.06
    assert abs(bias).max() <= 5 and hashes == schedule(ROBUST_SEEDS[0], steps=9)[1]


@pytest.mark.parametrize("arm", ROBUST_ARMS)
def test_direction_gradient_is_only_removed_for_writer_arm(arm):
    data = inputs()
    net = SharedNet()
    loss_value, terms = loss(net, arm, data, torch.ones(5, 5).triu(1))
    loss_value.backward()
    assert torch.allclose(loss_value, terms.sum())
    assert (terms[1:] > 0).all()
    assert sum(p.numel() for p in net.parameters()) == 59613
    assert all((p.grad is None) == (arm == "writer_aug") for p in net.direction.parameters())
    assert all(p.grad is not None for p in net.fingerprint.parameters())
    if arm == "writer_aug":
        x, y, target, valid, pairs = data
        altered = (x, 255-y, -target, valid, pairs)
        check, _ = loss(net, arm, altered, torch.ones(5, 5).triu(1))
        assert torch.equal(check, loss_value)


def test_missing_or_wrongly_paired_reader_is_rejected():
    path, reader = fixtures(1)
    with pytest.raises(ValueError, match="without direction"):
        load_robust(path, "writer_aug")
    with pytest.raises(ValueError, match="Pair M3"):
        load_robust(path, "clean", fixed_reader=reader)


def test_reader_swap_does_not_affect_online_cache():
    path, reader = fixtures()
    natural = load_robust(path, "full_aug")
    path.seek(0)
    swapped = load_robust(path, "full_aug", fixed_reader=reader)
    x, fork = [a.numpy() for a in inputs()[:2]]
    ms = np.asarray([0, 33, 66, 105, 135], dtype=np.int32)
    time = np.tile(ms, (len(x), 1))
    a = natural.batch_select(x, time)
    b = swapped.batch_select(x, time)
    assert np.array_equal(a, b)
    writer = swapped.new_writer(batch=len(x))
    for t in range(len(ms)):
        writer.push(x[:, t], time[:, t])
        if t == 2:
            snapshot = writer.snapshot()
    assert writer.state_bytes() == 23088*len(x)
    assert np.array_equal(snapshot[2], natural.batch_select(x[:, :3], time[:, :3]))
    cache, stamps, selected = writer.snapshot()
    assert np.array_equal(selected, b)
    assert np.array_equal(cache, x[np.arange(len(x))[:, None], b])
    out = swapped.batch_read(cache, stamps, fork)
    assert np.array_equal(out, swapped.fixed_reader.batch_read(cache, stamps, fork))
    assert np.allclose(out[0], swapped.read(cache[0], stamps[0], fork[0]), atol=1e-5)
    assert out.shape == (len(x), 2, 2)
