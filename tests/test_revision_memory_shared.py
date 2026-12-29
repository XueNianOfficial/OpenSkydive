"""Check only the mixed training schema and independent synthetic streams."""
from io import BytesIO

import numpy as np
import pytest
import torch

from openskydive.revision_memory.memory_episode import (
    LENGTH, make_episode, proxy_matrix, targets, _pixel_rollout,
)
from openskydive.revision_memory.memory_shared import (
    MIXED_FORMAT, MIXED_METHODS, SharedNet, SharedMemory, load_shared,
)
from openskydive.revision_memory.memory_fit_shared import objective


@pytest.fixture(scope="module")
def mixed():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(51)
        memory = SharedMemory(SharedNet(), "cpu", False)
    yield memory
    torch.set_num_threads(previous)


def test_mixed_schedule_and_no_obvious_fork_leaks():
    seen = set()
    contiguous = False
    for seed in range(28):
        batch = [make_episode(seed, h, "train") for h in range(4)]
        ref = batch[0]
        a, b = ref.evidence
        seen.update(map(len, (a, b)))
        contiguous |= a[-1]+1 == b[0]
        assert np.all(np.diff(ref.elapsed_ms) >= 12) and np.all(np.diff(ref.elapsed_ms) <= 120)
        for p in batch:
            assert p.prepared and p.evidence == ref.evidence
            assert np.array_equal(p.current, ref.current)
            assert np.array_equal(p.elapsed_ms, ref.elapsed_ms)
            assert (p.commands, p.layout) == (ref.commands, ref.layout)
            other = sorted(set(range(LENGTH)) - set(a) - set(b))
            assert np.array_equal(p.frames[other], ref.frames[other])
    assert seen == {1, 2, 3, 4} and contiguous


def test_unbalanced_duration_does_not_bias_max_potential(mixed):
    for seed in range(6):
        p = make_episode(seed, seed % 4, "train")
        a, b = p.evidence
        v = proxy_matrix(p)
        q, y = targets(v)
        assert np.array_equal(np.flatnonzero(q), [*a, *b])
        assert np.array_equal(v, v.T) and y.sum() == 2*len(a)*len(b)
        assert _pixel_rollout(p, a[-1], b[-1]) == 1.0 == v[a[-1], b[-1]]
        assert _pixel_rollout(p, 0, b[0]) == .5 == v[0, b[0]]
        for group in (a, b):
            if len(group) > 1:
                assert _pixel_rollout(p, group[0], group[-1]) == .5 == v[group[0], group[-1]]
        keep = mixed.select(p.frames, p.elapsed_ms, "pixel")
        assert keep[0] in a and keep[1] in b


@pytest.mark.parametrize("method", [m for m in MIXED_METHODS if m != "full"])
def test_one_frame_at_a_time_and_no_final_timestamp(mixed, method):
    p = make_episode(0, 1, "train")
    writer = mixed.new_writer(method)
    for t in range(11):
        writer.push(p.frames[t:t+1], p.elapsed_ms[t:t+1])
    cache, stamps, indices = writer.snapshot()
    assert writer.state_bytes() == 23088 and not hasattr(writer, "_now")
    assert np.array_equal(cache[0], p.frames[indices[0]])
    assert np.array_equal(stamps[0], p.elapsed_ms[indices[0]])
    assert np.array_equal(indices[0], mixed.select(p.frames[:11], p.elapsed_ms[:11]+5012, method))
    before = cache.copy()
    writer.push(p.frames[11:12], p.elapsed_ms[11:12])
    assert np.array_equal(before, cache)
    with pytest.raises(ValueError):
        writer.push(p.frames[11:12], p.elapsed_ms[11:12])
    assert not hasattr(writer, "_now")
    if method in ("learned", "time"):
        # A stream of arbitrary length need not stop at the training horizon.
        for t in range(12, 30):
            writer.push(p.frames[t%LENGTH:t%LENGTH+1], np.array([10000+100*t]))
        assert writer.step_count == 30 and writer.state_bytes() == 23088


def test_paired_model_gradient_and_loader(mixed):
    p = make_episode(6, 2, "train")
    q, y = targets(proxy_matrix(p))
    side = np.full(LENGTH, -1, np.int64)
    for group, label in zip(p.evidence, p.sides):
        side[list(group)] = label
    batch = tuple(torch.from_numpy(a[None]) for a in (p.frames, p.current, side, q, y))
    upper = torch.ones(LENGTH, LENGTH).triu(1)
    net = mixed.nets["direct"]
    for pair in (False, True):
        net.zero_grad(set_to_none=True)
        loss, parts = objective(net, pair, batch, upper)
        assert torch.isfinite(loss) and parts.shape == (3,)
        loss.backward()
        assert all((v.grad is not None) == pair for v in net.fingerprint.parameters())
        assert all(v.grad is not None for v in net.direction.parameters())
        assert all(v.grad is not None for v in net.single.parameters())
    embedding, local = net.describe(batch[0])
    assert torch.equal(net.encode(batch[0]), embedding)
    scores = net.complement(local)
    assert torch.allclose(scores, scores.transpose(1, 2))
    bundle = BytesIO()
    torch.save({"format": MIXED_FORMAT, "nets": {"joint": net.state_dict(),
                                                 "no_pair": net.state_dict()}}, bundle)
    for control in (False, True):
        bundle.seek(0)
        loaded = load_shared(bundle, ablation=control)
        if control:
            with pytest.raises(ValueError):
                loaded.new_writer()
        chosen = loaded.select(p.frames, p.elapsed_ms, "additive" if control else "learned")
        scores = loaded.read(p.frames[chosen], p.times_ms[chosen], p.current)
        assert scores.shape == (2, 2) and np.isfinite(scores).all()
