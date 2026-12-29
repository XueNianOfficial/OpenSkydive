"""Isolated checks for a shared pixel-matching head. No test-world inputs."""

import numpy as np
import pytest
import torch

from openskydive.flow import retrieval_model as model


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def net():
    return model.fit(5191)


def glyphs(n):
    return np.random.default_rng(471101).integers(2, size=(n, 8, 8)).astype(np.float32)


def test_training_pairs_before_corruption(monkeypatch):
    monkeypatch.setattr(model, "_render", lambda rng, x: x.astype(np.float32))
    q, c, labels = model._batch(np.random.default_rng(1138))
    size = model.BATCH
    errors = (q != c[:, 0]).sum((-1, -2))
    assert (errors[: size // 2] == 0).all()
    assert (errors[size // 2 : 3 * size // 4] == 4).all()
    assert (errors[3 * size // 4 :] > 4).all()
    assert not c[-size // 16 :].any()
    assert labels[: size // 2].all() and not labels[size // 2 :].any()


def test_seed_isolation_and_repeatability(monkeypatch):
    monkeypatch.setattr(model, "STEPS", 3)
    torch_state = torch.random.get_rng_state()
    numpy_state = np.random.get_state()
    first = model.fit(27)
    second = model.fit(94)
    repeat = model.fit(27)
    assert torch.equal(torch_state, torch.random.get_rng_state())
    now = np.random.get_state()
    assert numpy_state[0] == now[0] and numpy_state[2:] == now[2:]
    np.testing.assert_array_equal(numpy_state[1], now[1])
    assert not first.training and all(
        p.device.type == "cpu" for p in first.parameters()
    )
    assert not torch.equal(next(first.parameters()), next(second.parameters()))
    for a, b in zip(first.parameters(), repeat.parameters(), strict=True):
        assert torch.equal(a, b)


def test_rejects_missing_instead_of_normalizing_candidates(net):
    q = glyphs(4)
    c = np.stack((1 - q, q * 0.62 + 0.1, q, np.zeros_like(q)), axis=1)
    out = model.scores(net, q, c)
    assert out.shape == (4, 4) and out.dtype == np.float32
    assert (out[:, 1:3] >= 0.5).all() and (out[:, [0, 3]] < 0.5).all()
    assert (model.scores(net, q, c[:, [0, 3]]) < 0.5).all()
    assert not model.scores(net, np.zeros_like(q), c).any()
    assert not model.scores(net, q, np.zeros_like(c)).any()
    assert model.scores(net, q, c[:, :0]).shape == (4, 0)
    assert model.scores(net, q[:0], c[:0]).shape == (0, 4)


def test_permutation_invariance_symmetry_and_chunk_boundaries(net):
    q = glyphs(3)
    base = np.broadcast_to(q, (4097, *q.shape)).transpose(1, 0, 2, 3).copy()
    base[:, ::3, :, 0] = 1 - base[:, ::3, :, 0]
    values = model.scores(net, q, base)
    assert np.isfinite(values).all() and 0 <= values.min() <= values.max() <= 1
    np.testing.assert_allclose(
        values[:, ::-1], model.scores(net, q, base[:, ::-1]), atol=1e-6
    )
    small = base[:, :2]
    np.testing.assert_allclose(values[:, :2], model.scores(net, q, small), atol=1e-6)
    other = model.scores(net, small[:, 0], q[:, None])
    np.testing.assert_allclose(values[:, 0], other[:, 0], atol=1e-6)


def test_bad_shape_dtype_nonfinite(net):
    q = glyphs(3)
    c = q[:, None]
    invalid = q.copy()
    invalid[0, 0, 0] = np.nan
    for left, right in (
        (q, c[1:]),
        (q[:, 1:], c),
        (q, c[:, :, 1:]),
        (q, q),
        (q.astype(float), c),
        (invalid, c),
        (q, invalid[:, None]),
    ):
        with pytest.raises(ValueError):
            model.scores(net, left, right)
