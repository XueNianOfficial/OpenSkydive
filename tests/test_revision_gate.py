"""Synthetic CPU checks. No evaluation clocks, images or predictions are used."""

import numpy as np
import pytest
import torch

from openskydive.flow import revision_gate as gate


def stream():
    x = np.zeros((2, 5, 12), dtype=np.float32)
    x[:, :, :4] = [
        [1, 1, 1, 1],
        [0, 1, 1, 0],
        [0, 0, 0, 0],
        [1, 0, 1, 1],
        [0, 0, 1, 0],
    ]
    x[:, 0, :4] = 0
    x[:, 0, 8] = x[:, 2, 11] = 1
    x[1, -1] = 0
    times = np.array([[0, 20000, 32000, 49000, 65000], [0, 21000, 32000, 49000, -1]])
    sources = np.array([[-1, 16000, -1, 35000, 54000], [-1, 9000, -1, 40000, -1]])
    return x, times, sources


def test_queries_do_not_update_history_and_future_frames_cannot_change_a_prefix():
    model = gate.RevisionGate().eval()
    x, t, s = stream()
    direct = gate.probabilities(model, x, t, s, t)
    assert direct.shape == (2, 5, 4)
    assert direct.dtype == np.float32 and not direct[1, -1].any()
    assert np.all((direct[t >= 0] > 0) & (direct[t >= 0] < 1))

    later = t.copy()
    later[:, 1] += 48000
    delayed = gate.probabilities(model, x, t, s, later)
    np.testing.assert_array_equal(direct[:, 2:], delayed[:, 2:])
    np.testing.assert_array_equal(direct[:, :1], delayed[:, :1])
    assert np.any(direct[:, 1] != delayed[:, 1])

    changed = x.copy()
    changed[:, 3:, :4] = 1 - changed[:, 3:, :4]
    changed[:, 3:, 11] = 1
    prefix = gate.probabilities(model, changed, t, s, later)
    np.testing.assert_array_equal(prefix[:, :3], delayed[:, :3])
    short = gate.probabilities(model, x[:, :3], t[:, :3], s[:, :3], later[:, :3])
    np.testing.assert_allclose(short, delayed[:, :3], atol=1e-6)


def test_object_permutation_and_unrelated_focus_are_ignored():
    model = gate.RevisionGate().eval()
    data, times, sources = stream()
    base = gate.probabilities(model, data, times, sources, times + 8000)
    permutation = [2, 0, 3, 1]
    data[:, :, :4] = data[:, :, permutation]
    data[:, :, 4:11] = 1 - data[:, :, 4:11]
    actual = gate.probabilities(model, data, times, sources, times + 8000)
    np.testing.assert_allclose(actual, base[:, :, permutation], atol=1e-6)


def test_training_labels_use_query_slot_and_exclude_past_end_or_padding():
    truth = np.zeros((1, 3, 12), np.float32)
    truth[0, :, :4] = np.eye(4)[:3]
    times = np.array([[0, 1, 2, 3, -1]])
    until = np.array([[15999, 16000, 47999, 48000, 5]])
    y, mask = gate._targets(truth, times, until)
    np.testing.assert_array_equal(mask.numpy(), [[1, 1, 1, 0, 0]] * 4)
    np.testing.assert_array_equal(y[:, :3].numpy(), np.eye(4)[:3].T)
    assert not y[:, 3:].any()


def test_invalid_clocks_and_non_integer_deadlines_are_rejected():
    model = gate.RevisionGate().eval()
    x, times, sources = stream()
    for until in [times - 1, times.astype(float), times[:, :-1]]:
        with pytest.raises(ValueError):
            gate.probabilities(model, x, times, sources, until)
    sources[0, 1] = 21000
    with pytest.raises(ValueError):
        gate.probabilities(model, x, times, sources, times)
    times[0, 1] = -1
    sources[0, 1] = -1
    with pytest.raises(ValueError):
        gate.probabilities(model, x, times, sources, times)


def test_small_refit_is_deterministic_and_lags_vary_per_arrival(monkeypatch):
    monkeypatch.setattr(gate, "PAIRS", 12)
    monkeypatch.setattr(gate, "UPDATES", 8)
    features, lag, y, mask = gate.training(105)
    assert features.shape[:2] == y.shape == mask.shape == lag.shape
    assert features.shape[-1] == 6
    assert torch.unique(lag[mask]).numel() > 32
    assert lag.min() >= 0 and lag.max() <= 1
    assert torch.all(lag[0::4] == lag[3::4])
    assert ((features[:, :, 0] == 0) & mask & (y == 1)).any()
    assert ((features[:, :, 0] == 1) & mask & (y == 0)).any()
    first, second = gate.fit(105), gate.fit(105)
    assert not first.training and not second.training
    for a, b in zip(first.parameters(), second.parameters(), strict=True):
        assert torch.equal(a, b) and torch.isfinite(a).all()


def test_matched_ablations_remove_only_the_chosen_signals():
    x, t, s = stream()
    reset = gate.RevisionGate("reset")
    untimed = gate.RevisionGate("untimed")
    assert (
        sum(p.numel() for p in reset.parameters())
        == sum(p.numel() for p in untimed.parameters())
        == 1457
    )
    before = gate.probabilities(reset, x, t, s, t)
    changed = x.copy()
    changed[:, 1, :4] = 1 - changed[:, 1, :4]
    np.testing.assert_array_equal(
        before[:, 2:], gate.probabilities(reset, changed, t, s, t)[:, 2:]
    )
    blind = gate.probabilities(untimed, x, t, s, t)
    later = np.where(t >= 0, t * 2, -1)
    np.testing.assert_array_equal(
        blind, gate.probabilities(untimed, x, later, s, later + 31000)
    )
