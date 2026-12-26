"""Verify paired visibility augmentation without using held-out scores."""

import numpy as np
import pytest
import torch

from openskydive.flow import evidence_policy as policy
from openskydive.flow import resume_cases as cases

mr = policy.mr


@pytest.mark.parametrize("seed", mr.TRAIN_SEEDS)
def test_original_data_and_paired_visibility_invariants(seed):
    base, original = mr.episodes(np.random.default_rng(seed), mr.TRAIN_PAIRS, 56)
    clean, clean_labels = policy.training(seed, False)
    assert clean.tobytes() == base.tobytes()
    assert clean_labels.tobytes() == original.tobytes()
    x, y = policy.training(seed, True)
    assert x.shape == base.shape == (1536, 56, 12)
    assert x.dtype == base.dtype and y.dtype == original.dtype
    np.testing.assert_array_equal(x[:, :, 4:], base[:, :, 4:])
    np.testing.assert_array_equal(x[::2, :, :4], x[1::2, :, :4])
    np.testing.assert_array_equal(x[::2, 1:], x[1::2, 1:])
    assert np.all(x[:, :, :4] <= base[:, :, :4])
    assert np.all((y == original) | (y == 0))
    # Independent stack-based oracle recomputes correct targets from scratch.
    np.testing.assert_array_equal(y, np.stack([cases._targets(row) for row in x]))
    for pulse in range(8, 12):
        selected = x[:, :, pulse].astype(bool)
        available = x[:, :, :4][selected].sum(axis=1)
        assert (available == 0).any() and (available == 4).any()
        assert ((available > 0) & (available < 4)).any()
        assert (y[selected] == 0).any() and (y[selected] != 0).any()
    # Only the fast visual input and action supervision may differ.
    for before, after in zip(
        mr.schedule(clean, "events"), mr.schedule(x, "events"), strict=True
    ):
        assert torch.equal(before, after)


def test_masks_do_not_depend_on_target_labels_focus_or_event_kind(monkeypatch):
    base, labels = mr.episodes(np.random.default_rng(911), 40, 56)
    base[:, :, :4] = 1
    changed = base.copy()
    changed[:, :, 4:8] = np.roll(changed[:, :, 4:8], 1, axis=-1)
    changed[:, :, 8:] = np.roll(changed[:, :, 8:], 2, axis=-1)

    def source(x, y):
        monkeypatch.setattr(mr, "episodes", lambda *a: (x.copy(), y.copy()))
        return policy.training(800, True)

    left, _ = source(base, labels)
    right, y = source(changed, np.zeros_like(labels))
    np.testing.assert_array_equal(left[:, :, :4], right[:, :, :4])
    assert np.any(left[:, :, :4] == 0) and not np.any(y)


def test_mask_lengths_and_subsets_follow_the_declared_support():
    pulses = np.zeros((2000, 10), dtype=bool)
    pulses[:, 2] = True
    hidden = policy._occlusions(741, pulses)
    np.testing.assert_array_equal(hidden, policy._occlusions(741, pulses))
    assert not np.array_equal(hidden, policy._occlusions(742, pulses))
    assert not hidden[:, :2].any() and not hidden[:, 8:].any()
    duration = hidden.any(-1).sum(-1)
    assert set(duration) == set(range(7))
    subsets = hidden[:, 2] @ np.array([1, 2, 4, 8])
    assert set(subsets) == set(range(16))
    for t in range(2, 8):
        np.testing.assert_array_equal(
            hidden[:, t], hidden[:, 2] & (duration[:, None] > t - 2)
        )


def test_unaligned_pairs_are_rejected(monkeypatch):
    x, y = mr.episodes(np.random.default_rng(2), 1, 56)
    x[1, 0, 8] = 0
    monkeypatch.setattr(mr, "episodes", lambda *a: (x, y))
    with pytest.raises(ValueError, match="unaligned"):
        policy.training(9, True)


@pytest.mark.parametrize("augmented", [False, True])
def test_fit_delegates_unchanged_seed_stack_and_training_examples(
    monkeypatch, augmented
):
    monkeypatch.setattr(mr, "TRAIN_PAIRS", 8)
    expected = policy.training(99, augmented)
    sentinel = object()

    def intercept(seed, x, y, stack):
        assert seed == 99 and stack is True
        np.testing.assert_array_equal(x, expected[0])
        np.testing.assert_array_equal(y, expected[1])
        return sentinel

    monkeypatch.setattr(policy.rm, "fit", intercept)
    assert policy.fit(99, augmented) is sentinel
