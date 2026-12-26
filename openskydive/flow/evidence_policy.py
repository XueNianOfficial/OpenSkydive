"""Training-only visibility ablation for the event-driven resume policy."""

import numpy as np

from . import multirate as mr
from . import resume_model as rm


def _occlusions(seed, pulses):
    """Sample one mask per pair from event arrivals alone, before using labels.

    Each event independently stays unchanged with probability 2/5, hides a
    uniformly chosen nonempty proper subset with probability 2/5, or hides
    all four objects with probability 1/5. Durations are uniform over 1..6.
    """
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    hidden = np.zeros((*pulses.shape, 4), dtype=bool)
    for i, t in zip(*np.nonzero(pulses), strict=True):
        draw = rng.integers(5)
        if draw < 2:
            continue
        bits = 15 if draw == 4 else rng.integers(1, 15)
        span = rng.integers(1, 7)
        hidden[i, t : t + span] |= (bits & np.array([1, 2, 4, 8])) != 0
    return hidden


def training(seed, augmented: bool):
    """Return the original paired histories or the same histories under masking."""
    x, y = mr.episodes(np.random.default_rng(seed), mr.TRAIN_PAIRS, 56)
    if not augmented:
        return x, y
    pulses = x[:, :, 8:].any(-1)
    if not np.array_equal(pulses[::2], pulses[1::2]):
        raise ValueError("unaligned paired events")
    hidden = _occlusions(seed, pulses[::2]).repeat(2, axis=0)
    # Preserve instruction and focus channels, including the cause of a
    # later resume. Hiding never reveals an object that was already absent.
    x[:, :, :4][hidden] = 0
    # Relabel only an actual action whose requested object was just hidden.
    i, t = np.nonzero(y)
    masked = hidden[i, t, y[i, t] - 1]
    y[i[masked], t[masked]] = 0
    return x, y


def fit(seed, augmented: bool) -> rm.ResumePolicy:
    """Use the same model initialization, optimizer, budget and batch order."""
    x, y = training(seed, augmented)
    return rm.fit(seed, x, y, stack=True)
