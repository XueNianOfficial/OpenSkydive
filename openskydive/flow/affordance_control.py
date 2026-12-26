"""Frozen first-frame RGB references for a non-neural availability control."""

import numpy as np

from .evidence import threshold


def distances(reference, current):
    """Compare aligned detections. The caller retains the first frame unchanged."""
    if reference.shape != current.shape or reference.shape[1:] != (3, 24, 24):
        raise ValueError("expected aligned RGB patches of shape (N, 3, 24, 24)")
    for x in (reference, current):
        if x.dtype != np.float32 or not np.all((0 <= x) & (x <= 1)):
            raise ValueError("expected float32 RGB in [0, 1]")
    return np.abs(current - reference).mean(axis=(1, 2, 3))


def fit_threshold(distance, y):
    """Fit on training layouts only. Enable if distance <= cutoff, including ties."""
    d = np.asarray(distance, dtype=float)
    labels = np.asarray(y)
    if d.shape != labels.shape or not np.all((0 <= d) & (d <= 1)):
        raise ValueError("expected aligned distances in [0, 1]")
    # Negating distances lets the shared stump prefer fewer false enables
    # on equal accuracy. Its reject-all sentinel becomes a negative cutoff.
    return -threshold(-d, labels)
