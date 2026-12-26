"""Controlled video gaps. Focus and task events continue while pixels are absent."""

import numpy as np


def lost(x):
    """Drop each resume frame and its next three frames, clipping at the end."""
    resume = x[:, :, 11].astype(bool)
    missing = resume.copy()
    for delay in range(1, 4):
        missing[:, delay:] |= resume[:, :-delay]
    return missing


def _check(obs, missing):
    if (
        obs.ndim != 3
        or obs.shape[2] != 12
        or obs.shape[:2] != missing.shape
        or missing.dtype != bool
    ):
        raise ValueError("expected aligned observations and boolean missing frames")


def observe(obs, missing, rule):
    """Apply a causal visual control without changing event or focus channels."""
    _check(obs, missing)
    out = obs.copy()
    vision = out[:, :, :4]
    if rule == "wait":
        vision[missing] = 0
    elif rule == "hold":
        last = np.zeros((len(obs), 4), dtype=obs.dtype)
        for t in range(obs.shape[1]):
            last = np.where(missing[:, t, None], last, vision[:, t])
            vision[:, t] = last
    elif rule == "confirm":
        # Each object needs one pair of consecutive positives per recovery.
        # Later negatives remain visible as negatives without revoking that pair.
        confirmed = np.ones((len(obs), 4), dtype=bool)
        previous = np.zeros_like(confirmed)
        for t in range(obs.shape[1]):
            valid = ~missing[:, t, None]
            positive = valid & (vision[:, t] != 0)
            confirmed = (confirmed & valid) | (previous & positive)
            vision[:, t] = confirmed & positive
            previous = positive
    else:
        raise ValueError("unknown video gap rule")
    return out


def score(x, y, actions, missing):
    """Require wait throughout each gap. Count recovery only before the next event."""
    _check(x, missing)
    if y.shape != missing.shape or actions.shape != y.shape:
        raise ValueError("unaligned labels or actions")
    acting = actions != 0
    available = ~missing & (y != 0)
    correct = actions == np.where(missing, 0, y)
    events = x[:, :, 8:].any(-1)
    first = np.zeros_like(missing)
    for i, start in zip(*np.nonzero(x[:, :, 11]), strict=True):
        for t in range(start, y.shape[1]):
            if t > start and events[i, t]:
                break
            if available[i, t]:
                first[i, t] = True
                break
    return {
        "missing_frames": int(missing.sum()),
        "missing_false_actions": int((missing & acting).sum()),
        "observable_false_actions": int((~missing & (y == 0) & acting).sum()),
        "observable_missed_actions": int((available & ~acting).sum()),
        "observable_wrong_target": int((available & acting & ~correct).sum()),
        "first_observable_correct": int((first & correct).sum()),
        "first_observable_total": int(first.sum()),
        "observable_exact": int(correct.all(axis=1).sum()),
    }
