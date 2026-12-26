"""Estimate current/reference contrast gain from aligned sparse RGB samples."""

import numpy as np


def estimate(prior, current, ys, xs, center):
    """Return (gain or None, distinct informative edges) in pre-roll coordinates.

    Both arrays already contain just the common sites. Differences cancel an
    additive offset per channel. Blocks restrict adjacency, not vote weights.
    """
    ys, xs = np.asarray(ys), np.asarray(xs)
    if (
        prior.dtype != np.uint8
        or current.dtype != np.uint8
        or prior.shape != current.shape
        or prior.shape != (ys.size, xs.size, 3)
        or any(
            a.ndim != 1 or a.dtype.kind not in "iu" or np.any(a[1:] <= a[:-1])
            for a in (ys, xs)
        )
    ):
        raise ValueError("expected aligned RGB bytes and increasing pixel axes")
    x, y = map(int, center)
    outside = ((ys < y - 48) | (ys >= y + 48))[:, None] | (
        (xs < x - 48) | (xs >= x + 48)
    )[None, :]

    def neighbors(axis):
        return (np.diff(axis) == 8) & (axis[:-1] // 64 == axis[1:] // 64)

    votes = []
    for a, b, close in (
        (np.s_[:, :-1], np.s_[:, 1:], neighbors(xs)[None, :]),
        (np.s_[:-1, :], np.s_[1:, :], neighbors(ys)[:, None]),
    ):
        keep = outside[a] & outside[b] & close
        dx = np.subtract(prior[b][keep], prior[a][keep], dtype=np.int16)
        first, last = current[a][keep], current[b][keep]
        valid = (
            (np.abs(dx) >= 32) & (first > 0) & (first < 255) & (last > 0) & (last < 255)
        )
        count = valid.sum(axis=1)
        use = count > 0
        if not use.any():
            continue
        dy = np.subtract(last[use], first[use], dtype=np.int16)
        ratios = np.full(dy.shape, np.inf)
        np.divide(dy, dx[use], out=ratios, where=valid[use])
        ratios.sort(axis=1)
        # Invalid channels sort last. One, two or three votes reduce to one.
        lo, mid = ratios[:, 0], ratios[:, 1]
        n = count[use]
        votes.append(np.where(n == 1, lo, np.where(n == 2, (lo + mid) / 2, mid)))
    total = sum(v.size for v in votes)
    if total < 24:
        return None, total
    values = np.concatenate(votes)
    gain = float(np.median(values))
    if not 0.5 <= gain <= 2.0:
        return None, total
    mad = np.median(np.abs(values - gain))
    # Preserve the inclusive boundary in the presence of subtraction roundoff.
    if mad > 0.10 * gain + 1e-12:
        return None, total
    return gain, total
