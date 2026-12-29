"""Byte-array controls for offset-invariant contrast fitting."""

import numpy as np
import pytest

from openskydive.flow.pair_gain import estimate


def stripes(delta=60, step=80):
    """Four rows of six informative edges, alternating both signs."""
    phase = (np.arange(7) % 2)[None, :, None]
    prior = np.broadcast_to(40 + step * phase, (4, 7, 3)).astype(np.uint8)
    levels = np.broadcast_to(delta, (4, 3))[:, None, :]
    current = (np.array([20, 30, 40]) + phase * levels).astype(np.uint8)
    return prior, current, np.arange(4) * 8, np.arange(7) * 8, (240, 144)


def test_per_channel_bias_and_minimum_edge_count():
    args = stripes()
    assert estimate(*args) == (0.75, 24)
    args[1][0, 0] = (0, 255, 0)
    assert estimate(*args) == (None, 23)


def test_each_edge_casts_one_vote_independent_of_channel_count():
    args = stripes([[60] * 3] * 3 + [[100] * 3])
    args[1][:3, :, 1:] = (255, 0)
    assert estimate(*args) == (0.75, 24)


def test_rgb_medians_and_thresholds():
    args = stripes([16, 24, 40], step=32)
    assert estimate(*args) == (0.75, 24)
    args[1][:, :, 2] = 255
    assert estimate(*args) == (0.625, 24)
    assert estimate(*stripes(step=31)) == (None, 0)
    args = stripes(step=32, delta=24)
    args[1][:, ::2] = (1, 230, 255)
    args[1][:, 1::2] = (25, 254, 255)
    assert estimate(*args) == (0.75, 24)


@pytest.mark.parametrize("delta,gain", [(39, None), (40, 0.5), (160, 2.0), (161, None)])
def test_inclusive_gain_limits(delta, gain):
    assert estimate(*stripes(delta)) == (gain, 24)


def test_negative_slopes_are_evidence_and_mad_boundary_is_inclusive():
    args = stripes()
    args[1][:] = 255 - args[1]
    assert estimate(*args) == (None, 24)
    boundary = [[72] * 3] * 2 + [[88] * 3] * 2
    assert estimate(*stripes(boundary)) == (1.0, 24)
    noisy = [[71] * 3] * 2 + [[89] * 3] * 2
    assert estimate(*stripes(noisy)) == (None, 24)


def test_spatial_support_in_original_coordinates():
    # Include partial blocks, missing sites and both target boundaries.
    xs = np.delete(np.arange(24, 216, 8), [2, 17])
    ys = np.delete(np.arange(40, 248, 8), [1, 15])
    x, y = 112, 144
    prior = 2 * np.random.default_rng(257).integers(
        120, size=(len(ys), len(xs), 3), dtype=np.uint8
    )
    current = prior // 2 + 20
    points = {
        (px, py): prior[i, j].astype(int)
        for i, py in enumerate(ys)
        for j, px in enumerate(xs)
        if not (x - 48 <= px < x + 48 and y - 48 <= py < y + 48)
    }
    count = 0
    for (px, py), first in points.items():
        for u, v in ((px + 8, py), (px, py + 8)):
            if (u, v) not in points or (px // 64, py // 64) != (u // 64, v // 64):
                continue
            count += int(np.max(np.abs(first - points[u, v])) >= 32)
    assert estimate(prior, current, ys, xs, (x, y)) == (0.5, count)


def test_misaligned_axes_are_rejected():
    prior, current, ys, xs, center = stripes()
    with pytest.raises(ValueError):
        estimate(prior, current, ys, xs[::-1], center)
    with pytest.raises(ValueError):
        estimate(prior, current[:, 1:], ys, xs, center)
