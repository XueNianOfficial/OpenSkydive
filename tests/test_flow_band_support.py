"""Separate sampling phase from replicated borders in motion-adjusted bands."""

import numpy as np
import pytest

from openskydive.flow.band_grid import gather, grid


def translated(rgb, dx, dy):
    """Integer translation with edge replication, independent of the sampler."""
    h, w = rgb.shape[:2]
    rows = np.clip(np.arange(h) - dy, 0, h - 1)
    cols = np.clip(np.arange(w) - dx, 0, w - 1)
    return rgb[np.ix_(rows, cols)]


@pytest.mark.parametrize(
    "mode, first_y, first_x",
    [
        ("trim", 0, 24),
        ("trim_y", 7, 24),
        ("trim_x", 0, 21),
        ("overlap", 7, 21),
    ],
)
def test_diagonal_preserves_each_chosen_phase_before_trimming(mode, first_y, first_x):
    # Center (16, 48) becomes (37, 31). The new band ends at 165.
    # The first 21 columns and the last 17 rows are replicated.
    ys, xs = grid(30, (21, -17), mode)
    np.testing.assert_array_equal(ys, np.arange(first_y, 559, 8))
    np.testing.assert_array_equal(xs, np.arange(first_x, 165, 8))


def test_trimming_does_not_restart_the_screen_grid_at_the_first_valid_pixel():
    ys, xs = grid(0, (13, 11), "trim")
    assert (ys[0], xs[0]) == (16, 16)
    # Clipping first and then stepping from (13, 11) would switch both phases.
    moved_y, moved_x = grid(0, (13, 11), "overlap")
    assert (moved_y[0], moved_x[0]) == (11, 13)


@pytest.mark.parametrize("mode", ["trim", "trim_y", "trim_x", "overlap"])
@pytest.mark.parametrize("cell, dx, dy", [(30, 21, -17), (509, -13, 11)])
def test_gather_matches_source_pixels_on_common_support(mode, cell, dx, dy):
    original = np.random.default_rng(85457).integers(
        256, size=(576, 960, 3), dtype=np.uint8
    )
    current = translated(original, dx, dy)
    ys, xs = grid(cell, (dx, dy), mode)
    assert 0 <= ys[0] - dy <= ys[-1] - dy < 576
    assert 0 <= xs[0] - dx <= xs[-1] - dx < 960
    actual = gather(current, ys, xs)
    np.testing.assert_array_equal(actual, gather(original, ys - dy, xs - dx))
    np.testing.assert_array_equal(actual, original[np.ix_(ys - dy, xs - dx)])


def test_aligning_phase_alone_can_count_the_same_edge_three_times():
    original = np.zeros((576, 960, 3), dtype=np.uint8)
    original[:, 0, 0] = 255
    current = translated(original, 21, 0)
    phase = gather(current, *grid(0, (21, 0), "phase"))
    shared = gather(current, *grid(0, (21, 0), "overlap"))
    # Columns 5, 13 and 21 all read original column zero.
    assert np.count_nonzero(phase[0, :, 0]) == 3
    assert np.count_nonzero(shared[0, :, 0]) == 1


def test_overlap_cannot_recover_a_row_that_left_the_image():
    original = np.zeros((576, 960, 3), dtype=np.uint8)
    original[8, :, 1] = 255
    current = translated(original, 0, -17)
    assert gather(original, *grid(30, (0, 0), "screen")).any()
    assert not gather(current, *grid(30, (0, -17), "overlap")).any()
