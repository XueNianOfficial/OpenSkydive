"""Independent pixel-membership checks for translated RGB sampling bands."""

import numpy as np
import pytest

from openskydive.flow.band_grid import grid

MODES = ("screen", "rows", "phase", "overlap")


def oracle(cell, offset, mode):
    """Enumerate screen pixels, undoing translation to test pre-roll support."""
    dx, dy = offset
    old_x = 32 * (cell % 30) + 16
    left = max(0, old_x + dx - 128)
    ys, xs = [], []
    for y in range(576):
        old_y = y - dy
        if mode == "overlap" and not 0 <= old_y < 576:
            continue
        if (y if mode == "screen" else old_y) % 8 == 0:
            ys.append(y)
    for x in range(960):
        old = x - dx
        if not -128 <= old - old_x < 128:
            continue
        if mode == "overlap" and not 0 <= old < 960:
            continue
        # Every pre-roll center and its clipped left endpoint are multiples of 8.
        sample = old if mode in ("phase", "overlap") else x - left
        if sample % 8 == 0:
            xs.append(x)
    return ys, xs


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "cell,offset",
    [
        (0, (-16, -16)),
        (0, (13, -7)),
        (29, (15, 48)),
        (510, (48, 15)),
        (539, (15, 15)),
        (539, (-13, 15)),
        (31, (-48, -48)),
        (31, (48, 48)),
        (102, (-17, -29)),
        (102, (23, 9)),
        (123, (17, -13)),
        (124, (-17, 13)),
    ],
)
def test_membership_order_and_support(mode, cell, offset):
    actual = grid(cell, offset, mode)
    expected = oracle(cell, offset, mode)
    for axis, pixels in zip(actual, expected, strict=True):
        assert isinstance(axis, np.ndarray) and axis.ndim == 1
        assert np.issubdtype(axis.dtype, np.integer)
        np.testing.assert_array_equal(axis, pixels)


def test_left_clip_distinguishes_all_four_conventions():
    args = 0, (13, 11)
    screen_y, screen_x = grid(*args, "screen")
    rows_y, rows_x = grid(*args, "rows")
    phase_y, phase_x = grid(*args, "phase")
    overlap_y, overlap_x = grid(*args, "overlap")
    assert (screen_y[0], rows_y[0], phase_y[0], overlap_y[0]) == (0, 3, 3, 11)
    assert (screen_x[0], rows_x[0], phase_x[0], overlap_x[0]) == (0, 0, 5, 13)
    assert (screen_x[-1], rows_x[-1], phase_x[-1], overlap_x[-1]) == (
        152,
        152,
        149,
        149,
    )


def test_zero_displacement_reproduces_original_band_in_every_column():
    for col in range(30):
        expected = oracle(col, (0, 0), "screen")
        for mode in MODES:
            ys, xs = grid(col, (0, 0), mode)
            np.testing.assert_array_equal(ys, expected[0])
            np.testing.assert_array_equal(xs, expected[1])


@pytest.mark.parametrize(
    "cell,offset,mode",
    [
        (-1, (0, 0), "screen"),
        (540, (0, 0), "rows"),
        (True, (0, 0), "phase"),
        (np.int64(5), (0, 0), "overlap"),
        (102, (0, 0), "unknown"),
        (102, (0, 0), None),
        (102, None, "screen"),
        (102, (1,), "rows"),
        (102, (1, 2, 3), "phase"),
        (102, (True, 2), "overlap"),
        (102, (1, 2.0), "screen"),
        (102, (-49, 0), "rows"),
        (102, (49, 0), "phase"),
        (102, (0, -49), "overlap"),
        (102, (0, 49), "screen"),
        (0, (-17, 0), "overlap"),
        (0, (0, -17), "phase"),
        (539, (16, 0), "rows"),
        (539, (0, 16), "screen"),
    ],
)
def test_invalid_parameters_and_offscreen_centers(cell, offset, mode):
    with pytest.raises(ValueError):
        grid(cell, offset, mode)
