"""Motion-conditioned vertical-band samples from a pre-roll cell and observed shift."""

import numpy as np

from ..relay import HEIGHT, WIDTH
from .probe_locator import RADIUS as LIMIT
from .probe_rgb import center
from .reconfirm_scale import RADIUS, STEP

MODES = ("screen", "rows", "phase", "trim", "trim_y", "trim_x", "overlap")


def grid(cell, offset, mode):
    """Return current (rows, columns) at the chosen phase, without resampling RGB."""
    x0, y0 = center(cell)
    if (
        mode not in MODES
        or not isinstance(offset, tuple)
        or len(offset) != 2
        or any(type(d) is not int or abs(d) > LIMIT for d in offset)
    ):
        raise ValueError("invalid sampling plan")
    dx, dy = offset
    x, y = x0 + dx, y0 + dy
    if not 0 <= x < WIDTH or not 0 <= y < HEIGHT:
        raise ValueError("moved center outside image")
    left, right = max(0, x - RADIUS), min(WIDTH, x + RADIUS)
    start_y = dy % STEP if mode in ("rows", "phase", "trim_y", "overlap") else 0
    start_x = left
    if mode in ("phase", "trim_x", "overlap"):
        old_left = max(0, x0 - RADIUS)
        start_x += (old_left + dx - left) % STEP
    ys, xs = np.arange(start_y, HEIGHT, STEP), np.arange(start_x, right, STEP)
    if mode in ("trim", "trim_x", "trim_y", "overlap"):
        # Filter after constructing the grid. Starting at a clipped edge
        # would silently change phase and confound the border control.
        ys = ys[(ys >= dy) & (ys < HEIGHT + dy)]
        xs = xs[(xs >= dx) & (xs < WIDTH + dx)]
    return ys, xs


def gather(rgb, ys, xs):
    """Index a regular grid, including all three channels at each location."""
    return rgb[ys[0] : ys[-1] + 1 : STEP, xs[0] : xs[-1] + 1 : STEP]
