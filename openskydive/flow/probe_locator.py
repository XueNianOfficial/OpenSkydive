"""Relocate a single observed launcher using only grayscale patch memory."""

from typing import NamedTuple

import cv2
import numpy as np

from ..relay import HEIGHT, STRIDE, WIDTH

SIZE = 64
RADIUS = 48
EXCLUDE = 8
MIN_SCORE = 0.70
MIN_MARGIN = 0.05


class Anchor(NamedTuple):
    left: int
    top: int
    gray: np.ndarray


def _valid(rgb):
    return (
        isinstance(rgb, np.ndarray)
        and rgb.shape == (HEIGHT, WIDTH, 3)
        and rgb.dtype == np.uint8
    )


def prepare(rgb, cell) -> Anchor | None:
    """Keep a complete, nonconstant patch at a previous Reader cell."""
    if (
        not _valid(rgb)
        or not isinstance(cell, (int, np.integer))
        or isinstance(cell, bool)
        or not 0 <= cell < (HEIGHT // STRIDE) * (WIDTH // STRIDE)
    ):
        return None
    row, col = divmod(int(cell), WIDTH // STRIDE)
    left = col * STRIDE + STRIDE // 2 - SIZE // 2
    top = row * STRIDE + STRIDE // 2 - SIZE // 2
    if not (0 <= left <= WIDTH - SIZE and 0 <= top <= HEIGHT - SIZE):
        return None
    gray = cv2.cvtColor(rgb[top : top + SIZE, left : left + SIZE], cv2.COLOR_RGB2GRAY)
    # A constant template can score 1 everywhere with TM_CCOEFF_NORMED.
    if np.ptp(gray) == 0:
        return None
    gray.setflags(write=False)
    return Anchor(left, top, gray)


def _peak(scores):
    """Consume a correlation map, ignoring neighbors within a Chebyshev ball."""
    if not np.isfinite(scores).all():
        return None
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    if best < float(np.float32(MIN_SCORE)):
        return None
    scores[
        max(0, y - EXCLUDE) : y + EXCLUDE + 1,
        max(0, x - EXCLUDE) : x + EXCLUDE + 1,
    ] = -1
    if best - float(scores.max()) < MIN_MARGIN:
        return None
    return x, y


def locate(anchor: Anchor | None, rgb) -> tuple[int, int] | None:
    """Return signed (dx, dy) within ±48 px, or abstain without padding."""
    if anchor is None or not _valid(rgb):
        return None
    x, y, template = anchor
    left, top = max(0, x - RADIUS), max(0, y - RADIUS)
    right, bottom = min(WIDTH, x + SIZE + RADIUS), min(HEIGHT, y + SIZE + RADIUS)
    search = cv2.cvtColor(rgb[top:bottom, left:right], cv2.COLOR_RGB2GRAY)
    scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    offset = _peak(scores)
    if offset is None:
        return None
    u, v = offset
    if np.ptp(search[v : v + SIZE, u : u + SIZE]) == 0:
        return None
    return left + u - x, top + v - y
