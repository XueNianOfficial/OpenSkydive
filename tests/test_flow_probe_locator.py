"""Image-only localization on synthetic RGB with no desktop capture."""

import numpy as np
import pytest

from openskydive.flow import probe_locator as locator

CELL = 7 * 30 + 12  # center (400, 240)


@pytest.fixture
def pattern():
    return np.random.default_rng(6291).integers(
        32, 224, size=(64, 64, 3), dtype=np.uint8
    )


def screen(pattern, x=400, y=240):
    rgb = np.full((576, 960, 3), 225, dtype=np.uint8)
    rgb[y - 32 : y + 32, x - 32 : x + 32] = pattern
    return rgb


@pytest.mark.parametrize("dx,dy", [(0, 0), (-48, 48), (48, -48), (7, -13)])
def test_integer_translation_with_brightness_and_gain(pattern, dx, dy):
    reference = screen(pattern)
    anchor = locator.prepare(reference, CELL)
    assert anchor is not None and anchor.gray.shape == (64, 64)
    reference.fill(0)
    current = screen(pattern, 400 + dx, 240 + dy) // 2 + 45
    assert locator.locate(anchor, current) == (dx, dy)


def test_flat_reference_lost_target_and_outside_search(pattern):
    flat = np.zeros((576, 960, 3), dtype=np.uint8)
    assert locator.prepare(flat, CELL) is None
    assert locator.locate(None, flat) is None
    anchor = locator.prepare(screen(pattern), CELL)
    assert locator.locate(anchor, flat) is None
    assert locator.locate(anchor, screen(pattern, 449, 240)) is None
    assert locator.locate(anchor, screen(255 - pattern)) is None


def test_equal_separated_matches_are_ambiguous(pattern):
    anchor = locator.prepare(screen(pattern), CELL)
    current = screen(pattern, 360, 240)
    current[208:272, 408:472] = pattern
    assert locator.locate(anchor, current) is None


def test_peak_threshold_and_chebyshev_boundary():
    scores = np.zeros((24, 24), np.float32)
    scores[0, 0] = 0.70
    scores[8, 8] = 0.69
    assert locator._peak(scores.copy()) == (0, 0)
    scores[8, 9] = 0.66
    assert locator._peak(scores.copy()) is None
    scores[0, 0] = 0.69
    assert locator._peak(scores.copy()) is None
    scores[0, 0], scores[8, 9] = 0.75, 0.70
    assert locator._peak(scores) == (0, 0)


def test_only_fully_supported_candidates_near_image_boundary(pattern):
    anchor = locator.prepare(screen(pattern, 48, 48), 31)
    assert locator.locate(anchor, screen(pattern, 32, 32)) == (-16, -16)
    anchor = locator.prepare(screen(pattern, 912, 528), 16 * 30 + 28)
    assert locator.locate(anchor, screen(pattern, 928, 544)) == (16, 16)
    for cell in (0, 29, 510, 539, -1, 540, True):
        assert locator.prepare(screen(pattern), cell) is None
