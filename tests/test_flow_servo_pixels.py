"""Offline feedback controls for the synthetic servo scene."""

import numpy as np
import pytest

from openskydive.flow.servo_pixels import (
    HEIGHT,
    RADIUS,
    WIDTH,
    read_pointer,
    read_target,
    render,
)


def test_only_feedback_differs():
    pos = (24, 18)
    hidden, overlay, hotspot = (
        render(pos, pos, mode) for mode in ("hidden", "overlay", "hotspot")
    )
    assert hidden.shape == (64, 96, 4) and hidden.dtype == np.uint8
    assert not hidden[..., 3].any() and not overlay[..., 3].any()
    np.testing.assert_array_equal(hidden[..., :3], hotspot[..., :3])
    assert np.count_nonzero(hotspot[..., 3]) == 1 and hotspot[18, 24, 3] == 255
    changed = np.any(overlay != hidden, axis=-1)
    y, x = np.nonzero(changed)
    assert (x.min(), y.min(), x.max(), y.max()) == (24, 18, 30, 26)
    assert read_pointer(hidden, "hidden") is None
    assert read_target(overlay) == pos  # Each edge remains partially visible.


@pytest.mark.parametrize("mode", ["overlay", "hotspot"])
def test_pointer_clipping_and_absence(mode):
    for pos in [(0, 0), (WIDTH - 1, HEIGHT - 1), (94, 17), (35, 61), (36, 44)]:
        frame = render(None, pos, mode)
        assert read_pointer(frame.copy(), mode) == pos
        assert read_target(frame) is None
    blank = render(None, (0, 0), "hidden")
    assert read_pointer(blank, mode) is None
    duplicate = render(None, (13, 7), mode)
    duplicate[30:] = render(None, (33, 37), mode)[30:]
    assert read_pointer(duplicate, mode) is None


def test_occluded_edge_rejects_only_on_overlay():
    target, pointer = (39, 24), (37, 18)
    frame = render(target, pointer, "overlay")
    assert read_pointer(frame, "overlay") == pointer
    assert read_target(frame) is None
    assert read_target(frame, target) is None
    assert read_target(render(target, pointer, "hotspot")) == target


@pytest.mark.parametrize("mode", ["hidden", "overlay", "hotspot"])
def test_target_requires_full_extent_even_in_crop(mode):
    pointer = (92, 6)
    for target in [(2, 2), (93, 61), (14, 13), (80, 44)]:
        frame = render(target, pointer, mode)
        assert read_target(frame) == read_target(frame, target) == target
    assert read_target(render((1, 1), pointer, mode)) is None
    target = (24, 32)
    frame = render(target, pointer, mode)
    for sign in (-1, 1):
        assert read_target(frame, (24 + sign * (8 - RADIUS), 32)) == target
        assert read_target(frame, (24, 32 + sign * (9 - RADIUS))) is None
    assert read_target(frame, (80, 44)) is None


def test_unknown_mode_and_invalid_hotspot():
    with pytest.raises(ValueError):
        render(None, (0, 0), "plain")
    with pytest.raises(ValueError):
        read_pointer(render(None, (0, 0), "hidden"), "plain")
    with pytest.raises(ValueError):
        render(None, (-1, 0), "hotspot")
