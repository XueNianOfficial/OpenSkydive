"""Pixel-level contracts for the two incremental synthetic readers."""

import numpy as np
import pytest
from PIL import Image

from openskydive.atlas.screens import glyph
from openskydive.flow import tile_reader as tiles
from openskydive.flow.tile_reader import BandReader, Hit, StripeReader, read_full

READERS = (BandReader, StripeReader)
YES = (29, 174, 88)
NO = (184, 38, 43)


def render(*items):
    frame = np.empty((144, 240, 3), dtype=np.uint8)
    frame[:] = (53, 69, 89)
    for name, x, y, enabled in items:
        tile = frame[y - 9 : y + 10, x - 9 : x + 10]
        assert tile.shape == (19, 19, 3) and np.all(tile[:, :, 0] == 53)
        tile[:] = (240, 244, 248)
        ink = glyph(name, False).resize((13, 13), Image.Resampling.NEAREST)
        tile[3:16, 3:16][np.asarray(ink) >= 128] = (17, 31, 53)
        tile[16:18, 4:15] = YES if enabled else NO
    return frame


@pytest.mark.parametrize("factory", READERS)
def test_duplicate_enablement_survives_unchanged_shapes(factory):
    reader = factory()
    a, b = Hit("A", 9, 9), Hit("A", 230, 134)
    rgb = render(("A", 230, 134, True), ("A", 9, 9, False))
    assert reader.read(rgb) == (b,)
    for y, x, color, hits in (
        (16, 4, YES, (a, b)),
        (141, 225, (98, 129, 0), (a,)),
        (141, 225, (97, 129, 0), (a, b)),
        (16, 4, (0, 128, 0), (b,)),
        (141, 225, NO, ()),
        (16, 4, YES, (a,)),
    ):
        rgb[y : y + 2, x : x + 11] = color
        assert reader.read(rgb) == read_full(rgb) == hits
    rgb[16:18, 4:15], rgb[141:143, 225:236] = NO, YES
    assert reader.read(rgb) == (b,)


@pytest.mark.parametrize("factory", READERS)
@pytest.mark.parametrize("boundary", (24, 48, 72, 96, 120))
@pytest.mark.parametrize("edit", ("preceding", "edge", "marker"))
def test_reuse_must_consider_every_dependent_row(factory, boundary, edit):
    reader = factory()
    top = boundary if edit == "preceding" else boundary - 1
    rgb = render(("D", 49, top + 9, True))
    expected = (Hit("D", 49, top + 9),)
    assert reader.read(rgb) == expected
    pristine = rgb.copy()
    if edit == "preceding":
        rgb[top - 1, 40, 0] = 221
    elif edit == "edge":
        rgb[top + 18, 40, 0] = 220
    else:
        rgb[top + 17, 54, 1] = 128
    assert reader.read(rgb) == read_full(rgb) == ()
    assert reader.read(pristine) == expected


def test_bands_recompute_only_owners_and_rescan_after_all_change():
    rgb = render()
    reader = BandReader()
    assert reader.read(rgb) == () and reader.updated == tuple(range(6))
    for y in range(144):
        rgb[y, -1, 2] ^= 1
        assert reader.read(rgb) == ()
        assert reader.updated == tuple(
            sorted(
                {start // 24 for start in range(144) if start - 1 <= y <= start + 18}
            )
        )
    reader.read(rgb.copy())
    assert reader.updated == ()
    rgb[:, :, 1] ^= 1
    reader.read(rgb)
    assert reader.updated == tuple(range(6))


def test_stripe_uses_ordered_bytes_and_relocates_equal_area_moves():
    rgb = render(("B", 28, 48, True), ("B", 112, 48, False))
    reader = StripeReader()
    assert reader.read(rgb) == (Hit("B", 28, 48),)
    assert reader.action == "full"
    rgb[0, 0] = (220, 92, 12)
    assert reader.read(rgb) == (Hit("B", 28, 48),)
    assert reader.action == "reuse"
    left, right = rgb[55:57, 23:34], rgb[55:57, 107:118]
    left[:], right[:] = right.copy(), left.copy()
    assert reader.read(rgb) == (Hit("B", 112, 48),)
    assert reader.action == "markers"
    moved = render(("B", 28, 48, False), ("B", 113, 48, True))
    assert np.sum(moved[:, :, 0] > 220) == np.sum(rgb[:, :, 0] > 220)
    assert reader.read(moved) == (Hit("B", 113, 48),)
    assert reader.action == "full"
    assert reader.read(moved.copy()) == (Hit("B", 113, 48),)
    assert reader.action == "same"


@pytest.mark.parametrize("factory", READERS)
def test_buffer_reuse_and_rejected_frames_do_not_mutate_history(factory):
    reader = factory()
    storage = np.zeros((144, 480, 3), dtype=np.uint8)
    rgb = storage[::-1, ::2, ::-1]
    rgb[:] = render(("C", 99, 51, True))
    assert reader.read(rgb) == (Hit("C", 99, 51),)
    storage[:, 1::2] = 255
    assert reader.read(rgb) == (Hit("C", 99, 51),)
    for bad in (
        None,
        [1],
        rgb[0],
        rgb[:-1],
        rgb[:, :, :2],
        rgb.view(np.int8),
        rgb.astype(float),
    ):
        with pytest.raises(ValueError):
            reader.read(bad)
    assert reader.read(np.asfortranarray(rgb)) == (Hit("C", 99, 51),)
    rgb[58, 94, 1] = 128
    assert reader.read(rgb) == ()


@pytest.mark.parametrize("factory", READERS)
def test_error_on_marker_read_preserves_previous_valid_frame(factory, monkeypatch):
    reader = factory()
    a = render(("C", 70, 37, True))
    b = a.copy()
    b[44, 65, 1] = 0
    expected = reader.read(a)

    def fault(*_args):
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(tiles, "_enabled", fault)
        with pytest.raises(RuntimeError, match="interrupted"):
            reader.read(b)
    assert reader.read(a) == expected
    assert reader.read(b) == ()


@pytest.mark.parametrize("factory", READERS)
def test_reordered_disappearances_and_newly_enabled_targets(factory):
    reader = factory()
    rng = np.random.default_rng(8108659)
    for _ in range(100):
        sites = [
            (
                "ABCD"[rng.integers(4)],
                30 + i * 55,
                int(rng.integers(9, 135)),
                bool(rng.integers(2)),
            )
            for i in range(4)
            if rng.integers(3)
        ]
        rgb = render(*sites)
        expected = tuple(
            Hit(k, x, y)
            for k, x, y, ok in sorted(sites, key=lambda s: (s[2], s[1]))
            if ok
        )
        assert reader.read(rgb) == read_full(rgb) == expected
        rgb[:, :, 2] ^= 1
        assert reader.read(rgb) == expected
        for _, x, y, _ in sites:
            rgb[y + 7, x - 5, 1] = 0
        assert reader.read(rgb) == read_full(rgb) == ()
