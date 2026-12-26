"""Pixel-level equivalence checks and a deliberately stale core-only control."""

import numpy as np
import pytest

from openskydive.flow import band_reader as band
from openskydive.flow import source_scene as scene
from openskydive.flow import source_status_scene as status
from openskydive.flow.source_memory import Hit

ALL = tuple(range(6))
MODES = ("dense", "frame", "halo", "core")


def reference(rgb):
    return status.enabled(rgb, scene.read(rgb, "fast"))


def expected(mode, changed):
    """For each changed row, enumerate possible affected top-left positions."""
    if mode == "dense" or (mode == "frame" and changed):
        return ALL
    if mode == "core":
        return tuple(sorted({y // 24 for y in changed}))
    owners = {
        top // 24 for y in changed for top in range(y - 18, y + 2) if 0 <= top < 144
    }
    return tuple(sorted(owners))


@pytest.mark.parametrize("mode", MODES)
def test_every_changed_row_counts_even_for_blue_in_the_last_column(mode):
    reader = band.BandReader(mode)
    rgb = scene.render(())
    assert reader.updated == ()
    assert reader.read(rgb) == ()
    assert reader.updated == ALL
    for row in range(144):
        rgb[row, -1, 2] ^= 1
        assert reader.read(rgb) == ()
        assert reader.updated == expected(mode, [row])
    assert reader.read(rgb.copy()) == ()
    assert reader.updated == expected(mode, [])


@pytest.mark.parametrize("mode", MODES)
def test_strided_input_is_owned_by_the_reader_and_padding_is_irrelevant(mode):
    storage = np.zeros((144, 480, 3), dtype=np.uint8)
    rgb = storage[::-1, ::2, ::-1]
    rgb[:] = scene.render((("A", (9, 9), True),))
    reader = band.BandReader(mode)
    hits = (Hit("A", 9, 9),)
    assert reader.read(rgb) == hits
    storage[:, 1::2] = 255
    assert reader.read(rgb) == hits
    assert reader.updated == expected(mode, [])
    rgb[16, 4] = (98, 129, 0)  # Green is high, but green minus red is 31.
    assert reader.read(rgb) == ()
    assert reader.updated == expected(mode, [16])
    rgb[16, 4] = (97, 129, 0)
    rgb.flags.writeable = False
    assert reader.read(rgb) == hits
    assert reader.updated == expected(mode, [16])
    assert reader.read(np.asfortranarray(rgb)) == hits
    assert reader.updated == expected(mode, [])


@pytest.mark.parametrize("mode", MODES)
def test_invalid_input_preserves_last_accepted_image_and_update_record(mode):
    reader = band.BandReader(mode)
    image = scene.render((("B", (60, 35), True),))
    assert reader.read(image) == reference(image)
    image[143, 0, 0] ^= 1
    reader.read(image)
    for bad in (
        None,
        image.tolist(),
        image[0],
        image[:-1],
        image.transpose(1, 0, 2),
        image[:, :, :2],
        image.astype(np.int16),
        image.astype(np.float32),
    ):
        with pytest.raises(ValueError):
            reader.read(bad)
        assert reader.updated == expected(mode, [143])
    assert reader.read(image.copy()) == reference(image)
    assert reader.updated == expected(mode, [])


@pytest.mark.parametrize("bad", ("partial", "", None, True, 1))
def test_unknown_modes(bad):
    with pytest.raises(ValueError):
        band.BandReader(bad)


@pytest.mark.parametrize("mode", MODES)
def test_full_and_per_band_computation_are_distinct(monkeypatch, mode):
    calls = []
    original_full, original_band = scene.read, band._band

    def full(rgb, channel):
        assert channel == "fast"
        calls.append("full")
        return original_full(rgb, channel)

    def partial(rgb, index):
        calls.append(index)
        return original_band(rgb, index)

    monkeypatch.setattr(scene, "read", full)
    monkeypatch.setattr(band, "_band", partial)
    reader = band.BandReader(mode)
    rgb = scene.render(())
    for changes in (None, [], [29, 85], [29, 85], [1, 25, 49, 73, 97, 121], []):
        if changes:
            rgb[changes, 0, 2] ^= 1
        updates = ALL if changes is None else expected(mode, changes)
        calls.clear()
        assert reader.read(rgb) == ()
        assert reader.updated == updates
        assert calls == (["full"] if updates == ALL else list(updates))


@pytest.mark.parametrize("edge", (24, 48, 72, 96, 120))
@pytest.mark.parametrize("edit", ("above", "bottom", "marker"))
def test_both_dependency_extremes_and_marker_crossing_a_boundary(edge, edit):
    top = edge if edit == "above" else edge - 1
    image = scene.render((("D", (49, top + 9), True),))
    hit = (Hit("D", 49, top + 9),)
    halo, core = (band.BandReader(mode) for mode in ("halo", "core"))
    assert halo.read(image) == core.read(image) == hit
    if edit == "above":
        row = top - 1
        image[row, 40, 0] = 221  # Suppress the start in the following band.
    elif edit == "bottom":
        row = top + 18
        image[row, 40, 0] = 220  # Break the last pixel in the left edge.
    else:
        row = top + 17
        image[row, 54, 1] = 128  # One marker pixel in the next band.
    assert reference(image) == halo.read(image) == ()
    assert halo.updated == (edge // 24 - 1, edge // 24)
    assert core.read(image) == hit
    assert core.updated == (row // 24,)
    assert core.read(image.copy()) == hit
    assert core.updated == ()
    # An irrelevant byte in the owning band forces a refresh with full context.
    image[top, 0, 2] ^= 1
    assert core.read(image) == ()
    assert core.updated == (top // 24,)


def test_every_legal_top_row_and_extreme_columns_with_an_unknown_glyph():
    reader = band.BandReader("halo")
    reader.read(scene.render(()))
    for top in range(126):
        y = top + 9
        key = "ABCD"[top % 4]
        image = scene.render(
            (
                (key, (230, y), True),
                ("E", (110, y), True),
                ("C", (65, y), False),
                (key, (9, y), True),
            )
        )
        expected_hits = (Hit(key, 9, y), Hit(key, 230, y))
        assert reader.read(image) == reference(image) == expected_hits
        assert reader.updated != ALL
        # A single glyph pixel can make a known target unknown.
        image[top + 6, 224, 0] = 255 - image[top + 6, 224, 0]
        assert reader.read(image) == reference(image) == expected_hits[:1]


def test_partial_replacement_uses_row_major_order_and_preserves_ambiguity():
    tiles = (
        ("B", (90, 133), True),
        ("A", (100, 33), True),
        ("B", (50, 33), True),
        ("A", (210, 32), True),
        ("C", (18, 80), True),
        ("D", (150, 9), True),
    )
    image = scene.render(tiles)
    ordered = sorted(tiles, key=lambda t: (t[1][1], t[1][0]))
    expected_hits = tuple(Hit(k, x, y) for k, (x, y), _ in ordered)
    reader = band.BandReader("halo")
    assert reader.read(image) == expected_hits
    # Band 0's halo also contains starts owned by band 1.
    image[0, 0, 2] ^= 1
    assert reader.read(image) == expected_hits
    assert reader.updated == (0,)
    # A band with no remaining detections must replace its old results.
    cleared = scene.render(tuple(t for t in tiles if t[1][1] != 33))
    remaining = tuple(h for h in expected_hits if h.y != 33)
    assert reader.read(cleared) == reference(cleared) == remaining
    assert reader.updated == (0, 1)
    assert reader.read(image) == expected_hits


def test_aborted_refresh_cannot_commit_a_partial_cache(monkeypatch):
    reader = band.BandReader("halo")
    original = scene.render((("A", (30, 9), True), ("B", (30, 134), True)))
    first = reader.read(original)
    changed = scene.render(())
    update = band._band

    def fail_after_first(rgb, index):
        if index == 5:
            raise RuntimeError("simulated interrupted scan")
        return update(rgb, index)

    with monkeypatch.context() as patch:
        patch.setattr(band, "_band", fail_after_first)
        with pytest.raises(RuntimeError, match="interrupted"):
            reader.read(changed)
    assert reader.updated == ALL
    assert reader.read(original) == first
    assert reader.updated == ()
    # Refresh another band to force reassembly from the retained bands.
    original[70, 0, 2] ^= 1
    assert reader.read(original) == first
    assert reader.read(changed) == ()


def test_incremental_reads_match_reference_on_non_tile_pixels_and_clipped_boxes():
    rng = np.random.default_rng(40171)
    reader = band.BandReader("halo")
    image = scene.render((("A", (60, 39), True), ("D", (177, 94), True)))
    assert reader.read(image) == reference(image)
    for row in (0, 23, 24, 47, 72, 91, 119, 125, 126, 143):
        image[row] = rng.integers(0, 256, size=(240, 3), dtype=np.uint8)
        assert reader.read(image) == reference(image)
        assert reader.updated == expected("halo", [row])
    # Bright clipped corners cannot form a complete 19-pixel tile.
    image[126:, -18:] = 255
    assert reader.read(image) == reference(image)
    assert reader.updated == (4, 5)
