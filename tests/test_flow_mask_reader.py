"""Exact cache transitions and the failure of caching approved hits alone."""

import numpy as np
import pytest

from openskydive.flow import source_scene as scene
from openskydive.flow import source_status_scene as status
from openskydive.flow.mask_reader import MaskReader
from openskydive.flow.source_memory import Hit

MODES = ("bytes", "shape", "stripe", "approved")
SAFE = ("bytes", "shape", "stripe")


def reference(rgb):
    return status.enabled(rgb, scene.read(rgb, "fast"))


@pytest.mark.parametrize("bad", ("", "full", None, True, 1))
def test_invalid_modes(bad):
    with pytest.raises(ValueError):
        MaskReader(bad)


@pytest.mark.parametrize("mode", MODES)
def test_only_the_immediately_preceding_accepted_bytes_count(mode):
    reader = MaskReader(mode)
    storage = np.zeros((144, 480, 3), dtype=np.uint8)
    rgb = storage[::-1, ::2, ::-1]
    rgb[:] = scene.render((("D", (230, 134), True),))
    first = rgb.copy()
    hit = (Hit("D", 230, 134),)
    assert reader.read(rgb) == hit
    assert reader.action == "full"
    storage[:, 1::2] = 255  # Padding between logical pixels is irrelevant.
    assert reader.read(rgb) == hit
    assert reader.action == "same"
    rgb[143, 0, 0] = 220
    assert reader.read(rgb) == hit
    action = {"bytes": "full", "shape": "markers"}.get(mode, "reuse")
    assert reader.action == action
    for bad in (
        None,
        first.tolist(),
        rgb[:, :, :2],
        rgb[:-1],
        rgb.transpose(1, 0, 2),
        rgb.astype(np.float32),
        rgb.view(np.int8),  # Same bytes cannot excuse an invalid dtype.
    ):
        with pytest.raises(ValueError):
            reader.read(bad)
        assert reader.action == action
    assert reader.read(np.asfortranarray(rgb)) == hit
    assert reader.action == "same"
    first.flags.writeable = False
    assert reader.read(first) == hit
    assert reader.action == action
    rgb[143, 0, 0] = 221
    assert reader.read(rgb) == hit
    assert reader.action == "full"
    assert reader.read(first) == hit
    assert reader.action == "full"


@pytest.mark.parametrize("mode", MODES)
def test_action_matches_actual_calls_and_retained_candidates(monkeypatch, mode):
    original_read, original_enabled = scene.read, status.enabled
    calls = []

    def scan(image, channel):
        calls.append(channel)
        return original_read(image, channel)

    def check(image, candidates):
        calls.append(tuple(candidates))
        return original_enabled(image, candidates)

    monkeypatch.setattr(scene, "read", scan)
    monkeypatch.setattr(status, "enabled", check)
    reader = MaskReader(mode)
    rgb = scene.render(
        (
            ("B", (230, 134), True),
            ("A", (75, 9), False),
            ("E", (115, 9), True),
            ("A", (9, 9), True),
        )
    )
    all_hits = (Hit("A", 9, 9), Hit("A", 75, 9), Hit("B", 230, 134))
    accepted = all_hits[::2]

    def expect(action, result):
        calls.clear()
        assert reader.read(rgb) == result
        assert reader.action == action
        if action == "full":
            assert calls == ["fast", all_hits]
        elif action == "markers":
            assert calls == [accepted if mode == "approved" else all_hits]
        else:
            assert calls == []

    expect("full", accepted)
    expect("same", accepted)
    rgb[16, 110, 2] ^= 1  # Unknown glyph's marker.
    expect({"bytes": "full", "shape": "markers"}.get(mode, "reuse"), accepted)
    rgb[17, 80, 2] ^= 1  # Disabled duplicate, bottom-right marker pixel.
    expect({"bytes": "full", "approved": "reuse"}.get(mode, "markers"), accepted)
    rgb[141, 225, 2] ^= 1  # A changed blue byte still requires a marker check.
    expect("full" if mode == "bytes" else "markers", accepted)
    expect("same", accepted)
    rgb[0, 239, 0] = 221  # Unrelated bright pixel invalidates the whole mask.
    expect("full", accepted)


@pytest.mark.parametrize("mode", ("stripe", "approved"))
def test_every_raw_marker_byte_and_only_those_bytes_matter_to_reuse(mode):
    reader = MaskReader(mode)
    image = scene.render((("C", (80, 70), True),))
    hit = (Hit("C", 80, 70),)
    assert reader.read(image) == hit
    for row in range(76, 80):
        for col in range(74, 87):
            action = "markers" if row in (77, 78) and 75 <= col <= 85 else "reuse"
            for channel in range(3):
                image[row, col, channel] ^= 1  # Preserve classification and status.
                assert reader.read(image) == hit
                assert reader.action == action


@pytest.mark.parametrize("mode", SAFE)
def test_same_mask_can_reenable_any_duplicate_in_raster_order(mode):
    reader = MaskReader(mode)
    image = scene.render((("A", (230, 134), True), ("A", (9, 9), True)))
    hits = (Hit("A", 9, 9), Hit("A", 230, 134))
    assert reader.read(image) == hits
    for row, col, pixel, expected in (
        (16, 4, (98, 129, 0), hits[1:]),  # Green minus red is 31.
        (142, 235, (0, 128, 0), ()),
        (142, 235, (97, 129, 0), hits[1:]),
        (16, 4, (97, 129, 0), hits),
    ):
        image[row, col] = pixel
        assert reader.read(image) == reference(image) == expected
        assert reader.action == ("full" if mode == "bytes" else "markers")


@pytest.mark.parametrize("mode", SAFE)
def test_exchanging_two_stripes_preserves_their_multiset_but_changes_the_hit(mode):
    reader = MaskReader(mode)
    image = scene.render((("B", (9, 9), True), ("B", (120, 9), False)))
    assert reader.read(image) == (Hit("B", 9, 9),)
    left, right = image[16:18, 4:15], image[16:18, 115:126]
    left[:], right[:] = right.copy(), left.copy()
    assert reader.read(image) == reference(image) == (Hit("B", 120, 9),)
    assert reader.action == ("full" if mode == "bytes" else "markers")


@pytest.mark.parametrize("mode", MODES)
def test_moved_tile_requires_a_full_read_despite_equal_bright_pixel_counts(mode):
    reader = MaskReader(mode)
    before = scene.render((("A", (30, 90), True),))
    after = scene.render((("A", (31, 90), True),))
    assert np.count_nonzero(before[:, :, 0] > 220) == np.count_nonzero(
        after[:, :, 0] > 220
    )
    assert reader.read(before) == (Hit("A", 30, 90),)
    assert reader.read(after) == (Hit("A", 31, 90),)
    assert reader.action == "full"


def test_approved_forgets_disabled_candidates_at_full_read_and_recheck():
    reader = MaskReader("approved")
    image = scene.render((("C", (9, 9), False), ("C", (80, 9), True)))
    both = (Hit("C", 9, 9), Hit("C", 80, 9))
    assert reader.read(image) == both[1:]
    image[16:18, 4:15] = (29, 174, 88)
    assert reference(image) == both
    assert reader.read(image) == both[1:]
    assert reader.action == "reuse"
    image[16, 75, 1] = 128
    assert reference(image) == both[:1]
    assert reader.read(image) == ()
    assert reader.action == "markers"
    image[16, 75, 1] = 174
    assert reference(image) == both
    assert reader.read(image) == ()
    assert reader.action == "reuse"
    assert reader.read(image.copy()) == ()
    assert reader.action == "same"
    image[143, 239, 0] = 221
    assert reader.read(image) == both
    assert reader.action == "full"


@pytest.mark.parametrize("mode", MODES)
def test_empty_detection_then_changed_glyph_or_edge(mode):
    reader = MaskReader(mode)
    image = scene.render(())
    assert reader.read(image) == ()
    assert reader.action == "full"
    image[143, 239, 1] ^= 1
    assert reader.read(image) == ()
    assert reader.action == {"bytes": "full", "shape": "markers"}.get(mode, "reuse")
    image = scene.render((("D", (60, 40), True),))
    hit = (Hit("D", 60, 40),)
    assert reader.read(image) == hit
    assert reader.action == "full"
    for row, col in ((30, 51), (31, 50), (49, 51), (36, 56)):
        prior = image[row, col, 0]
        image[row, col, 0] = 220 if prior > 220 else 221
        assert reader.read(image) == reference(image) == ()
        assert reader.action == "full"
        image[row, col, 0] = prior
        assert reader.read(image) == hit
        assert reader.action == "full"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("change_mask", (False, True))
def test_interrupted_status_read_preserves_snapshot(monkeypatch, mode, change_mask):
    reader = MaskReader(mode)
    original = scene.render((("A", (48, 80), True),))
    expected = reader.read(original)
    changed = original.copy()
    changed[87, 43, 1] = 128
    if change_mask:
        changed[0, 0, 0] = 221

    def interrupted(*args):
        raise RuntimeError("interrupted marker check")

    with monkeypatch.context() as patch:
        patch.setattr(status, "enabled", interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            reader.read(changed)
    assert reader.action == "full"
    assert reader.read(original) == expected
    assert reader.action == "same"
    assert reader.read(changed) == ()
    assert reader.action == ("full" if change_mask or mode == "bytes" else "markers")
