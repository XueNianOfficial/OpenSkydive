"""Editor-level pairing and pixel budget. No sealed deck or external media."""

import numpy as np
import pytest

from openskydive.refer.canvas import CASES, SIZES, composite, make_scene


def test_only_painted_roles_change_on_flip():
    for case in CASES:
        left = make_scene(0, case=case)
        right = make_scene(0, case=case, flip=True)
        assert left.start == right.start
        assert left.current_boxes == right.current_boxes
        for name in ("before", "now", "proposals"):
            np.testing.assert_array_equal(getattr(left.frame, name), getattr(right.frame, name))
        assert not np.array_equal(left.frame.overlay, right.frame.overlay)
        for j in (0, 1):
            assert left.target(j) == right.target(1-j)
            assert left.target(j, True) == right.target(j, True)
        assert np.array_equal(left.frame.before, make_scene(0, case="stay").frame.before)


def test_geometry_and_interventions():
    for i in range(4):
        still = make_scene(i, case="stay")
        original = {still.target(0), still.target(1)}
        for case in CASES:
            scene = make_scene(i, case=case)
            assert scene.frame.before.shape == scene.frame.now.shape == (224, 384, 3)
            assert scene.frame.overlay.shape == (224, 384, 4)
            assert scene.frame.proposals.shape == (2, 4)
            for a in (scene.frame.before, scene.frame.now, scene.frame.overlay, scene.frame.proposals):
                assert not a.flags.writeable
            present = [j for j in (0, 1) if scene.target(j) is not None]
            assert len(present) == (1 if case in ("alias", "remove", "replace") else 2)
            for j in present:
                x, y = scene.target(j)
                assert scene.hit(x, y) == j
                assert scene.hit(x-16, y-16) == j
                assert scene.hit(x+15, y+15) == j
                assert scene.hit(x+16, y) is None
                assert scene.hit_any(x, y)
                if case == "swap":
                    assert (x, y) == still.target(1-j)
                if case == "move":
                    assert (x, y) not in original
            assert not scene.hit_any(*scene.start)
            if case == "alias":
                tiles = [scene.frame.now[y0:y1, x0:x1].tobytes()
                         for x0, y0, x1, y1 in scene.current_boxes]
                assert len(tiles)-len(set(tiles)) == 1
                for tile, (x0, y0, _, _) in zip(tiles, scene.current_boxes, strict=True):
                    if tiles.count(tile) == 2:
                        assert scene.hit(x0+16, y0+16) is None


def test_overlay_stays_off_the_document():
    frame = make_scene(1).frame
    flat = composite(frame.before, frame.overlay)
    transparent = frame.overlay[..., 3] == 0
    assert transparent.any() and (~transparent).any()
    np.testing.assert_array_equal(flat[transparent], frame.before[transparent])
    assert not np.array_equal(flat, frame.before)
    for x0, y0, x1, y1 in frame.proposals:
        assert frame.overlay[(y0+y1)//2, (x0+x1)//2, 3] == 42


def test_split_boundaries_and_custom_patches():
    with pytest.raises(ValueError):
        make_scene(0, "formal")
    with pytest.raises(ValueError):
        make_scene(SIZES["train"], "train")
    with pytest.raises(ValueError):
        make_scene(0, "dev", nonce=9)
    with pytest.raises(ValueError):
        make_scene(0, patches=np.ones((2, 32, 32, 3), np.uint8))
    patches = np.full((7, 32, 32, 3), 80, np.uint8)
    assert make_scene(0, patches=patches).target(0) is None
