"""Actor boundary, marker inputs, memory payload and threshold calibration."""

import sys

import numpy as np
import pytest
import torch

pytest.importorskip("cv2")
from openskydive.refer.canvas import composite, make_scene
from openskydive.refer.vision import (
    FORMAT, K, METHODS, Vision, VisionNet, bind_inputs, candidates, load_vision, values,
)
from openskydive.refer.vision_train import GRID, calibrate, gather


def engine():
    return Vision(VisionNet(), {k: (.1, .001) for k in ("learned", "ncc", "no_overlay")})


def test_memory_payload_and_clean_separation():
    f = make_scene(0).frame
    model = engine()
    size = dict(static=9, no_history=0)
    for name in METHODS:
        memory = model.bind(f.before, f.overlay, f.proposals, name)
        assert memory.payload_bytes == size.get(name, 6145)
        if name == "no_history":
            assert memory.centers is None and memory.patches is None and memory.circle is None
        elif name == "static":
            assert memory.patches is None and not memory.centers.flags.writeable
        else:
            src = composite(f.before, f.overlay) if name == "no_overlay" else f.before
            assert not np.shares_memory(src, memory.patches)
            assert not memory.patches.flags.writeable
            for patch, (x0, y0, x1, y1) in zip(memory.patches, f.proposals, strict=True):
                np.testing.assert_array_equal(patch, src[y0:y1, x0:x1])


def test_no_implicit_role_and_no_order_contamination():
    model = engine()
    f = make_scene(1).frame
    g = make_scene(1, flip=True).frame
    for name in ("learned", "ncc", "static", "no_reject"):
        bare, left, right = [model.bind(f.before, overlay, f.proposals, name)
                             for overlay in (None, f.overlay, g.overlay)]
        assert model.locate(bare, f.now, 0).xy is None
        for j in (0, 1):
            got = model.locate(bare, f.now, j, by_order=True)
            assert got == model.locate(left, f.now, j, by_order=True)
            assert got == model.locate(right, f.now, j, by_order=True)
            if name == "no_reject":
                assert got.xy is not None
    with pytest.raises(ValueError):
        model.locate(left, f.now, 2)


def test_all_direct_methods_ignore_unasked_annotations():
    model = engine()
    f = make_scene(1, case="swap").frame
    g = make_scene(1, case="swap", flip=True).frame
    for name in METHODS:
        bare = model.bind(f.before, None, f.proposals, name)
        expected = [model.locate(bare, f.now, j, by_order=True) for j in (0, 1)]
        for layer in (f.overlay, g.overlay, np.zeros_like(f.overlay), object()):
            m = model.bind(f.before, layer, f.proposals, name, asked=False)
            if name != "no_history":
                assert m.circle == -1
                assert model.locate(m, f.now, 0).xy is None
            for j in (0, 1):
                assert model.locate(m, f.now, j, by_order=True) == expected[j]
    with pytest.raises(ValueError):
        model.bind(f.before, f.overlay, f.proposals, asked=1)


def test_binding_sees_only_past_pixels():
    f = make_scene(2).frame
    _, rgb, alpha = bind_inputs(f.before, f.overlay, f.proposals, False)
    _, mixed, flat = bind_inputs(f.before, f.overlay, f.proposals, True)
    assert alpha.shape == (2, 48, 48, 1)
    assert flat.shape == (2, 48, 48, 3)
    assert not np.array_equal(rgb, mixed)
    with pytest.raises(ValueError):
        bind_inputs(f.before, f.overlay, np.zeros((2, 4), np.int16), True)
    with pytest.raises(ValueError):
        # The first invalid box would have apparent width 32 in uint8.
        bind_inputs(f.before, f.overlay, np.array([[248, 16, 24, 48], [16, 16, 48, 48]], np.uint8), False)


def test_dense_match_without_current_boxes_and_duplicate_tie():
    rng = np.random.default_rng(9702)
    image = rng.integers(0, 256, (224, 384, 3), np.uint8)
    patch = image[73:105, 217:249].copy()
    xy, crops, maps = candidates(patch, image)
    assert crops.shape == (K+1, 32, 32, 3) and maps.shape == (K, 4)
    assert xy[0].tolist() == [233, 89] and maps[0, 0] > .99
    image[120:152, 60:92] = patch
    xy, _, maps = candidates(patch, image)
    assert set(map(tuple, xy[:2])) == {(233, 89), (76, 136)}
    _, _, gap, _ = values(None, maps[None], "ncc")
    assert gap[0] < .0001
    _, _, maps = candidates(np.zeros_like(patch), image)
    assert (maps == -1).all()


def test_calibration_matches_exhaustive_thresholds():
    scores = np.array([.9, .91, .2, .25, .83, .77, .66, .51])
    gap = np.array([.03, .008, .1, .092, .49, .09, .17, .09])
    empty = np.array([False]*7+[True])
    present = np.array([True, False, False, True, True, True, True, True])
    correct = np.array([True, False, False, False, True, False, True, True])
    limits, report = calibrate(scores, gap, empty, correct, present)
    assert report["wrong_absent"] == 0
    ok = ((scores >= GRID[:, None, None]) & (gap >= GRID[None, :, None]) & ~empty)
    safe = ~(ok & ~present).any(-1)
    correct_count = (ok & correct).sum(-1)
    wrong_count = (ok & present & ~correct).sum(-1)
    keep = safe & (correct_count == correct_count[safe].max())
    keep &= wrong_count == wrong_count[keep].min()
    i, j = np.argwhere(keep)[0]
    assert limits == (GRID[i], GRID[j])
    with pytest.raises(ValueError):
        gather("dev", [])


def test_checkpoint_shape_and_cpu(tmp_path):
    path = tmp_path/"model.pt"
    model = engine()
    torch.save(dict(format=FORMAT, weights=model.model.state_dict(), thresholds=model.thresholds), path)
    reread = load_vision(path)
    assert sum(p.numel() for p in reread.model.parameters()) == 44244
    with pytest.raises(ValueError):
        load_vision(path, "cuda")
    torch.save(dict(format="other"), path)
    with pytest.raises(ValueError):
        load_vision(path)


def test_reproduction_refuses_to_overwrite_evidence(tmp_path, monkeypatch):
    from openskydive.refer import vision_dev, vision_train

    old = tmp_path/"development.json"
    old.write_bytes(b"preexisting")
    monkeypatch.setattr(sys, "argv", ["test", "--out", str(tmp_path)])
    for module in (vision_train, vision_dev):
        with pytest.raises(FileExistsError):
            module.main()
    assert old.read_bytes() == b"preexisting"
