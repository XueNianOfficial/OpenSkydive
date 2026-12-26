"""Holdout appearance tests use an in-memory renderer and no checkpoints."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from openskydive.flow import affordance_shift as shift

HIT = {"A": (100, 100), "B": (200, 100), "C": (320, 200), "D": (200, 300)}


@pytest.fixture
def synthetic(monkeypatch):
    rgb = np.random.default_rng(735).integers(256, size=(576, 960, 3), dtype=np.uint8)

    def render(scene):
        assert scene.page == 0 and not scene.flipped
        return rgb, HIT, None

    monkeypatch.setattr(shift.reader, "render", render)
    return rgb


def test_transform_order_rounding_and_edge_replication(synthetic):
    rgb = synthetic
    original = rgb.copy()
    np.testing.assert_array_equal(
        shift.LUT, [round(0.88 * color + 24) for color in range(256)]
    )
    seen = []
    for key, mask, actual in shift.scenes(101, "C"):
        seen.append((key, mask))
        assert actual.dtype == np.uint8 and actual.shape == rgb.shape
        if key == "drift":
            base = shift.reader.overlay(rgb, HIT, mask, "unseen_disabled")
            expected = np.rint(0.88 * base + 24).astype(np.uint8)
        else:
            assert key == "faint"
            base = rgb.copy()
            for i, (x, y) in enumerate(HIT.values()):
                if mask & (1 << i):
                    continue
                tile = base[y - 38 : y + 39, x - 38 : x + 39]
                tile[:] = np.floor(0.875 * tile + 0.125 * shift.reader.BACKDROP + 0.5)
            expected = np.pad(base, ((3, 0), (5, 0), (0, 0)), mode="edge")[:576, :960]
        np.testing.assert_array_equal(actual, expected)
    assert seen == [(k, m) for m in range(16) for k in ("drift", "faint")]
    np.testing.assert_array_equal(original, rgb)


@pytest.fixture
def inputs(synthetic, monkeypatch):
    # Use a tiny layout bank with no baseline scores or cells to copy.
    seeds = [101, 102, 103, 104]
    raw = b"frozen reader fixture"
    source = hashlib.sha256()
    for _ in seeds:
        for mask in range(2):
            source.update(shift.reader.overlay(synthetic, HIT, mask, "unseen_disabled"))
    record = {
        "format": "openskydive.flow.reader_bank.v1",
        "targets": "ABCD",
        "mask_semantics": "bit 0 = A",
        "layout_seed": shift.reader.LAYOUT_SEED,
        "seeds": seeds,
        "windows": list("ABCD"),
        "reader_sha256": hashlib.sha256(raw).hexdigest(),
        "banks": {"unseen_disabled": {"rgb_sha256": source.hexdigest()}},
    }
    files = {"base": record}
    calls = []

    def path(name):
        def read_bytes():
            return raw if name == "reader" else json.dumps(files[name]).encode()

        return SimpleNamespace(read_bytes=read_bytes)

    def predict(net, rgb):
        assert net == raw and rgb.shape == (576, 960, 3)
        calls.append(hashlib.sha256(rgb).hexdigest())
        return [0.1] * 4, [0, 1, 2, 3]

    monkeypatch.setattr(shift, "Path", path)
    monkeypatch.setattr(shift.reader, "layout_seeds", lambda: seeds.copy())
    monkeypatch.setattr(shift.reader, "LAYOUTS", 4)
    monkeypatch.setattr(shift.reader, "MASKS", 2)
    monkeypatch.setattr(shift.reader, "load_reader", lambda src: src.read())
    monkeypatch.setattr(shift.reader, "predict", predict)
    return files, calls


def test_frozen_layout_and_fresh_predictions(inputs):
    files, calls = inputs
    report = files["shift"] = shift.build("reader", "base")
    assert len(calls) == 4 * 2 * 2 + 2  # One warm-up per condition.
    assert len(set(calls)) == 4  # Same synthetic scene on all layouts.
    assert report["disabled_overlay_opacity"] == {"drift": 0.25, "faint": 0.125}
    assert set(report["banks"]) == {"drift", "faint"}
    patches = shift.load("shift")
    for key, bank in report["banks"].items():
        assert np.shape(bank["scores"]) == np.shape(bank["cells"]) == (4, 2, 4)
        assert len(bank["predict_ms_p50_p95"]) == 2
        assert patches[key].shape == (4, 2, 4, 3, 24, 24)
        assert patches[key].dtype == np.float32
    for key, mask, rgb in shift.scenes(101, "A"):
        np.testing.assert_array_equal(
            patches[key][0, mask], shift.local.crop(rgb, [0, 1, 2, 3])
        )


@pytest.mark.parametrize("key", ["drift", "faint"])
def test_corrupt_heldout_rgb_hash_rejected(inputs, key):
    files, _ = inputs
    report = files["shift"] = shift.build("reader", "base")
    report["banks"][key]["rgb_sha256"] = "0" * 64
    with pytest.raises(ValueError, match=key + " RGB digest mismatch"):
        shift.load("shift")


def test_mismatched_checkpoint_layout_or_original_appearance(inputs):
    files, calls = inputs
    base = files["base"]
    original = base["reader_sha256"]
    base["reader_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checkpoint"):
        shift.build("reader", "base")
    base["reader_sha256"] = original
    base["windows"].reverse()
    with pytest.raises(ValueError, match="layout"):
        shift.build("reader", "base")
    assert not calls
    base["windows"].reverse()
    base["banks"]["unseen_disabled"]["rgb_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="original 25%"):
        shift.build("reader", "base")
