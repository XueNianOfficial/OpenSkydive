"""Paired RGB transforms and evidence provenance, with in-memory fixtures only."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from openskydive.flow import reconfirm_bank as rb

CENTERS = {"A": (80, 80), "B": (215, 114), "C": (318, 248), "D": (142, 326)}


@pytest.fixture
def scene(monkeypatch):
    rgb = np.random.default_rng(713).integers(256, size=(576, 960, 3), dtype=np.uint8)

    def fake_render(info):
        assert info.page == 0 and not info.flipped
        return rgb, CENTERS, None

    monkeypatch.setattr(rb.reader, "render", fake_render)
    return rgb


def test_exact_transform_support_and_order(scene):
    original = scene.copy()
    expected_lut = np.array([round(0.79 * i + 33) for i in range(256)], np.uint8)
    np.testing.assert_array_equal(expected_lut, rb.LUT)
    frames = iter(rb.frames(11, "A"))
    for mask in range(16):
        expected = rb.reader.overlay(scene, CENTERS, mask, "unseen_disabled")
        full = expected_lut[expected]
        for key in ("global", "local", "light"):
            name, i, rgb = next(frames)
            assert (name, i) == (key, mask)
            assert rgb.dtype == np.uint8 and rgb.shape == scene.shape
            if name == "global":
                np.testing.assert_array_equal(rgb, full)
            elif name == "local":
                np.testing.assert_array_equal(rgb[:, :480], full[:, :480])
                np.testing.assert_array_equal(rgb[:, 480:], expected[:, 480:])
            else:
                # The previous faint appearance must equal light after the
                # specified translation. Check the clipped edges independently.
                shifted = np.pad(rgb, ((3, 0), (5, 0), (0, 0)), mode="edge")[:576, :960]
                prior = rb.affordance_shift.faint(scene, CENTERS, mask)
                np.testing.assert_array_equal(shifted, prior)
                np.testing.assert_array_equal(rgb[:, 480:], scene[:, 480:])
                np.testing.assert_array_equal(rgb[480:], scene[480:])
    assert next(frames, None) is None
    np.testing.assert_array_equal(scene, original)


@pytest.fixture
def sample(monkeypatch, scene):
    seeds = [10, 11, 12, 13]
    raw = b"test checkpoint"
    original_hash = hashlib.sha256()
    for _ in seeds:
        for mask in range(2):
            original_hash.update(
                rb.reader.overlay(scene, CENTERS, mask, "unseen_disabled")
            )
    prior = {
        "rgb_sha256": original_hash.hexdigest(),
        "cells": np.zeros((4, 2, 4), int).tolist(),
    }
    source = {
        "format": "openskydive.flow.reader_bank.v1",
        "targets": "ABCD",
        "mask_semantics": "fixture",
        "layout_seed": rb.reader.LAYOUT_SEED,
        "seeds": seeds,
        "windows": list("ABCD"),
        "reader_sha256": hashlib.sha256(raw).hexdigest(),
        "banks": {"unseen_disabled": prior},
    }
    files = {"base": source}
    calls = []

    def fake_path(key):
        def read_bytes():
            return raw if key == "weights" else json.dumps(files[key]).encode()

        return SimpleNamespace(read_bytes=read_bytes)

    def predict(net, rgb):
        assert net == raw and rgb.shape == (576, 960, 3)
        calls.append(hashlib.sha256(rgb).hexdigest())
        return [0.125, 0.25, 0.5, 1.0], [100, 20, 33, 539]

    monkeypatch.setattr(rb, "Path", fake_path)
    monkeypatch.setattr(rb.reader, "LAYOUTS", len(seeds))
    monkeypatch.setattr(rb.reader, "MASKS", 2)
    monkeypatch.setattr(rb.reader, "layout_seeds", lambda: seeds.copy())
    monkeypatch.setattr(rb.reader, "load_reader", lambda buffer: buffer.read())
    monkeypatch.setattr(rb.reader, "predict", predict)
    return files, calls


def test_each_frame_reclassified_and_replayed_from_predicted_cells(sample):
    files, calls = sample
    report = files["results"] = rb.build("weights", "base")
    assert report["disabled_overlay_opacity"] == {
        "global": 0.25,
        "local": 0.25,
        "light": 0.125,
    }
    assert len(calls) == 4 * 2 * 3 + 3
    assert len(set(calls)) == 2 * 3
    features = rb.load("results")
    assert set(features) == set(rb.STYLES)
    for name, mask, rgb in rb.frames(10, "A"):
        bank = report["banks"][name]
        assert np.shape(bank["scores"]) == np.shape(bank["cells"]) == (4, 2, 4)
        assert bank["changed_cells_vs_25pct"] == 32
        assert len(bank["predict_ms_p50_p95"]) == 2
        assert features[name].shape == (4, 2, 4, 3, 24, 24)
        expected = rb.affordance_bank.crop(rgb, [100, 20, 33, 539])
        np.testing.assert_array_equal(features[name][0, mask], expected)


@pytest.mark.parametrize("key", rb.STYLES)
def test_changed_image_digest_blocks_replay(sample, key):
    files, _ = sample
    report = files["results"] = rb.build("weights", "base")
    report["banks"][key]["rgb_sha256"] = "0" * 64
    with pytest.raises(ValueError, match=key + " RGB digest mismatch"):
        rb.load("results")


def test_changed_checkpoint_or_replaced_reference(sample):
    files, calls = sample
    source = files["base"]
    original = source["reader_sha256"]
    source["reader_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checkpoint"):
        rb.build("weights", "base")
    assert not calls
    source["reader_sha256"] = original
    source["banks"]["unseen_disabled"]["rgb_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="original 25%"):
        rb.build("weights", "base")
