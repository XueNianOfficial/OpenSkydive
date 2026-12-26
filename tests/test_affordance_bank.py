"""Area-pooling and fail-closed replay checks without model weights."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from openskydive.flow import affordance_bank as ab


def frame(seed=15):
    return np.random.default_rng(seed).integers(256, size=(576, 960, 3), dtype=np.uint8)


def independent_pool(rgb, cell):
    # Explicit indexing oracle independent of the cropper's padding and resize.
    y, x = divmod(int(cell), 30)
    xx = np.clip(x * 32 + 16 + np.arange(-48, 48), 0, 959)
    yy = np.clip(y * 32 + 16 + np.arange(-48, 48), 0, 575)
    patch = rgb[yy[:, None], xx[None, :]].reshape(24, 4, 24, 4, 3)
    return (patch.mean(axis=(1, 3)) / 255).transpose(2, 0, 1)


@pytest.mark.parametrize(
    "cells",
    [[0, 29, 510, 539], np.array([31, 88, 263, 508]), (100, 100, 100, 100)],
)
def test_crop_matches_independent_area_mean_and_repeated_edges(cells):
    rgb = frame()
    before = rgb.copy()
    result = ab.crop(rgb, cells)
    expected = np.stack([independent_pool(rgb, cell) for cell in cells])
    assert result.shape == (4, 3, 24, 24)
    assert result.dtype == np.float32 and result.flags.c_contiguous
    assert 0 <= result.min() <= result.max() <= 1
    np.testing.assert_allclose(result, expected, atol=4e-8, rtol=0)
    np.testing.assert_array_equal(rgb, before)


def test_cells_are_the_only_location_signal():
    rgb = frame()
    cells = [182, 332, 271, 421]
    initial = ab.crop(rgb, cells)
    np.testing.assert_array_equal(ab.crop(rgb, cells[::-1]), initial[::-1])
    rgb[:, 800:] = 0
    np.testing.assert_array_equal(ab.crop(rgb, cells), initial)


@pytest.mark.parametrize("bad", [-1, 540, False, 1.5, float("nan")])
def test_invalid_cell_never_wraps_or_truncates(bad):
    with pytest.raises(ValueError, match="cell"):
        ab.crop(frame(), [1, 2, 3, bad])


def test_wrong_shape_or_type():
    for rgb in (frame()[:, :-1], frame().astype(np.float32)):
        with pytest.raises(ValueError, match="RGB"):
            ab.crop(rgb, [1, 2, 3, 4])
    for cells in ([1, 2, 3], [[1, 2], [3, 4]], None):
        with pytest.raises(ValueError, match="four"):
            ab.crop(frame(), cells)


@pytest.fixture
def small_bank(monkeypatch):
    monkeypatch.setattr(ab.reader, "LAYOUTS", 2)
    monkeypatch.setattr(ab.reader, "MASKS", 2)
    record = {
        "format": "openskydive.flow.reader_bank.v1",
        "targets": "ABCD",
        "seeds": [101, 104],
        "windows": ["D", "B"],
        "banks": {},
    }

    def scenes(seed, window):
        assert (seed, window) in ((101, "D"), (104, "B"))
        for n in range(2):
            for j, key in enumerate(ab.reader.OPACITY):
                yield key, n, frame(seed * 8 + n * 3 + j)

    for j, key in enumerate(ab.reader.OPACITY):
        h = hashlib.sha256()
        tables = []
        for seed in record["seeds"]:
            cells = []
            for n in range(2):
                h.update(frame(seed * 8 + n * 3 + j))
                cells.append([seed + n, j, 539 - j, 180 + 15 * n])
            tables.append(cells)
        record["banks"][key] = {"rgb_sha256": h.hexdigest(), "cells": tables}

    def fake_path(_):
        return SimpleNamespace(read_bytes=lambda: json.dumps(record).encode())

    monkeypatch.setattr(ab, "Path", fake_path)
    monkeypatch.setattr(ab.reader, "scenes", scenes)
    return record


def test_load_indexes_each_condition_layout_and_mask(small_bank):
    result = ab.load("bank.json")
    assert set(result) == {"opaque", "disabled", "unseen_disabled"}
    for i, seed in enumerate(small_bank["seeds"]):
        for j, key in enumerate(ab.reader.OPACITY):
            assert result[key].shape == (2, 2, 4, 3, 24, 24)
            assert result[key].dtype == np.float32
            for n in range(2):
                cells = small_bank["banks"][key]["cells"][i][n]
                rgb = frame(seed * 8 + n * 3 + j)
                np.testing.assert_array_equal(result[key][i, n], ab.crop(rgb, cells))


@pytest.mark.parametrize("key", ["opaque", "disabled", "unseen_disabled"])
def test_digest_mismatch_prevents_return_of_any_cache(small_bank, key):
    small_bank["banks"][key]["rgb_sha256"] = "0" * 64
    with pytest.raises(ValueError, match=key + " RGB digest mismatch"):
        ab.load("bank.json")


def test_missing_or_reordered_frames_are_rejected(small_bank, monkeypatch):
    original = ab.reader.scenes

    def short(seed, window):
        yield from list(original(seed, window))[:-1]

    monkeypatch.setattr(ab.reader, "scenes", short)
    with pytest.raises(ValueError, match="missing rendered"):
        ab.load("bank.json")

    def backwards(seed, window):
        yield from reversed(list(original(seed, window)))

    monkeypatch.setattr(ab.reader, "scenes", backwards)
    with pytest.raises(ValueError, match="frame order"):
        ab.load("bank.json")


def test_wrong_vocabulary_and_unaligned_cells(small_bank):
    small_bank["targets"] = "DCBA"
    with pytest.raises(ValueError, match="design"):
        ab.load("bank.json")
    small_bank["targets"] = "ABCD"
    small_bank["banks"]["disabled"]["cells"].pop()
    with pytest.raises(ValueError, match="unaligned"):
        ab.load("bank.json")
