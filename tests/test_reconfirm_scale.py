"""Independent sampling and source integrity checks for reconfirm_scale."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from openskydive.flow import reconfirm_scale as rs


def test_global_and_clipped_bands_pool_channels_in_byte_units():
    rgb = np.random.default_rng(729).integers(256, size=(576, 960, 3), dtype=np.uint8)
    # Vary the distribution across columns and channels.
    rgb[:, :250, 0] = 0
    rgb[:, 400:800] //= 4
    rgb[:, 810:] //= 2
    cells = [0, 14, 29, 539]
    result = rs.spans(rgb, cells)
    assert result.shape == (4, 2) and result.dtype == np.float32
    y, x = np.mgrid[:576:8, :960:8]
    samples = rgb[y, x]
    global_span = np.diff(np.quantile(samples.ravel(), [0.05, 0.95]))[0]
    for i, center in enumerate([16, 464, 944, 944]):
        values = samples[(center - 128 <= x) & (x < center + 128)]
        local_span = np.diff(np.quantile(values.ravel(), [0.05, 0.95]))[0]
        np.testing.assert_allclose(result[i], (global_span, local_span))
    assert result[0, 1] != result[2, 1]
    np.testing.assert_array_equal(result[2], result[3])


def test_zero_span_and_ignored_off_grid_pixels():
    rgb = np.full((576, 960, 3), 173, dtype=np.uint8)
    rgb[1::8] = 255
    rgb[:, 1::8] = 0
    assert not rs.spans(rgb, [0, 1, 2, 3]).any()
    rgb[::8, ::8, 0] = 10
    assert np.all(rs.spans(rgb, [0, 1, 2, 3]) == 163)


def test_linear_interpolation_across_a_quantile_boundary():
    rgb = np.full((576, 960, 3), 100, dtype=np.uint8)
    # Exactly 5% zero, low rank 1295.95 out of 25,920 samples.
    rgb[::8, :48:8] = 0
    result = rs.spans(rgb, [0, 1, 2, 29])
    np.testing.assert_allclose(result[:, 0], 5)
    assert result[0, 1] == 100 and result[3, 1] == 0


@pytest.mark.parametrize(
    "cells", [[1, 2, 3], [0, 1, 2, -1], [0, 1, 2, 540], [0, 1, 2, True]]
)
def test_invalid_center_rejected(cells):
    with pytest.raises(ValueError, match="cell"):
        rs.spans(np.zeros((576, 960, 3), np.uint8), cells)


@pytest.fixture
def banks(monkeypatch):
    seeds = [11, 12, 13, 14]
    monkeypatch.setattr(rs.reader, "LAYOUTS", 4)
    monkeypatch.setattr(rs.reader, "MASKS", 1)
    monkeypatch.setattr(rs.reader, "layout_seeds", lambda: seeds.copy())
    files = {}
    expected = {}
    for path, module, attr in (
        ("original", rs.reader, "scenes"),
        ("shift", rs.shift_bank, "scenes"),
        ("extra", rs.extra_bank, "frames"),
    ):
        names = tuple(module.OPACITY)

        def render(seed, window, names=names):
            for n, key in enumerate(names):
                rgb = np.zeros((576, 960, 3), dtype=np.uint8)
                rgb[:, :300, 1] = seed * 10 + n
                yield key, 0, rgb

        monkeypatch.setattr(module, attr, render)
        record = {
            "format": "openskydive.flow.reader_bank.v1",
            "targets": "ABCD",
            "seeds": seeds,
            "layout_seed": rs.reader.LAYOUT_SEED,
            "windows": list("ABCD"),
            "reader_sha256": "a" * 64,
            "disabled_overlay_opacity": module.OPACITY,
            "transforms": rs.extra_bank.TRANSFORMS,
            "banks": {},
        }
        if path != "original":
            record["source_bank_sha256"] = hashlib.sha256(files["original"]).hexdigest()
        for key in names:
            digest = hashlib.sha256()
            cells = []
            for i, seed in enumerate(seeds):
                rgb = next(a for k, _, a in render(seed, "A") if k == key)
                digest.update(rgb)
                centers = [1, 4, 21, 27] if i % 2 else [29, 28, 1, 2]
                cells.append([centers])
                expected[key, i] = rs.bank.crop(rgb, centers), rs.spans(rgb, centers)
            record["banks"][key] = {"rgb_sha256": digest.hexdigest(), "cells": cells}
        files[path] = json.dumps(record).encode()

    monkeypatch.setattr(
        rs, "Path", lambda name: SimpleNamespace(read_bytes=lambda: files[name])
    )
    return files, expected


def test_load_aligns_eight_verified_banks(banks):
    _, expected = banks
    data = rs.load("original", "shift", "extra")
    assert len(data) == 8
    for (key, i), (patch, span) in expected.items():
        np.testing.assert_array_equal(data[key][0][i, 0], patch)
        np.testing.assert_array_equal(data[key][1][i, 0], span)


@pytest.mark.parametrize("field", ["source_bank_sha256", "reader_sha256", "rgb_sha256"])
def test_reject_inconsistent_sources(banks, field):
    files, _ = banks
    data = json.loads(files["extra"])
    target = data["banks"]["local"] if field == "rgb_sha256" else data
    target[field] = "0" * 64
    files["extra"] = json.dumps(data).encode()
    with pytest.raises(ValueError, match="digest|checkpoint"):
        rs.load("original", "shift", "extra")
