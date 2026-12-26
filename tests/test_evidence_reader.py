"""No local model, desktop, GPU or Windows font is needed for these tests."""

import hashlib
import io
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openskydive.flow import evidence_reader as er
from openskydive.relay import CLASSES, desk
from openskydive.relay.model import shrink


@pytest.fixture
def without_text(monkeypatch):
    # Keep genuine Relay geometry, glyphs, distractor cards and layout RNG.
    # Bypass the Windows font requirement without poisoning the wallpaper cache.
    monkeypatch.setattr(desk, "wallpaper", desk.wallpaper.__wrapped__)
    monkeypatch.setattr(desk, "font", lambda *_: None)
    monkeypatch.setattr(desk.ImageDraw.ImageDraw, "text", lambda *a, **kw: None)


def test_seeds_match_actual_relay_inventory_and_nonoverlapping_tiles(without_text):
    seeds = er.layout_seeds()
    assert seeds == er.layout_seeds()
    assert len(seeds) == len(set(seeds)) == 32
    for seed in seeds:
        scene = replace(desk.sample(seed), page=0, flipped=False)
        rgb, hit, _ = desk.render(scene)
        assert set("ABCD").issubset(hit)
        occupied = np.zeros(rgb.shape[:2], bool)
        for x, y in hit.values():
            tile = occupied[y - 38 : y + 39, x - 38 : x + 39]
            assert tile.shape == (77, 77) and not tile.any()
            tile[:] = True
        assert not occupied[:, er.WIDTH // 2 :].any()


def test_overlay_changes_only_disabled_buttons_and_keeps_the_window(without_text):
    seed = er.layout_seeds()[0]
    scene = replace(desk.sample(seed), window="A", page=0, flipped=False)
    rgb, hit, _ = desk.render(scene)
    expected = [(k, m) for m in range(16) for k in er.OPACITY]
    for (key, mask, frame), index in zip(er.scenes(seed, "A"), expected, strict=True):
        assert (key, mask) == index
        assert frame.shape == rgb.shape and frame.dtype == np.uint8
        alpha = {"opaque": 1, "disabled": 0.5, "unseen_disabled": 0.25}[key]
        result = rgb.copy()
        for bit, goal in enumerate("ABCD"):
            if mask & (1 << bit):
                continue
            x, y = hit[goal]
            tile = result[y - 38 : y + 39, x - 38 : x + 39]
            tile[:] = np.floor((1 - alpha) * tile + alpha * er.BACKDROP + 0.5)
        np.testing.assert_array_equal(frame, result)


def test_predict_only_passes_full_field_rgb_and_pools_launcher_probabilities():
    rgb = np.random.default_rng(414).integers(
        0, 256, size=(er.HEIGHT, er.WIDTH, 3), dtype=np.uint8
    )
    logits = torch.zeros(1, CLASSES, 18, 30)
    for i in range(4):
        logits[0, i + 1, i, 29 - i] = 5 + i
    logits[0, 14, 17, 29] = 100  # Current A window, not a launcher.

    def reader(batch):
        assert torch.is_inference_mode_enabled()
        assert batch.device.type == "cpu" and batch.dtype == torch.uint8
        np.testing.assert_array_equal(batch.numpy(), shrink(rgb)[None])
        return logits

    scores, cells = er.predict(reader, rgb)
    assert cells == [29, 58, 87, 116]
    expected = 1 / (1 + (CLASSES - 1) * np.exp(-np.arange(5, 9)))
    np.testing.assert_allclose(scores, expected, rtol=1e-5)


def test_bank_shape_checkpoint_binding_and_equal_enabled_masks(monkeypatch):
    # Use bytes in memory, without fixtures requiring pre-existing weights.
    raw = b"test checkpoint"
    monkeypatch.setattr(er, "Path", lambda _: SimpleNamespace(read_bytes=lambda: raw))
    monkeypatch.setattr(er, "layout_seeds", lambda: [123])

    def fake_scenes(seed, window):
        assert seed == 123 and window == "A"
        for mask in range(16):
            for key in er.OPACITY:
                yield key, mask, np.array([mask], dtype=np.uint8)

    def fake_load(buffer):
        assert isinstance(buffer, io.BytesIO) and buffer.read() == raw
        return object()

    def fake_predict(reader, rgb):
        values = [float(bool(int(rgb[0]) & (1 << i))) for i in range(4)]
        return values, [0] * 4

    monkeypatch.setattr(er, "scenes", fake_scenes)
    monkeypatch.setattr(er, "load_reader", fake_load)
    monkeypatch.setattr(er, "predict", fake_predict)
    report = er.build("not-loaded.pt")
    json.dumps(report, allow_nan=False)
    assert report["reader_sha256"] == hashlib.sha256(raw).hexdigest()
    assert report["disabled_overlay_opacity"] == {
        "opaque": 1,
        "disabled": 0.5,
        "unseen_disabled": 0.25,
    }
    for bank in report["banks"].values():
        assert np.shape(bank["scores"]) == np.shape(bank["cells"]) == (1, 16, 4)
        assert bank["diagnostics"]["exact_masks"] == 16


def test_window_names_are_scored_as_negatives_when_buttons_are_disabled():
    scores = np.zeros((1, 16, 4))
    scores[0, 0, 0] = 0.5
    data = er.diagnostics(scores, ["A"])
    assert data["same_window_unavailable"] == 8
    assert data["same_window_false_positive"] == data["false_positive"] == 1
    assert data["false_negative"] == 32
    scores[0, 1, 1] = float("nan")
    with pytest.raises(ValueError, match="score bank"):
        er.diagnostics(scores, ["A"])
