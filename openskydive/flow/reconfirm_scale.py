"""Contrast ranges from the current RGB frame and frozen Reader cells only."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..relay import HEIGHT, STRIDE, WIDTH
from . import affordance_bank as bank
from . import affordance_shift as shift_bank
from . import evidence_reader as reader
from . import reconfirm_bank as extra_bank

STEP = 8
RADIUS = 128


def _range(sample):
    lo, hi = np.percentile(sample, (5, 95), method="linear")
    return hi - lo


def spans(rgb, cells):
    """Return four [whole screen, vertical band] p95-p5 spans in byte units.

    A band is [center_x - 128, center_x + 128), clipped to the image.
    Both axes sample every eighth pixel. All three channels are pooled.
    """
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.shape != (HEIGHT, WIDTH, 3)
        or rgb.dtype != np.uint8
    ):
        raise ValueError("expected full-resolution Relay RGB bytes")
    if not isinstance(cells, (list, tuple, np.ndarray)):
        cells = np.asarray(cells)
    if np.shape(cells) != (4,):
        raise ValueError("expected four predicted cells")
    result = np.empty((4, 2), dtype=np.float32)
    result[:, 0] = _range(rgb[::STEP, ::STEP])
    by_column = {}
    for i, cell in enumerate(cells):
        if (
            not isinstance(cell, (int, np.integer))
            or isinstance(cell, bool)
            or not 0 <= cell < bank.CELL_COUNT
        ):
            raise ValueError("invalid Reader cell")
        cx = (int(cell) % bank.COLS) * STRIDE + STRIDE // 2
        if cx not in by_column:
            left, right = max(0, cx - RADIUS), min(WIDTH, cx + RADIUS)
            by_column[cx] = _range(rgb[::STEP, left:right:STEP])
        result[i, 1] = by_column[cx]
    return result


def _replay(record, conditions, render):
    positions = {seed: i for i, seed in enumerate(record["seeds"])}
    shape = (reader.LAYOUTS, reader.MASKS, 4, 2)
    ranges = {name: np.empty(shape, dtype=np.float32) for name in conditions}

    def observe(seed, window):
        i = positions[seed]
        for key, index, rgb in render(seed, window):
            # The shared replay validates the frame identity and detection
            # coordinates before this generator resumes to compute the scales.
            yield key, index, rgb
            cells = record["banks"][key]["cells"][i][index]
            ranges[key][i, index] = spans(rgb, cells)

    patches = bank.replay(record, conditions, observe)
    return {name: (patches[name], ranges[name]) for name in conditions}


def load(original, shift, extra):
    """Replay all eight styles once, returning verified patch and span arrays."""
    raw = Path(original).read_bytes()
    source = json.loads(raw)
    shifted = json.loads(Path(shift).read_bytes())
    challenges = json.loads(Path(extra).read_bytes())
    digest = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    for record in (source, shifted, challenges):
        shift_bank.check_layout(record)
    for record in (shifted, challenges):
        if (
            record["reader_sha256"] != source["reader_sha256"]
            or record["source_bank_sha256"] != digest
        ):
            raise ValueError("different source bank or checkpoint")
    if (
        shifted["disabled_overlay_opacity"] != shift_bank.OPACITY
        or challenges["disabled_overlay_opacity"] != extra_bank.OPACITY
        or challenges["transforms"] != extra_bank.TRANSFORMS
    ):
        raise ValueError("unexpected appearance controls")
    return {
        **_replay(source, reader.OPACITY, reader.scenes),
        **_replay(shifted, shift_bank.OPACITY, shift_bank.scenes),
        **_replay(challenges, extra_bank.STYLES, extra_bank.frames),
    }
