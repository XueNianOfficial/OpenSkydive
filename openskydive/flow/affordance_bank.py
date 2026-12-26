"""Reconstruct local RGB evidence at the frozen Reader's predicted cells.

The simulator addresses frames during replay. Only the RGB frame and four
predicted cell indices enter crop(). No images or cache files are written.
"""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from ..relay import HEIGHT, STRIDE, WIDTH
from . import evidence_reader as reader

HALF = 48
SIDE = 24
COLS = WIDTH // STRIDE
CELL_COUNT = COLS * (HEIGHT // STRIDE)


def crop(rgb, cells):
    """Four 96x96 windows, edge replication, 4x4 area pooling, float32 NCHW."""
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
    result = np.empty((4, 3, SIDE, SIDE), dtype=np.float32)
    for channel, cell in enumerate(cells):
        if (
            not isinstance(cell, (int, np.integer))
            or isinstance(cell, bool)
            or not 0 <= cell < CELL_COUNT
        ):
            raise ValueError("invalid Reader cell")
        # Same row-major cell centers as relay.model.View.locate.
        row, col = divmod(int(cell), COLS)
        x = col * STRIDE + STRIDE // 2
        y = row * STRIDE + STRIDE // 2
        left, top = x - HALF, y - HALF
        right, bottom = x + HALF, y + HALF
        region = rgb[max(0, top) : bottom, max(0, left) : right]
        if left < 0 or top < 0 or right > WIDTH or bottom > HEIGHT:
            region = cv2.copyMakeBorder(
                region,
                max(0, -top),
                max(0, bottom - HEIGHT),
                max(0, -left),
                max(0, right - WIDTH),
                cv2.BORDER_REPLICATE,
            )
        pooled = cv2.resize(
            region.astype(np.float32), (SIDE, SIDE), interpolation=cv2.INTER_AREA
        )
        result[channel] = pooled.transpose(2, 0, 1)
    result /= np.float32(255)
    return result


def load(path):
    """Return condition -> [layout, frame, detection, RGB, y, x] after RGB audit."""
    record = json.loads(Path(path).read_bytes())
    return replay(record, reader.OPACITY, reader.scenes)


def replay(record, conditions, scenes):
    """Apply the same identity, shape and digest checks to a scene generator."""
    seeds, windows, banks = record["seeds"], record["windows"], record["banks"]
    if (
        record["format"] != "openskydive.flow.reader_bank.v1"
        or record["targets"] != reader.TARGETS
        or set(banks) != set(conditions)
        or not isinstance(seeds, list)
        or not isinstance(windows, list)
        or len(seeds) != reader.LAYOUTS
        or not all(type(s) is int for s in seeds)
        or len(set(seeds)) != len(seeds)
        or len(windows) != len(seeds)
        or not all(w in tuple(reader.TARGETS) for w in windows)
    ):
        raise ValueError("invalid Reader bank design")
    shape = (len(seeds), reader.MASKS, 4)
    for bank in banks.values():
        if np.shape(bank["cells"]) != shape:
            raise ValueError("unaligned Reader cells")
    cache = {key: np.empty((*shape, 3, SIDE, SIDE), dtype=np.float32) for key in banks}
    hashes = {key: hashlib.sha256() for key in banks}
    for i, (seed, window) in enumerate(zip(seeds, windows, strict=True)):
        seen = dict.fromkeys(banks, 0)
        for key, frame, rgb in scenes(seed, window):
            if (
                key not in seen
                or type(frame) is not int
                or frame != seen[key]
                or frame >= reader.MASKS
            ):
                raise ValueError("unexpected frame order")
            hashes[key].update(rgb)
            cache[key][i, frame] = crop(rgb, banks[key]["cells"][i][frame])
            seen[key] += 1
        if any(n != reader.MASKS for n in seen.values()):
            raise ValueError("missing rendered frame")
    for key, bank in banks.items():
        if hashes[key].hexdigest() != bank["rgb_sha256"]:
            raise ValueError(f"{key} RGB digest mismatch")
    return cache
