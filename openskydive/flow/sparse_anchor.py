"""One immutable RGB lattice and four target records for paired band checks.

Wire format, in order: RGB[72,120,3], then four packed records. A missing
cell uses 0xffff. A constant template denotes an unsupported anchor.
"""

from typing import NamedTuple

import numpy as np
import torch

from ..relay import HEIGHT, WIDTH
from . import band_grid as band
from . import probe_locator as locator
from . import probe_rgb as sensor

STEP = band.STEP
SHAPE = (HEIGHT // STEP, WIDTH // STEP, 3)
GRID_BYTES = SHAPE[0] * SHAPE[1] * SHAPE[2]
RECORD = np.dtype(
    [
        ("cell", "<u2"),
        ("gray", "u1", (locator.SIZE, locator.SIZE)),
        ("reference", "<f4", (12,)),
    ]
)
SIZE = GRID_BYTES + 4 * RECORD.itemsize
MISSING = 0xFFFF


def encode(pre, cells) -> bytes:
    """Copy sparse pixels and object features only. No image views survive."""
    if not isinstance(pre, np.ndarray) or pre.shape != (HEIGHT, WIDTH, 3):
        raise ValueError("expected pre-roll RGB")
    if pre.dtype != np.uint8 or len(cells) != 4:
        raise ValueError("expected RGB bytes and four cells")
    records = np.zeros(4, dtype=RECORD)
    for row, cell in zip(records, cells, strict=True):
        if cell is None:
            row["cell"] = MISSING
            continue
        if isinstance(cell, np.integer):
            cell = int(cell)
        patch, _ = sensor.sample(pre, cell)
        row["cell"] = cell
        row["reference"] = sensor.am.contrast(patch)
        anchor = locator.prepare(pre, cell)
        if anchor is not None:
            row["gray"] = anchor.gray
    return pre[::STEP, ::STEP].tobytes() + records.tobytes()


def _indices(coords, delta, limit):
    """Undo displacement after clipping, rejecting off-lattice source pixels."""
    old = coords - delta
    if np.any(old < 0) or np.any(old >= limit) or np.any(old % STEP):
        raise ValueError("invalid pre-roll lattice coordinates")
    return old // STEP


class Observation(NamedTuple):
    offset: tuple
    center: tuple
    rows: np.ndarray
    cols: np.ndarray
    prior: np.ndarray
    current: np.ndarray
    patch: np.ndarray
    reference: np.ndarray


def observe(payload, index, rgb):
    """Locate one target and return paired samples with pre-roll coordinates."""
    if not isinstance(payload, bytes) or len(payload) != SIZE:
        raise ValueError("invalid sparse payload")
    if type(index) is not int or not 0 <= index < 4:
        raise ValueError("invalid target index")
    row = np.frombuffer(payload, RECORD, count=4, offset=GRID_BYTES)[index]
    cell = int(row["cell"])
    if cell == MISSING or np.ptp(row["gray"]) == 0:
        return None
    x, y = sensor.center(cell)
    half = locator.SIZE // 2
    anchor = locator.Anchor(x - half, y - half, row["gray"])
    offset = locator.locate(anchor, rgb)
    if offset is None:
        return None
    dx, dy = offset
    ys, xs = band.grid(cell, offset, "overlap")
    rows = _indices(ys, dy, HEIGHT)
    cols = _indices(xs, dx, WIDTH)
    grid = np.frombuffer(payload, np.uint8, count=GRID_BYTES).reshape(SHAPE)
    patch, _ = sensor.sample_at(rgb, x + dx, y + dy)
    return Observation(
        offset,
        (x, y),
        rows * STEP,
        cols * STEP,
        grid[np.ix_(rows, cols)],
        band.gather(rgb, ys, xs),
        patch,
        row["reference"],
    )


@torch.inference_mode()
def predict(payload, index, rgb, heads):
    """Predict using the original ratio of matched contrast spans."""
    samples = observe(payload, index, rgb)
    if samples is None:
        return None, None, None
    prior = np.float32(sensor.scale._range(samples.prior))
    now = np.float32(sensor.scale._range(samples.current))
    reference = samples.reference, np.array([0, prior], np.float32)
    inputs = sensor.head_input((samples.patch, now), reference).unsqueeze(0)
    bits = [head(inputs).item() >= 0 for head in heads]
    return samples.offset, bits, [float(prior), float(now)]
