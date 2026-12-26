"""Packed history checks on byte arrays with no checkpoint or simulator."""

import struct
import weakref

import cv2
import numpy as np
import pytest
import torch

from openskydive.flow import sparse_anchor as memory

CELLS = [31, 118, 315, 508]


def pixels():
    return np.random.default_rng(685).integers(256, size=(576, 960, 3), dtype=np.uint8)


def test_wire_layout_and_lifetime():
    pre = pixels()
    ref = weakref.ref(pre)
    data = memory.encode(pre, CELLS)
    assert type(data) is bytes and len(data) == 42504
    assert data[:25920] == pre[::8, ::8].tobytes()
    for i, cell in enumerate(CELLS):
        start = 25920 + 4146 * i
        assert struct.unpack_from("<H", data, start) == (cell,)
        x, y = 32 * (cell % 30) + 16, 32 * (cell // 30) + 16
        tile = pre[y - 32 : y + 32, x - 32 : x + 32]
        assert (
            data[start + 2 : start + 4098]
            == cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY).tobytes()
        )
        patch, _ = memory.sensor.sample(pre, cell)
        np.testing.assert_array_equal(
            struct.unpack_from("<12f", data, start + 4098),
            memory.sensor.am.contrast(patch),
        )
    del tile, pre
    assert ref() is None


@pytest.mark.parametrize(
    "index,dx,dy", [(0, 13, 11), (1, -17, 23), (2, 0, 0), (3, -35, -20)]
)
def test_paired_positions_and_head_input(index, dx, dy):
    pre = pixels()
    data = memory.encode(pre, CELLS)
    rgb = np.roll(pre, (dy, dx), axis=(0, 1)) // 2 + 45
    seen = []

    def positive(x):
        seen.append(x.numpy())
        return torch.tensor([[0.0]])

    def negative(x):
        return torch.tensor([[-1.0]])

    offset, bits, spans = memory.predict(data, index, rgb, [negative, positive])
    assert offset == (dx, dy)
    assert bits == [False, True] and all(type(b) is bool for b in bits)
    assert all(type(span) is float for span in spans)
    # Enumerate old sites first, independently of the current-grid implementation.
    cell = CELLS[index]
    x, y = memory.sensor.center(cell)
    rows = [r for r in range(0, 576, 8) if 0 <= r + dy < 576]
    cols = [c for c in range(0, 960, 8) if x - 128 <= c < x + 128 and 0 <= c + dx < 960]
    prior = pre[np.ix_(rows, cols)]
    current = rgb[np.ix_(np.array(rows) + dy, np.array(cols) + dx)]
    expected = [
        np.float32(np.diff(np.percentile(a, [5, 95]))[0]) for a in (prior, current)
    ]
    assert spans == expected
    patch, _ = memory.sensor.sample(pre, cell)
    now, _ = memory.sensor.sample_at(rgb, x + dx, y + dy)
    features = memory.sensor.reconfirm.features(
        memory.sensor.am.contrast(patch),
        memory.sensor.am.contrast(now),
        np.array([0, expected[0]], np.float32),
        np.array([0, expected[1]], np.float32),
        "band",
    )
    np.testing.assert_array_equal(seen[0], features[None])


def test_missing_cell_missing_support_and_lost_target_abstain():
    pre = pixels()
    pre[208:272, 368:432] = 100
    data = memory.encode(pre, [None, 0, 222, 315])
    for i in range(4):
        current = pre if i < 3 else np.zeros_like(pre)
        assert memory.predict(data, i, current, [None]) == (None, None, None)


def test_reject_invalid_wire_index_and_unaligned_history():
    pre = pixels()
    data = memory.encode(pre, CELLS)
    for invalid in (data[:-1], data + b"x"):
        with pytest.raises(ValueError, match="payload"):
            memory.predict(invalid, 0, pre, [])
    for bad in (-1, 4, True):
        with pytest.raises(ValueError, match="index"):
            memory.predict(data, bad, pre, [])
    with pytest.raises(ValueError, match="four cells"):
        memory.encode(pre, CELLS[:3])
    for old in (-8, 7, 576):
        with pytest.raises(ValueError, match="lattice"):
            memory._indices(np.array([old + 3]), 3, 576)
