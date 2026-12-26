"""Check single-object RGB sampling against the archived four-cell path."""

import numpy as np
import pytest
import torch

from openskydive.flow import probe_rgb as probe


@pytest.fixture(scope="module")
def screen():
    return np.random.default_rng(85457).integers(
        256, size=(576, 960, 3), dtype=np.uint8
    )


@pytest.mark.parametrize("cells", [[0, 29, 510, 539], [31, 110, 290, 508]])
def test_one_patch_and_sparse_band_are_identical_to_full_path(screen, cells):
    patches = probe.bank.crop(screen, cells)
    spans = probe.scale.spans(screen, cells)
    for j, cell in enumerate(cells):
        patch, band = probe.sample(screen, cell)
        assert patch.dtype == np.float32 and band.dtype == np.float32
        np.testing.assert_array_equal(patch, patches[j])
        assert band == spans[j, 1]


@pytest.mark.parametrize("uniform", [False, True])
def test_one_object_supplies_the_same_paired_head_input(screen, uniform):
    cells = [0, 120, 267, 539]
    previous = screen // 3
    current = np.full_like(screen, 151) if uniform else screen
    ref = probe.am.contrast(probe.bank.crop(previous, cells))
    before = probe.scale.spans(previous, cells)
    expected = probe.reconfirm.features(
        ref,
        probe.am.contrast(probe.bank.crop(current, cells)),
        before,
        probe.scale.spans(current, cells),
        "band",
    )
    seen = []

    def head(x):
        seen.append(x.numpy())
        return torch.tensor(0.0)

    for j, cell in enumerate(cells):
        assert probe.read_bit(current, cell, (ref[j], before[j]), head)
    np.testing.assert_array_equal(np.stack(seen), expected)


def test_displacement_is_one_column_in_the_same_row():
    for cell in range(probe.bank.CELL_COUNT):
        other = probe.shifted(cell)
        assert abs(other - cell) == 1
        assert other // probe.bank.COLS == cell // probe.bank.COLS


@pytest.mark.parametrize("cell", [-1, 540, 0.5, True])
def test_invalid_reference_cell_is_rejected(screen, cell):
    with pytest.raises(ValueError, match="cell"):
        probe.sample(screen, cell)
