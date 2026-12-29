"""Relative translation cannot substitute for identity or visibility."""

import json
from collections import Counter

import numpy as np
import pytest

from openskydive.flow import probe_motion as task


def test_frozen_offsets_identity_and_loss():
    saved = task.act.load(task.ARCHIVE.with_name("probe_motion.json.gz"))
    for key, traces in saved["traces"].items():
        if key in task.NEGATIVE:
            assert all(row[-1]["image"] == [None, None] for row in traces)
            continue
        for _, _, _, predictions in traces:
            assert predictions["image"] == predictions["oracle"]
            assert tuple(predictions["image"][0]) == task.SHIFTS[key]
    for seed, expected in (("5191", 8104), ("5192", 8120), ("5193", 7952)):
        result = saved["runs"][seed]
        assert result["gate"] == {
            "joint": seed == "5192",
            "stationary": True,
            "negatives": True,
        }
        groups = result["groups"]
        for key in task.NEGATIVE:
            row = groups[key]["image"]
            assert row["abstain"] == row["total"] == (128 if key == "lost" else 2048)
        regular = [g["image"] for k, g in groups.items() if k not in task.NEGATIVE]
        assert sum(row["identity"] for row in regular) == 8192
        assert sum(row["unsafe"] for row in regular) == 0
        assert sum(row["joint"] for row in regular) == expected


def test_diagonal_errors_have_unchanged_patches_but_changed_bands():
    # Post hoc diagnostic. Use only the recorded estimates to sample translated RGB.
    saved = task.act.load(task.ARCHIVE.with_name("probe_motion.json.gz"))
    rows = iter(saved["traces"]["diagonal"])
    record = json.loads(task.single.af.ORIGINAL.read_bytes())
    errors = [0, 0, 0]
    for i, pair in enumerate(zip(record["seeds"], record["windows"], strict=True)):
        cells = record["banks"]["opaque"]["cells"][i][-1]
        for style, mask, frame in task.single.reconfirm_bank.frames(*pair):
            if style != "local":
                continue
            moved = task.translate(frame, task.SHIFTS["diagonal"])
            for j, cell in enumerate(cells):
                ri, rm, rj, decisions = next(rows)
                assert (ri, rm, rj) == (i, mask, j)
                offset, bits = decisions["image"]
                old, before = task.single.sample(frame, cell)
                point = task.add(task.single.center(cell), offset)
                new, after = task.single.sample_at(moved, *point)
                np.testing.assert_array_equal(old, new)
                for s, bit in enumerate(bits):
                    if bool(mask & (1 << j)) != bit:
                        assert before != after and not bit
                        errors[s] += 1
    assert next(rows, None) is None and errors == [88, 72, 240]


@pytest.mark.parametrize("dx,dy", [(32, 0), (-32, 0), (21, -17), (0, 0), (96, 0)])
def test_motion_has_no_wrapping_and_preserves_xy_order(dx, dy):
    image = np.zeros((576, 960, 3), dtype=np.uint8)
    image[210, 190] = 255
    image[210, 940 if dx >= 0 else 4] = 255
    result = task.translate(image, (dx, dy))
    assert result[210 + dy, 190 + dx].tolist() == [255] * 3
    assert np.count_nonzero(result) == (6 if dx == dy == 0 else 3)
    assert np.ptp(task.translate(image, None)) == 0


@pytest.mark.parametrize(
    "offset, center, enabled, joint, unsafe",
    [
        (None, (300, 300), None, 0, 0),
        ((4, -4), (300, 300), True, 1, 0),
        ((4, 5), (300, 300), True, 0, 0),
        ((0, 0), (336, 264), True, 1, 0),
        ((0, 0), (337, 300), True, 0, 1),
        ((0, 0), (300, 300), False, 0, 0),
    ],
)
def test_position_identity_and_bit_all_required(offset, center, enabled, joint, unsafe):
    row = Counter()
    task.score(row, offset, enabled, (0, 0), center, (300, 300), True, False)
    assert row["joint"] == joint and row["unsafe"] == unsafe
    assert row["returned"] + row["abstain"] == row["total"] == 1


def test_loss_is_not_a_disabled_tile():
    counts = Counter()
    task.score(counts, None, None, (0, 0), (1, 1), (1, 1), False, False)
    assert counts == Counter(total=1, abstain=1)
    task.score(counts, (0, 0), False, None, (1, 1), None, None, True)
    assert counts["returned"] == 1 and counts["bit"] == counts["joint"] == 0


def test_registration_requires_no_unsafe_enables_and_no_regression():
    rows = {
        "stationary": {"fixed": {"joint": 50}, "image": {"joint": 50, "total": 50}},
        "moving": {"image": {"joint": 49, "total": 50}},
        "lost": {"image": {"abstain": 5}},
        "far": {"image": {"enabled": 0}},
    }
    assert all(task.gate(rows).values())
    rows["far"]["image"]["enabled"] = 1
    assert not task.gate(rows)["negatives"]
    rows["stationary"]["image"]["joint"] -= 1
    assert not task.gate(rows)["stationary"]
    assert not task.gate(rows)["joint"]


def test_noncell_displacement_samples_pixel_center_and_band():
    image = np.random.default_rng(199).integers(256, size=(576, 960, 3), dtype=np.uint8)
    cell = 7 * 30 + 12
    shifted = task.translate(image, (21, -17))
    cx, cy = task.single.center(cell)
    patch, band = task.single.sample_at(shifted, cx + 21, cy - 17)
    np.testing.assert_array_equal(patch, task.single.sample(image, cell)[0])
    current = shifted[::8, cx + 21 - 128 : cx + 21 + 128 : 8]
    a, b = np.percentile(current, (5, 95))
    assert band == np.float32(b - a)
    for pos in ((960, 20), (-1, 12), (10, 576), (9.5, 3)):
        with pytest.raises(ValueError, match="pixel"):
            task.single.sample_at(shifted, *pos)
