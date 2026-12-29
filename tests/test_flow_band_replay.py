"""Check archived motion decisions, matched photometry and the publication gate."""

from collections import Counter

import numpy as np
import pytest

from openskydive.flow import band_replay as replay


def test_motion_cannot_generate_missing_reference_pixels():
    # Paired positions compare exactly the same sites when the only change
    # is translation. The original full-height reference loses a bright strip.
    pre = np.zeros((576, 960, 3), np.uint8)
    pre[:40] = 255
    cell = 5 * 30 + 4
    offset = -17, -40
    current = replay.motion.translate(pre, offset)
    _, span = replay.sensor.sample(pre, cell)
    prev, now = replay.ranges(
        current, pre, cell, offset, np.array([0, span], np.float32)
    )
    assert prev[0, 1] == 255
    assert prev[-1, 1] == now[-1, 1] == 0
    assert now[-1, 1] == now[-2, 1]


def test_pair_only_alters_reference_support():
    pre = np.random.default_rng(6).integers(256, size=(576, 960, 3), dtype=np.uint8)
    cell = 8 * 30 + 2
    ref = replay.sensor.sample(pre, cell)
    for shift in replay.EXTRA:
        frame = replay.motion.translate(pre, shift)
        before, now = replay.ranges(
            frame, pre, cell, shift, np.array([0, ref[1]], np.float32)
        )
        assert np.all(before[:-1, 1] == ref[1])
        assert before[-1, 1] == now[-1, 1] == now[-2, 1]
        moved = replay.motion.add(replay.sensor.center(cell), shift)
        assert now[0, 1] == replay.sensor.sample_at(frame, *moved)[1]


def test_no_observation_means_no_head_call_or_enable():
    assert replay.predict(None, 0, None, None, None, None) == (None, None, None)
    rows = [{key: Counter() for key in replay.ARMS} for _ in range(3)]
    replay.score(rows, (None, None, None), None, 0, None, None, True)
    assert all(
        row == Counter(total=1, abstain=1) for arms in rows for row in arms.values()
    )


def test_gate_keeps_independent_controls_and_excludes_old_samples():
    fixtures = {
        k: {a: Counter(total=2048, joint=2030, unsafe=0) for a in replay.ARMS}
        for k in (*replay.ADDED, "stationary", *replay.motion.NEGATIVE)
    }
    assert not replay.gate(fixtures)["improved"]
    fixtures["move_0"]["paired"]["joint"] += 1
    assert all(replay.gate(fixtures).values())
    fixtures["stationary"]["paired"]["joint"] -= 1
    fixtures["lost"]["paired"]["enabled"] += 1
    fixtures["move_1"]["paired"]["unsafe"] += 1
    status = replay.gate(fixtures)
    assert not status["stationary"] and not status["negatives"]
    assert not status["no_extra_unsafe"] and status["improved"]
    fixtures["move_0"]["paired"]["total"] -= 1
    with pytest.raises(ValueError, match="incomplete"):
        replay.gate(fixtures)
    del fixtures["move_0"]["paired"]
    with pytest.raises(ValueError, match="arm mismatch"):
        replay.aggregate(fixtures)


def test_immutable_screen_baseline_and_unseen_phase_coverage():
    saved = replay.act.load(replay.ARCHIVE.with_name("band_replay.json.gz"))
    old = replay.act.load(replay.ARCHIVE)
    assert {dy % 8 for _, dy in replay.EXTRA} == set(range(8))
    assert set(replay.EXTRA).isdisjoint(replay.motion.SHIFTS.values())
    assert tuple(saved["arms"]) == replay.ARMS
    for name, frames in old["traces"].items():
        for row, source in zip(saved["traces"][name], frames, strict=True):
            i, mask, j, offset, bits, spans = row
            assert source[:3] == [i, mask, j]
            assert source[3]["image"] == [offset, bits[0] if bits else None]
            if offset is not None:
                assert spans[-1] == spans[-2]
    for trial in saved["runs"].values():
        assert trial["gate"] == replay.gate(trial["groups"])
        rows = replay.aggregate(trial["groups"])
        for row in rows.values():
            assert row["returned"] + row["abstain"] == row["total"] == 16384
            assert (
                row["joint"] == rows["screen"]["joint"] + row["rescued"] - row["lost"]
            )
