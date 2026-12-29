"""Regression checks for the paired jitter study and instrumented RGB summaries."""

import pytest

from openskydive.flow import probe_jitter as study
from openskydive.flow import probe_rgb


def test_repeated_service_draws_pair_both_offsets():
    delays = {k: (offset, d) for k, offset, d in study.plans(5, 47000)}
    assert len(delays) == 6 + 2 * study.REPEATS
    for n in range(study.REPEATS):
        first, d = delays[f"jitter_{n}"]
        assert first == 2000
        assert len(d) == 4 and all(2000 <= s <= 6000 for s in d)
        assert delays[f"jitter_now_{n}"] == (0, d)
    assert delays["edge"] == (2000, (4001, 4000, 4000, 4000))


def test_one_us_late_falls_back_only_for_the_first_check():
    saved = study.act.load(study.ARCHIVE.with_name("probe_jitter.json.gz"))
    rows = study.combined(saved)
    for key in ("edge", "slow", "slow_now"):
        row = rows[key]
        assert not row["first_used"] and not row["flips"]
        assert row["held"] == rows["native"]["held"] == 66
        assert row["held_correct"] == 41 and row["held_empty"] == 25
    assert rows["ask"]["first_used"] == 971
    assert rows["edge"]["retried"] == 49 and rows["native"]["retried"] == 6
    assert rows["edge"]["correct"] == 817 and rows["edge"]["empty"] == 137
    for n in range(study.REPEATS):
        assert rows[f"jitter_now_{n}"]["first_used"] == 971
        assert 0 < rows[f"jitter_{n}"]["first_used"] < 971
    del next(iter(saved["groups"].values()))["totals"]["ask"]
    with pytest.raises(ValueError, match="arm mismatch"):
        study.combined(saved)


def test_duration_check_preserves_tails_and_rejects_missing_samples():
    stats = probe_rgb.timing([2000000, 4000000, 4000001], 3)
    assert stats["over_4ms"] == 1
    assert stats["rgb_ready_to_bit_ms"]["p50"] == 4
    for values in ([0], [True], [-1], [], [1.0], [1, 2]):
        with pytest.raises(ValueError, match="incomplete"):
            probe_rgb.timing(values, 1)
