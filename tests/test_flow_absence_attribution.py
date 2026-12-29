"""Synthetic timing boundaries and frozen direct-arm accounting."""

from collections import Counter

import pytest

from openskydive.flow import absence_attribution as audit
from openskydive.flow.continuous_scene import Scene


def test_freshest_source_wins_even_on_ties_and_reordered_copies():
    trace = [(2, 4), (5, 8), (4, 8), (5, 9), (1, 10), (6, 11)]
    assert audit.latest(trace, 3) is None
    assert audit.latest(trace, 7) == (2, 4)
    assert audit.latest(trace, 10) == (5, 8)
    assert audit.latest(trace, 11) == (6, 11)


@pytest.mark.parametrize(
    "gone,extra,kind",
    [
        (8000, [(8000, 8000)], "veto_empty"),
        (8000, [(8000, 8001)], "late"),
        (7999.5, [(8000, 3000000)], "late"),
        (8000, [(7999, 8001), (8001, 8001)], "unsampled"),
        (8000.1, [(8001, 8001)], "tail"),
        (10000, [], "tail"),
    ],
)
def test_disappearance_cutoff_and_dispatch_boundaries(gone, extra, kind):
    world = Scene((0, gone), (1, 0), ())
    track = [(1000, 2000), *extra]
    assert audit.classify(world, 1, 1000, 10000, track) == (kind, False)


def test_veto_precedes_a_later_disappearance_and_survives_same_value_redraw():
    world = Scene((0, 9000, 9300), (1, 0, 0), ((2000, 4200),))
    assert audit.onset(world, 1, 1000, 10000) == 9000
    track = [(1000, 2000), (2400, 6500)]
    assert audit.classify(world, 1, 1000, 10000, track) == ("veto_empty", True)
    track.append((4200, 7900))
    assert audit.classify(world, 1, 1000, 10000, track) == ("tail", False)


def test_blackout_conceals_underlying_transitions():
    world = Scene((0, 6000, 7000, 8000), (2, 0, 2, 0), ((4000, 8000),))
    assert audit.onset(world, 2, 1000, 10000) == 4000
    with pytest.raises(ValueError, match="visible proposal"):
        audit.onset(world, 2, 4000, 10000)
    with pytest.raises(ValueError, match="empty dispatch"):
        audit.onset(world, 2, 1000, 3000)


def test_frozen_direct_issues_are_counted_once():
    report = audit.run()
    assert set(report) == {
        f"{mean}/{clock}"
        for mean in (12000, 48000, 192000)
        for clock in ("one", "four")
    }
    total = Counter()
    for row in report.values():
        assert sum(row[k] for k in audit.KINDS) == row["empty"]
        assert row["veto_reappeared"] <= row["veto_empty"] <= row["covered_empty"]
        assert row["covered_empty"] <= row["empty"]
        total.update(row)
    assert total["empty"] == 157 and total["correct"] == 785
    assert total["covered"] == 650 and total["cancel"] == 17
    assert total["veto_correct"] == 24 and total["veto_empty"] == 28
    assert total["covered_empty"] == 120 and total["veto_reappeared"] == 11
    assert (total["late"], total["unsampled"], total["tail"]) == (86, 26, 17)
