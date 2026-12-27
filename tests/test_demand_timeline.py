"""Boundary-only examples. No page archive, model, or real capture."""

from decimal import Decimal

import pytest

from openskydive.demand import timeline as t


def call(start, end, after=0, minimum=0):
    return {"start": start, "end": end, "after": after, "min_seq": minimum}


def test_strict_pending_and_inclusive_source_boundary():
    reads = [call(2, 4), call(4, 9, 4, 4)]
    active, _, boundary = t.calls(reads, [])
    tags, ties = t.mark(
        [t.ns(i) for i in range(9)],
        [t.ns(i + 1) for i in range(9)],
        active,
        boundary,
        t.ns(8),
    )
    assert tags["V"] == {5: 1, 6: 1, 7: 1}
    assert tags["G"] == {3: 0, **tags["V"]}
    assert ties == {
        2: [("start", 0)],
        4: [("end", 0), ("start", 1)],
        9: [("end", 1)],
    }


def test_active_get_can_still_have_an_ineligible_source():
    items, _, boundary = t.calls([call(3, 10, 3, 2)], [])
    tags, _ = t.mark(
        [0, t.ns(4), t.ns(6)], [t.ns(4), t.ns(6), t.ns(7)], items, boundary, t.ns(10)
    )
    assert tags["V"] == tags["G"] == {3: 0}
    items, _, boundary = t.calls([call(3, 10, 3)], [])
    tags, _ = t.mark(
        [0, t.ns(4), t.ns(6)], [t.ns(4), t.ns(6), t.ns(7)], items, boundary, t.ns(10)
    )
    assert tags == {"V": {}, "G": {2: 0, 3: 0}}


def test_reject_overlapping_calls_and_overlapping_captures():
    with pytest.raises(ValueError, match="overlapping"):
        t.calls([call(1, 4), call(3, 6)], [])
    with pytest.raises(ValueError, match="serial"):
        t.capture_times(
            [{"seq": 1, "start": 0, "end": 2}, {"seq": 2, "start": 1, "end": 3}]
        )


def test_rejection_keeps_the_original_pending_get():
    rejected = {**call(2, 5, 2, 5), "seq": 6, "source": 5}
    items, blocked, _ = t.calls([call(2, 7, 2, 5)], [rejected])
    assert len(items) == 1 and blocked == [(t.ns(5), 0, 6)]
    for key, value in (("after", 1), ("min_seq", 4), ("end", 7), ("start", 3)):
        with pytest.raises(ValueError):
            t.calls([call(2, 7, 2, 5)], [{**rejected, key: value}])


def test_overlapping_intervals_and_tied_ends():
    breaks = t.events(
        [t.Call(t.ns(12), t.ns(14), t.ns(12), 0)],
        [(t.ns(12), 0, 2)],
        [],
        t.ns(20),
    )
    table = t.intervals(
        {1: 0, 2: 0, 4: 1},
        [0, t.ns(4), t.ns(6), t.ns(12)],
        [t.ns(4), t.ns(6), t.ns(7), t.ns(13)],
        breaks,
        8,
    )
    assert table["marks"][1]["causes"] == [("get", 0), ("reject", 0), ("cap", 8)]
    assert table["marks"][2]["causes"] == [("get", 0), ("reject", 0)]
    assert table["covered_by"] == {2: [1], 3: [1, 2]}
    assert table["marks"][4]["covered"] == []
    assert table["marks"][4]["has_next"] is False
    assert table["union_ns"] == t.ns(15)


def test_zero_duration_on_same_clock_break():
    bp = t.events([], [], [{"issue": 1, "sent": 1}], t.ns(3))
    w = t.intervals({1: 0}, [0, t.ns(1)], [t.ns(1), t.ns(2)], bp, 12)
    assert w["marks"][1]["causes"] == [("issue", 0), ("sent", 0)]
    assert w["union_ns"] == 0 and not w["covered_by"]


@pytest.mark.parametrize("x", [True, -1, Decimal("1e-7"), float("nan"), "123"])
def test_invalid_time(x):
    with pytest.raises(ValueError):
        t.ns(x)


def test_exact_time():
    assert t.ns(Decimal("123456.000001")) == 123456000001
