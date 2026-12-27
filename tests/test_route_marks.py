"""Synthetic host stamps only; no published archive is opened by these tests."""

from copy import deepcopy
from dataclasses import fields

import pytest

from openskydive.routing import inputs, join, lookup
from openskydive.routing.marker import (
    Close,
    Enter,
    Leave,
    Mark,
    Probe,
    Real,
    ordered,
    scan,
)


def observations(calls, published=6, end=20):
    probes = [
        Probe(4, "T", 1, 2),
        Probe(5, "E", 1, 2),
        Probe(10, "T", 2, 7),
        Probe(11, "E", 2, 7),
    ]
    real = [Real(published, 1, 2)] if published is not None else []
    return scan(ordered(calls, real, probes, end))


@pytest.mark.parametrize(
    "calls,category",
    [
        ([], "idle"),
        ([(12, 15, 0, 1)], "idle"),
        ([(3, 10, 0, 1)], "idle"),
        ([(8, 15, 0, 0)], "read"),
        ([(8, 15, 7, 0)], "read"),
        ([(8, 15, 8, 0)], "early"),
        ([(8, 15, 1, 2)], "early"),
        ([(8, 15, 8, 1)], "early"),
        ([(8, 15, 3, 1)], "check"),
        ([(8, 15, 7, 1)], "check"),
        ([(8, 15, 2, 1)], "risk"),
        ([(8, 15, 0, 1)], "risk"),
        ([(11, 15, 2, 1)], "tie"),
        ([(8, 11, 2, 1)], "tie"),
        ([(11, 11, 2, 1)], "tie"),
        ([(5, 11, 2, 1), (11, 15, 2, 1)], "tie"),
    ],
)
def test_entry_class(calls, category):
    mark = observations(calls)["E"][2]
    assert mark.category == category
    assert mark.selected("risk") == (category == "risk")
    assert mark.selected("all") == (category in ("check", "risk"))


@pytest.mark.parametrize(
    "published,t,e",
    [
        (None, "check", "check"),
        (9, "risk", "risk"),
        (10, "tie", "risk"),
        (11, "check", "tie"),
        (12, "check", "check"),
    ],
)
def test_only_preceding_real_publication_counts(published, t, e):
    result = observations([(8, 15, 2, 1)], published)
    assert result["T"][2].category == t
    assert result["E"][2].category == e
    assert result["E"][2].prior == (1 if published and published < 11 else None)


@pytest.mark.parametrize("close", [9, 10, 11])
def test_closing_wins_over_ties_and_captures_can_finish_after_close(close):
    result = observations([(7, close, 0, 1)], end=close)
    assert result["E"][2].category == "closed"
    assert result["T"][2].category == ("risk" if close == 11 else "closed")


def test_only_the_current_call_is_eligible():
    got = observations([(7, 8, 0, 0), (9, 14, 2, 1)])
    assert got["T"][2] == Mark(10, "risk", 1, 1)
    assert got["E"][2] == Mark(11, "risk", 1, 1)
    assert join.outcome(got["E"][2], "risk", 0) == "different_call"
    assert join.outcome(got["E"][2], "risk", 1) == "hit"
    assert join.outcome(None, "all", 1) == "no_entry"
    with pytest.raises(ValueError):
        got["E"][2].selected("guess")


def test_newer_real_source_resolves_sequence_risk():
    probes = [Probe(3 * i, "T", i, 3 * i - 1) for i in range(1, 4)]
    real = [Real(4, 1, 2), Real(7, 2, 5)]
    marks = scan(ordered([(5, 10, 2, 1)], real, probes, 11))["T"]
    assert marks[2] == Mark(6, "risk", 0, 1)
    assert marks[3] == Mark(9, "check", 0, 2)


def test_no_outcomes_or_future_fields_on_decision_events():
    for cls, keys in (
        (Enter, "at call after minimum"),
        (Leave, "at call"),
        (Probe, "at stage seq start"),
        (Real, "at seq start"),
        (Close, "at"),
    ):
        assert [f.name for f in fields(cls)] == keys.split()


@pytest.mark.parametrize(
    "events",
    [
        [],
        [Close(0)],
        [Probe(2, "T", 1, 1)],
        [Probe(2, "T", 1, 1), Close(3), Close(4)],
        [Probe(3, "T", 1, 2), Close(2)],
        [Probe(1, "T", True, 0), Close(3)],
        [Probe(1, "T", 1, False), Close(3)],
        [Probe(1, "T", 1, 2), Close(3)],
        [Probe(1, "T", 1, 0), Close(True)],
        [Probe(1, "T", 2, 0), Close(3)],
        [Probe(1, "T", 1, 0), Probe(2, "T", 1, 1), Close(3)],
        [Probe(1, "T", 1, 0), Probe(2, "T", 2, 0), Close(3)],
        [Probe(1, "T", 1, 0), Probe(2, "E", 1, 1), Close(3)],
        [Probe(1, "T", 1, 0), Probe(2, "P", 1, 0), Close(3)],
        [Probe(1, "T", 1, 0), Real(2, 2, 2), Close(3)],
        [Probe(1, "T", 1, 0), Real(1, 1, 0), Real(2, 1, 0), Close(3)],
        [Probe(1, "T", 1, 0), Close(2), Real(3, 1, 0)],
        [Probe(1, "T", 1, 0), Enter(2, 0, 1, 0), Close(3)],
        [Probe(1, "T", 1, 0), Leave(2, 0), Close(3)],
    ],
)
def test_malformed_stream_fails_closed(events):
    with pytest.raises(ValueError):
        scan(events)


@pytest.mark.parametrize(
    "calls",
    [
        [(1, 5, 2, 0)],
        [(8, 7, 0, 1)],
        [(6, 8, 0, 1), (7, 9, 0, 1)],
        [(6, 8, 0, 1), (3, 5, 0, 1)],
        [(0, 1, 0, -1)],
        [(0, 1, 0, False)],
        [(2.0, 4, 2, 1)],
        [(2, 22, 2, 1)],
    ],
)
def test_malformed_get(calls):
    with pytest.raises(ValueError):
        observations(calls)


def original():
    return {
        "producer_end": {"closing_at": 40},
        "captures": [
            {"seq": i, "start": a, "end": b}
            for i, a, b in ((1, 2, 4), (2, 7, 10), (3, 12, 14))
        ],
        "readings": [
            {
                "entry_seq": 1,
                "entry": 5,
                "seq": 1,
                "start": 5,
                "reason": "normal",
                "published_at": 6,
            },
            {
                "entry_seq": 2,
                "entry": 11,
                "seq": 3,
                "start": 15,
                "reason": "normal",
                "published_at": 17,
            },
        ],
        "reads": [{"start": 8, "end": 21, "after": 2, "min_seq": 1}],
    }


def test_replacement_does_not_backdate_final_frame():
    marks = inputs.label(original())
    assert list(marks["T"]) == [1, 2, 3]
    assert list(marks["E"]) == [1, 2]
    assert marks["E"][2] == Mark(11_000_000, "risk", 0, 1)


def test_result_and_later_events_cannot_change_earlier_marks():
    first = original()
    second = deepcopy(first)
    second["readings"][1].update(
        seq=2, start=11, source=1, reason="cache", published_at=12
    )
    second["reads"][0].update(end=22, seq=3, source=3, boundary=12, generation=100)
    second["reads"].append({"start": 24, "end": 25, "after": 20, "min_seq": 0})
    second["captures"][1]["rgb"] = "new image"
    second["rejects"] = [{"seq": 2}]
    second["actions"] = [{"kind": "page", "issue": 25}]
    assert inputs.label(first)["E"] == inputs.label(second)["E"]


class Visible(dict):
    """Fail on attempts to look up fields unavailable to the marker projection."""

    def __getitem__(self, key):
        assert key in self, f"unexpected read: {key}"
        return super().__getitem__(key)

    def get(self, key, default=None):
        return self[key]


def test_projection_works_without_all_outcomes_and_record_metadata():
    row = original()
    protected = Visible(
        {
            "producer_end": Visible(row["producer_end"]),
            **{
                key: [Visible(item) for item in row[key]]
                for key in ("captures", "reads", "readings")
            },
        }
    )
    assert inputs.label(protected) == inputs.label(row)
    expected = lookup.lookup(protected)
    for stage, marks in inputs.label(protected).items():
        for seq, mark in marks.items():
            assert expected[seq][stage] == mark.record()


@pytest.mark.parametrize(
    "modified", ["cache", "discard", "other_call", "delayed", "extra_capture"]
)
def test_prefix_unchanged_at_both_stages(modified):
    row = original()
    fixed = inputs.label(row)
    if modified == "cache":
        row["readings"][-1].update(reason="cache", source=1)
    elif modified == "discard":
        del row["readings"][-1]["published_at"]
    elif modified == "other_call":
        row["reads"][0].update(end=12, seq=1, source=1)
        row["reads"].append({"start": 13, "end": 21, "min_seq": 0, "after": 10})
    elif modified == "delayed":
        row["readings"][-1].update(start=29, published_at=30, reason="watchdog")
    elif modified == "extra_capture":
        row["captures"].append({"seq": 4, "start": 15, "end": 22})
        row["readings"][-1].update(seq=4, start=25, published_at=26)
    changed = inputs.label(row)
    points = lookup.lookup(row)
    for stage in ("E", "T"):
        assert {i: m for i, m in fixed[stage].items() if m.at <= 11_000_000} == {
            i: m for i, m in changed[stage].items() if m.at <= 11_000_000
        }
        for i, m in changed[stage].items():
            assert points[i][stage] == m.record()


@pytest.mark.parametrize(
    "field,value",
    [
        ("entry_seq", None),
        ("entry_seq", True),
        ("entry_seq", 0),
        ("entry_seq", 1),
        ("entry_seq", 4),
        ("entry", 9),
        ("entry", 16),
        ("start", 13),
        ("seq", 1),
        ("seq", 4),
    ],
)
def test_invalid_entry_never_uses_final_identity(field, value):
    row = original()
    row["readings"][1][field] = value
    for method in (inputs.label, lookup.lookup):
        with pytest.raises(ValueError):
            method(row)


@pytest.mark.parametrize("key", ["entry", "entry_seq"])
def test_missing_entry_is_an_error(key):
    row = original()
    del row["readings"][1][key]
    for method in (inputs.label, lookup.lookup):
        with pytest.raises(ValueError):
            method(row)
