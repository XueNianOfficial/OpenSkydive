"""First strictly located source versus first non-missing proposal."""

import pytest

from openskydive.capture_study import attribution
from openskydive.paired import ROOT
from openskydive.paired.evidence import load


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (1, 9, "returned"),
        (1, 10, "returned"),
        (1, 11, "in_flight"),
        (10, 10, "same_start"),
        (10, 12, "same_start"),
        (11, 12, "later"),
    ],
)
def test_ties(a, b, expected):
    assert attribution.state(a, b, 10) == expected
    with pytest.raises(ValueError):
        attribution.state(5, 4, 10)


def test_source_distinct_from_delivery_and_first_missing():
    row = {
        "expected_centers": [[100, 100], [200, 200]],
        "captures": [
            {"seq": k, "start": a, "end": b, "rgb": "known"}
            for k, a, b in [(1, 0, 2), (2, 3, 8), (3, 9, 15)]
        ],
        "subscription": {
            "wakes": [
                {"seq": 1, "source": 1, "decision": {"kind": "missing", "at": 2}},
                {
                    "seq": 2,
                    "source": 1,
                    "decision": {"kind": "open", "xy": [200, 200], "at": 8},
                },
                {
                    "seq": 3,
                    "source": 2,
                    "decision": {"kind": "open", "xy": [100, 100], "at": 16},
                },
            ]
        },
    }
    window = {"state": 0, "ack": 0, "until": 40}
    event = {"strict_downstream": {"consumed": {"seq": 3, "source": 2, "ns": 16000000}}}
    sites = {"known": {"state": 0}}
    got = attribution.trace(row, sites, window, event)
    assert got == {
        "status": "returned",
        "first_present": True,
        "timely": True,
        "first_itself": False,
    }
    event["strict_downstream"]["consumed"]["source"] = 3
    with pytest.raises(ValueError, match="delivery"):
        attribution.trace(row, sites, window, event)


def test_timely_sources_retain_original_denominator():
    report = attribution.analyze()
    assert report == load(ROOT / "research/capture/attribution.json")
    overall = report["combined"]
    assert (overall["windows"], overall["no_proposal"], overall["no_strict"]) == (
        960,
        3,
        145,
    )
    assert overall["first_strict"] == {
        "n": 815,
        "first_itself": 31,
        "returned_and_first": 31,
        "returned": 31,
        "in_flight": 717,
        "same_start": 0,
        "later": 67,
    }
    assert overall["under_30_ms"] == {
        "n": 312,
        "first_itself": 23,
        "returned_and_first": 23,
        "returned": 23,
        "in_flight": 289,
        "same_start": 0,
        "later": 0,
    }
    for batch, busy, ready in (("pulse05", 68, 0), ("pulse06", 221, 23)):
        d = report["studies"][batch]["under_30_ms"]
        assert (d["in_flight"], d["returned"], d["first_itself"]) == (
            busy,
            ready,
            ready,
        )
