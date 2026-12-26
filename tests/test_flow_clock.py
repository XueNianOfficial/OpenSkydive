"""Causal 100 ms timing tests with synthetic, separately scored paint and Reader clocks."""

import pytest

from openskydive.flow.clock import clocks, diagnose, first_hits
from openskydive.flow.metrics import script
from openskydive.relay import APPS


def fixture(*, hold=160, offsets=(20, 100, 120), delay=2, wrong=False):
    # Only one scored change has samples. The remaining changes must still count.
    sequence = script(27501)
    at = 1
    paint, events, rows = [], [], []
    for target, duration in sequence:
        events.append({"first": len(paint) + 1})
        paint.append(at)
        if duration == hold and not rows and len(events) <= len(sequence) - 1:
            app = (target + int(wrong)) % len(APPS)
            for i, d in enumerate(offsets):
                tick = at + d
                paint.append(tick)
                rows.append(
                    {
                        "id": len(paint),
                        "meta": {
                            "pts": 9_000_000 + d * 1000,
                            "start": tick,
                            "ready": tick + 0.5,
                        },
                        "in": tick + 1,
                        "start": tick + 1,
                        "end": tick + (delay if i == len(offsets) - 1 else 2),
                        "scores": [int(k == app) for k in range(len(APPS))],
                    }
                )
        at += duration
    return {
        "seed": 27501,
        "mode": "video",
        "rtt": [0.0, 0.0],
        "drift": 0.0,
        "sequence": sequence,
        "unknown": 0,
        "overwritten": 0,
        "repeated": 0,
        "rows": rows,
        "log": {
            "paint": paint,
            "events": events,
            "end": at,
            "errors": [],
            "received": len(rows),
            "posted": len(rows),
            "drop": 0,
        },
    }


def test_boundary_prefix_and_prediction_change_reset():
    p = [2, 2, 2, 2, 2, 0, 0, 0, 0]
    t = [30.0, 129.9, 130.0, 131.0, 170.0, 300.0, 399.9, 400.0, 450.0]
    assert first_hits(p, t) == [2, 7]
    for n in range(len(t)):
        assert first_hits(p[:n], t[:n]) == [i for i in [2, 7] if i < n]


def test_delayed_first_observation_does_not_inherit_event_onset():
    t = fixture()
    data = diagnose({"trials": [t]})
    assert data["changes"] == 24 and data["unseen"] == 23
    assert data["due"] == 8 and data["due_no_sample"] == 7
    p = data["results"]["pts"]
    assert p["same_sample"] == 1 and p["reference_firings"] == 1
    assert p["exact"] == 0 and p["timely"] == 1 and p["missing"] == 7
    assert p["ready_lag_ms"] == [22, 22]
    assert data["all"]["abs_error_ms"]["pts"] == [0, 0]
    assert data["all"]["interval_ms"]["pts"] == [50, 77]
    # Arbitrary PTS origin, no paint ID in the policy input.
    for r in t["rows"]:
        r["meta"]["pts"] += 100_000_000
    assert diagnose({"trials": [t]}) == data


@pytest.mark.parametrize(("delay", "late"), [(40, 0), (41, 1)])
def test_expired_and_uncertain_proposals_fail_the_deadline(delay, late):
    d = diagnose({"trials": [fixture(delay=delay)]})
    p = d["results"]["pts"]
    assert p["timely"] == 0 and p["late_or_uncertain"] == 1
    assert p["late"] == late


def test_clock_agreement_is_insufficient_for_a_correct_target():
    d = diagnose({"trials": [fixture(wrong=True)]})
    p = d["results"]["pts"]
    assert p["same_sample"] == 1 and p["wrong"] == 1 and p["timely"] == 0


def test_queue_shift_can_cause_false_wait_action():
    t = fixture(hold=80, offsets=(10, 65), delay=51)
    t["rows"][-1]["start"] += 30
    d = diagnose({"trials": [t]})
    assert d["queue_shift_5ms"]["n"] == 1
    assert d["results"]["pts"]["wait_false"] == 0
    assert d["results"]["end"]["wait_false"] == 1


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 42, 41])
def test_unusable_time_rejected(bad):
    with pytest.raises(ValueError):
        clocks([{"meta": {"pts": 42}}, {"meta": {"pts": bad}}])
