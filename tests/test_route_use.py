"""Synthetic provenance, check positions, replacements and original clock accounting."""

import pytest

from openskydive.routing import join, summary
from openskydive.routing.marker import Mark


def example():
    frames = []
    for seq, start in enumerate((0, 10, 20, 30, 40), 1):
        cached = seq == 3
        flags = ["cache" if cached else "forward", "live", "published"]
        if seq in (2, 4):
            flags += ["source", "delivered", "check_source"]
        if seq == 3:
            flags += ["rejected"]
        if seq == 4:
            flags += ["changed", "changed_source"]
        frames.append(
            {
                "seq": seq,
                "start": start,
                "end": start + 5,
                "flags": flags,
                "observation": {
                    "source": 2 if cached else seq,
                    "published_at": start + 8,
                },
            }
        )
    calls = [
        {"start": 9, "end": 19, "after": 8, "min_seq": 1, "seq": 2, "source": 2},
        {"start": 21, "end": 39, "after": 8, "min_seq": 2, "seq": 4, "source": 4},
    ]
    return {
        "calls": calls,
        "frames": frames,
        "actions": [{"kind": "open", "issue": 6, "sent": 8}],
        "sites": {"2": "check", "4": "check"},
    }


def original():
    return {
        "actions": [
            {
                "kind": "open",
                "seq": 1,
                "checks": [
                    {"seq": 2, "verdict": "wait", "at": 0.000020},
                    {"seq": 4, "verdict": "accept", "at": 0.000040},
                ],
            }
        ],
        "rejects": [
            {
                "start": 0.000021,
                "end": 0.000032,
                "after": 0.000008,
                "min_seq": 2,
                "seq": 3,
                "source": 2,
            }
        ],
    }


def first(call, frames):
    return join.first(
        call, frames, [f["start"] for f in frames], [f["end"] for f in frames]
    )


@pytest.mark.parametrize(
    "entry,before,at,later,during",
    [
        (20, 0, 0, 3, True),
        (24, 0, 0, 3, True),
        (25, 0, 1, 4, True),
        (26, 1, 0, 4, True),
        (35, 1, 1, 5, False),
        (36, 2, 0, 5, False),
        (39, 2, 0, 5, False),
    ],
)
def test_first_capture_is_not_the_first_live_publication(
    entry, before, at, later, during
):
    s = example()
    call = s["calls"][1] | {"start": entry}
    assert first(call, s["frames"]) == {
        "first": 3,
        "available_before": before,
        "at_entry": at,
        "first_later": later,
        "later_during_call": during,
        "eligible_returns": 2,
        "skipped": 1,
        "first_live": 4,
        "publication": 38,
    }


def test_no_later_capture_is_retained():
    s = example()
    result = first(s["calls"][1] | {"start": 39}, s["frames"][:4])
    assert result["first_later"] is None and not result["later_during_call"]


@pytest.mark.parametrize("minimum,after", [(2, 21), (3, 8), (1, 30)])
def test_first_frame_respects_both_constraints(minimum, after):
    s = example()
    call = s["calls"][1] | {"start": 31, "after": after, "min_seq": minimum}
    data = first(call, s["frames"])
    assert data["first"] == data["first_live"] == 4 and data["skipped"] == 0


@pytest.mark.parametrize("damage", ["generation", "late", "source", "time", "sequence"])
def test_invalid_or_missing_publication_stops(damage):
    s = example()
    call, f = s["calls"][1], s["frames"][3]
    if damage == "generation":
        f["flags"].remove("live")
    elif damage == "late":
        f["observation"]["published_at"] = call["end"] + 1
    elif damage == "source":
        f["observation"]["source"] = 2
    elif damage == "time":
        call.update(start=31, after=31)
    else:
        call["min_seq"] = 4
    with pytest.raises(ValueError):
        first(call, s["frames"])


def marks():
    return {"T": {3: Mark(25, "check", 1, 1)}, "E": {3: Mark(26, "risk", 1, 2)}}


@pytest.mark.parametrize(
    "at,call", [(21, 1), (39, 1), (26, 0), (26, 2), (26, None), (26, True), (26, -1)]
)
def test_mark_is_bound_to_a_strictly_pending_check(at, call):
    candidate = marks()
    candidate["E"][3] = Mark(at, "risk", call, 2)
    with pytest.raises(ValueError):
        join.waiting(candidate, example()["calls"])


def test_original_rejection_belongs_to_second_read():
    s = example()
    rejected = list(join.rejected(original(), s, marks(), [(32, 1, 3)]))
    (r,) = rejected
    assert r["outcome"] == {
        "E/risk": "hit",
        "E/all": "hit",
        "T/risk": "check",
        "T/all": "hit",
    }
    assert r["mark_to_rejection"] == {
        "E/risk": 6,
        "E/all": 6,
        "T/risk": None,
        "T/all": 7,
    }
    assert r["prior_publication"] == 18 and r["to_read"] == 7
    assert r["next_start"] < r["at"] < r["next_end"]
    pending = join.waiting(marks(), s["calls"])
    (a,) = list(join.actions(original(), s, rejected, pending))
    assert a["times"] == {
        "issue_to_publication": 12,
        "issue_to_read": 13,
        "issue_to_verdict": 34,
        "sent_to_publication": 10,
        "sent_to_read": 11,
        "sent_to_verdict": 32,
    }
    assert [c["rejections"] for c in a["checks"]] == [[], [0]]
    assert [c["entry_to_read"] for c in a["checks"]] == [10, 18]
    assert [c["skipped"] for c in a["checks"]] == [0, 1]
    assert a["checks"][1]["marked"] == {
        "E/risk": [3],
        "E/all": [3],
        "T/risk": [],
        "T/all": [3],
    }


def test_no_mark_for_an_entry_replaced_before_actual_encoding():
    tags = marks()
    tags["E"] = {2: Mark(21, "risk", 1, 1)}
    (r,) = list(join.rejected(original(), example(), tags, [(32, 1, 3)]))
    assert r["outcome"]["E/risk"] == "no_entry"
    assert r["outcome"]["E/all"] == "no_entry"
    assert r["mark_to_rejection"]["E/risk"] is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("start", 0.000020),
        ("end", 0.000033),
        ("min_seq", 1),
        ("source", 1),
        ("seq", 4),
        ("after", 0.000007),
    ],
)
def test_wrong_rejection_binding(field, value):
    row = original()
    row["rejects"][0][field] = value
    with pytest.raises(ValueError):
        list(join.rejected(row, example(), marks(), [(32, 1, 3)]))


@pytest.mark.parametrize("damage", ["wait", "early", "minimum", "after", "lost"])
def test_action_check_sequence_must_be_complete(damage):
    row, session = original(), example()
    if damage == "wait":
        row["actions"][0]["checks"][0]["verdict"] = "retry"
    elif damage == "early":
        row["actions"][0]["checks"][0]["at"] = 0.000018
    elif damage == "minimum":
        session["calls"][1]["min_seq"] = 1
    elif damage == "after":
        session["calls"][1]["after"] = 9
    else:
        session["sites"]["4"] = "query"
    with pytest.raises(ValueError):
        list(join.actions(row, session, [], join.waiting(marks(), session["calls"])))


def test_interrupted_save_preserves_missing_observation_and_verdict():
    row = {"actions": [{"draft_seq": 5, "interrupted": True, "checks": []}]}
    other = example()
    other["calls"] = []
    other["actions"][0]["kind"] = "save"
    (a,) = list(join.actions(row, other, [], []))
    assert not a["checks"]
    assert set(a["times"].values()) == {None}
    assert set(a["times"]) == set(summary.ENDPOINTS)
    result = summary.actions([(other, a)])
    assert result["n"] == result["without_check"] == 1
    assert result["times"]["issue_to_read"]["measured"] == 0


def test_entry_and_final_frame_changes_are_distinct():
    t = Mark(15, "idle", None, None).record()
    e = Mark(16, "risk", 1, 1).record()
    frames = [
        {
            "seq": 1,
            "entry": None,
            "encoded": 2,
            "source_call": None,
            "rejected_by": None,
            "T": t,
            "E": e,
            "flags": ["changed", "no_observation"],
        },
        {
            "seq": 2,
            "entry": 1,
            "encoded": None,
            "source_call": 2,
            "rejected_by": None,
            "T": Mark(17, "check", 1, None).record(),
            "E": None,
            "flags": ["forward", "live", "published", "source"],
        },
    ]
    counts = summary.disposition([{"frames": frames}])
    assert counts["conditions"]["E/risk"]["changed_unencoded"] == 1
    assert counts["classes"]["E"]["risk"]["source"] == 0
    assert counts["classes"]["final"]["risk"]["source"] == 1
    assert counts["replaced"]["entry"]["changed"] == 1
    assert counts["replaced"]["final"]["changed"] == 0
    assert counts["replaced"]["final"]["later_source"] == 1


def test_durations_keep_missing_values_and_use_strict_threshold():
    d = summary.distribution([None, 29_999_999, 30_000_000, 30_000_001])
    assert d == {
        "n": 4,
        "measured": 3,
        "under_30_ms": 1,
        "p50_ms": 30.0,
        "p95_ms": 30.0000009,
    }
