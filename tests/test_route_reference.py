"""Synthetic trace: a replacement, two refusals in one read and an unpublished result."""

import gzip
import json
from decimal import Decimal

import pytest

from openskydive.routing import archive, join, lookup, reference, summary

MS = 1_000_000
IDENTITY = {
    "batch": "synthetic",
    "run": "s0",
    "session": 0,
    "arm": "H",
    "layout": 1,
    "wave": 1,
}


def fixture():
    # These values exercise joins. They do not model an actual scheduling policy.
    captures, observations, work, frames = [], [], [], []
    sites = {
        1: "initialization",
        2: "initialization",
        3: "initialization",
        4: "query",
        6: "check",
        9: "check",
    }
    for i in range(1, 13):
        start = 10 * (i - 1) if i < 12 else 105
        end = start + (10 if i == 12 else 5)
        key = f"{i:064x}"
        captures.append({"seq": i, "start": start, "end": end, "rgb": key})
        displayed = None
        flags = ["changed"] if i > 1 else []
        if i not in (5, 12):
            cache = i in (7, 8)
            src = 6 if cache else i
            flags.append("cache" if cache else "forward")
            first = 5 if i == 6 else i
            generation = int(i >= 6)
            envelope = {
                "seq": i,
                "source": src,
                "source_start": 10 * (src - 1),
                "entry_seq": first,
                "entry": 10 * first - 4,
                "start": start + 6,
                "end": start + (8 if i == 11 else 7),
                "generation": generation,
                "reason": "cache" if cache else "normal",
            }
            if i != 11:
                envelope.update(
                    published_at=start + 8,
                    signal_generation=2 if i == 10 else generation,
                    signal_closing=False,
                )
                flags.append("published")
                if i != 10:
                    flags.append("live")
            span = None
            if not cache:
                span = [(start + 6) * MS, (start + 7) * MS]
                work.append({"start": start + 6, "end": start + 7})
            observations.append(envelope)
            displayed = {
                "source": src,
                "start": (start + 6) * MS,
                "end": envelope["end"] * MS,
                "published_at": None if i == 11 else (start + 8) * MS,
                "reason": envelope["reason"],
                "generation": generation,
                "signal_generation": envelope.get("signal_generation"),
                "reader": span,
            }
        else:
            flags.append("no_observation")
        if i in (7, 8):
            flags.append("rejected")
        if i in sites:
            flags.extend(["delivered", "source"])
            if i > 1:
                flags.append("changed_source")
            if i in (6, 9):
                flags.append("check_source")
            if i == 4:
                flags.append("initial_source")
        if i == 11:
            flags.append("discarded")
        frames.append(
            {
                "seq": i,
                "start": start * MS,
                "end": end * MS,
                "rgb": key,
                "flags": flags,
                "observation": displayed,
            }
        )

    def rd(seq, start, after, minimum, src=None):
        return {
            "seq": seq,
            "source": src or seq,
            "start": start,
            "after": after,
            "boundary": after,
            "generation": int(seq >= 6),
            "min_seq": minimum,
            "end": (seq * 10) - 1,
        }

    calls = [
        rd(1, 1, 0, 0),
        rd(2, 11, 10, 0),
        rd(3, 21, 20, 0),
        rd(4, 30, 29, 0),
        rd(6, 50, 49, 4),
        rd(9, 61, 49, 6),
    ]
    raw = {
        "end": 91,
        "producer_end": {
            "closing_at": 107,
            "drained_at": 116,
            "latest": 10,
            "generation": 2,
            "unpublished": [11],
        },
        "captures": captures,
        "readings": observations,
        "reads": calls,
        "timings": {"cpu_reader": work},
        "rejects": [rd(7, 61, 49, 6, 6), rd(8, 61, 49, 6, 6)],
        "commands": [
            {"seq": 1, "purpose": "init_work"},
            {"seq": 2, "purpose": "init_backup"},
            {"seq": 3, "purpose": "init_active"},
            {"seq": 4, "version": 1, "start": 39, "end": 40, "proposal": 0},
        ],
        "transactions": [],
        "requests": [
            {
                "version": 1,
                "submitted_at": 29,
                "registered_at": 29,
                "end": 91,
                "invalidated_at": None,
            }
        ],
        "attempts": [
            {
                "kind": "navigate",
                "reason": "ready",
                "owner": 1,
                "current": 1,
                "seq": 4,
                "generation": 0,
                "observation_generation": 0,
                "at": 41,
            }
        ],
        "outcomes": [
            {
                "queries": [
                    {
                        "index": 0,
                        "action_end": 1,
                        "opens": ["A"],
                        "window": "A",
                        "events": [{"event": "A", "outcome": "applied"}],
                        "settled": 91,
                    }
                ]
            }
        ],
        "actions": [
            {
                "seq": 4,
                "version": 1,
                "issue": 42,
                "sent": 49,
                "kind": "open",
                "goal": "A",
                "checks": [
                    {"seq": 6, "at": 60, "verdict": "wait"},
                    {"seq": 9, "at": 90, "verdict": "accept"},
                ],
            }
        ],
        "queries": [
            {
                "first_command": 3,
                "command": 3,
                "version": 1,
                "proposal": 0,
                "ready": 41,
                "initial_seq": 4,
                "displaced": False,
                "first_action": 0,
                "action_end": 1,
                "start": 29,
                "end": 91,
            }
        ],
    }
    old = {
        **IDENTITY,
        "closing": 107 * MS,
        "sites": {str(i): s for i, s in sites.items()},
        "frames": frames,
        "total": {
            "frames": 12,
            "changed": 11,
            "forward": 8,
            "cache": 2,
            "no_observation": 2,
            "published": 9,
            "live": 8,
            "rejected": 2,
            "delivered": 6,
            "source": 6,
            "changed_source": 5,
            "check_source": 2,
            "initial_source": 1,
            "discarded": 1,
        },
        "calls": [
            {
                "seq": c["seq"],
                "source": c["source"],
                "min_seq": c["min_seq"],
                **{k: c[k] * MS for k in ("start", "end", "after", "boundary")},
            }
            for c in calls
        ],
        "rejects": [[69 * MS, 5, 7], [79 * MS, 5, 8]],
        "actions": [{"kind": "open", "issue": 42 * MS, "sent": 49 * MS}],
        "queries": [
            {
                "delivered": 4,
                "source": 4,
                "entry_index": 3,
                "target": "A",
                "reread": "none",
                "reread_seq": None,
                "route": ["open"],
                "correct": True,
                "timely": True,
                "position": 0,
                "job": 0,
                "clock_ns": {
                    "submitted": 29 * MS,
                    "query": 29 * MS,
                    "entry": 30 * MS,
                    "capture_start": 30 * MS,
                    "capture_end": 35 * MS,
                    "reader_start": 36 * MS,
                    "reader_end": 37 * MS,
                    "prediction": 37 * MS,
                    "publication": 38 * MS,
                    "read": 39 * MS,
                    "proposal": 40 * MS,
                    "revision": None,
                    "reread": None,
                    "ready": 41 * MS,
                    "first_issue": 42 * MS,
                    "open_issue": 42 * MS,
                    "open_return": 49 * MS,
                    "accept": 90 * MS,
                    "end": 91 * MS,
                },
            }
        ],
    }
    return raw, old


def decimal_copy(record):
    return json.loads(archive.line(record), parse_float=Decimal)


def test_independent_trace_and_all_counters():
    raw, old = fixture()
    expected = lookup.reconstruct(IDENTITY, raw, old)
    observed = join.session(IDENTITY, raw, old)
    lookup.equal(expected, observed)
    group = summary.group([observed])
    lookup.equal(reference.table([expected]), decimal_copy(group))
    refused = group["rejections"]
    assert (refused["n"], refused["calls"], refused["multiple"]) == (2, 1, 1)
    assert all(
        r["calls_all_hit"] == r["calls_with_hit"] == 1
        for r in refused["conditions"].values()
    )
    assert group["conditions"]["E/risk"]["n"] == 3
    assert group["conditions"]["E/risk"]["same_rejection"] == 2
    assert group["conditions"]["E/risk"]["forward"] == 1
    assert group["classes"]["T"]["closed"]["n"] == 1
    assert group["replaced"]["entry"]["no_observation"] == 1
    assert group["replaced"]["final"]["check_source"] == 1
    assert group["actions"]["open"]["after_wait"]["skipped"] == 2
    assert group["actions"]["open"]["after_wait"]["skipping"] == 1
    initial, later = (group["actions"]["open"][k] for k in ("initial", "after_wait"))
    assert initial["candidates"]["E/all"]["n"] == 0
    assert initial["candidates"]["T/all"]["n"] == 1
    assert initial["candidates"]["T/all"]["same_source"] == 1
    selected = later["candidates"]["E/risk"]
    assert (selected["calls"], selected["n"], selected["same_source"]) == (1, 3, 1)
    assert selected["same_rejection"] == 2 and selected["forward"] == 1
    assert observed["actions"][0]["checks"][1]["marked"]["E/risk"] == [7, 8, 9]
    assert group["actions"]["open"]["after_wait"]["rejection_to_read"]["p50_ms"] == 15
    assert group["queries"]["first_issue"]["p50_ms"] == 13
    assert group["queries"]["accept"]["p50_ms"] == 61
    assert [
        group["queries"]["to_" + k]["p95_ms"]
        for k in (
            "capture_start",
            "capture_end",
            "prediction",
            "publication",
            "read",
            "first_proposal",
            "ready",
            "end",
        )
    ] == [1, 6, 8, 9, 10, 11, 12, 62]


@pytest.mark.parametrize(
    "stage",
    [
        "capture_start",
        "capture_end",
        "reader_start",
        "reader_end",
        "prediction",
        "publication",
        "read",
        "proposal",
        "ready",
        "first_issue",
        "open_issue",
        "open_return",
        "accept",
        "end",
    ],
)
def test_original_navigation_clocks_are_bound_to_the_same_request(stage):
    raw, old = fixture()
    old["queries"][0]["clock_ns"][stage] += 1
    for method in (join.session, lookup.reconstruct):
        with pytest.raises(ValueError):
            method(IDENTITY, raw, old)


def test_late_get_is_a_miss_even_for_the_original_rejection():
    raw, old = fixture()
    for item in (raw["reads"][-1], *raw["rejects"]):
        item["start"] = 67
    old["calls"][-1]["start"] = 67 * MS
    expected = lookup.reconstruct(IDENTITY, raw, old)
    observed = join.session(IDENTITY, raw, old)
    lookup.equal(expected, observed)
    report = summary.group([observed])
    lookup.equal(reference.table([expected]), decimal_copy(report))
    rule = report["rejections"]["conditions"]["E/risk"]
    assert rule["hits"] == rule["misses"] == 1
    assert rule["calls_with_hit"] == 1 and not rule["calls_all_hit"]
    assert rule["outcomes"] == {"idle": 1, "hit": 1}
    assert report["actions"]["open"]["after_wait"]["before_entry"] == 1
    assert report["classes"]["E"]["idle"]["unassigned_rejection"] == 1
    assert observed["actions"][0]["checks"][1]["marked"]["E/risk"] == [8, 9]


@pytest.mark.parametrize(
    "ids",
    [
        [],
        [7],
        [7, 8],
        [8, 7, 9],
        [7, 7, 8, 9],
        [4, 7, 8, 9],
        [6, 7, 8, 9],
        [-1],
        [13],
        [False],
    ],
)
def test_missing_reordered_or_unrelated_marked_frames_stop_both_tables(ids):
    raw, old = fixture()
    trace = join.session(IDENTITY, raw, old)
    trace["actions"][0]["checks"][1]["marked"]["E/risk"] = ids
    for method in (summary.group, reference.table):
        with pytest.raises(ValueError):
            method([trace])


def replacement(revision):
    """Fill the unused fifth capture with a second read before dispatch."""
    raw, old = fixture()
    reason = "revision" if revision else "displacement"
    version = 1 + int(revision)
    raw["captures"][4]["end"] = 41
    raw["readings"][4].update(entry_seq=6, entry=56)
    raw["readings"].insert(
        4,
        {
            "seq": 5,
            "source": 5,
            "source_start": 40,
            "entry_seq": 5,
            "entry": 42,
            "start": 42,
            "end": 43,
            "published_at": 43,
            "signal_closing": False,
            "generation": 1,
            "signal_generation": 1,
            "reason": "normal",
        },
    )
    raw["timings"]["cpu_reader"].insert(4, {"start": 42, "end": 43})
    raw["reads"][4]["min_seq"] = old["calls"][4]["min_seq"] = 5
    raw["reads"].insert(
        4,
        {
            "seq": 5,
            "source": 5,
            "start": 40,
            "after": 40,
            "boundary": 40,
            "generation": 1,
            "min_seq": 0,
            "end": 44,
        },
    )
    old["calls"].insert(
        4,
        {
            "seq": 5,
            "source": 5,
            "start": 40 * MS,
            "after": 40 * MS,
            "boundary": 40 * MS,
            "min_seq": 0,
            "end": 44 * MS,
        },
    )
    for r in old["rejects"]:
        r[1] += 1
    old["sites"]["5"] = reason
    old["frames"][4].update(
        end=41 * MS,
        flags=[
            "changed",
            "forward",
            "published",
            "live",
            "delivered",
            "source",
            "changed_source",
        ],
        observation={
            "source": 5,
            "start": 42 * MS,
            "end": 43 * MS,
            "published_at": 43 * MS,
            "reader": [42 * MS, 43 * MS],
            "generation": 1,
            "signal_generation": 1,
            "reason": "normal",
        },
    )
    old["total"]["no_observation"] -= 1
    for k in old["frames"][4]["flags"][1:]:
        old["total"][k] += 1
    if revision:
        raw["commands"].append(
            {"seq": 5, "version": 2, "start": 44, "end": 45, "proposal": 2}
        )
        raw["requests"][0].update(end=40, invalidated_at=40)
        raw["requests"].append(
            {
                "version": 2,
                "submitted_at": 40,
                "registered_at": 40,
                "end": 91,
                "invalidated_at": None,
            }
        )
        raw["queries"][0].update(command=4, proposal=2)
        raw["actions"][0]["goal"] = old["queries"][0]["target"] = "C"
        result = raw["outcomes"][0]["queries"][0]
        result.update(window="C", opens=["C"])
        result["events"][0]["event"] = "C"
    raw["attempts"] = [
        {
            "owner": 1,
            "current": version,
            "kind": "navigate",
            "reason": "obsolete" if revision else "changed_view",
            "generation": 0 if revision else 1,
            "observation_generation": 0,
            "seq": 4,
            "at": 40,
        },
        {
            "owner": version,
            "current": version,
            "kind": "navigate",
            "reason": "ready",
            "generation": 1,
            "observation_generation": 1,
            "seq": 5,
            "at": 45,
        },
    ]
    raw["queries"][0].update(version=version, ready=45, displaced=not revision)
    raw["actions"][0].update(seq=5, version=version, issue=46)
    old["actions"][0]["issue"] = 46 * MS
    old["queries"][0].update(reread=reason, reread_seq=5)
    old["queries"][0]["clock_ns"].update(
        revision=40 * MS if revision else None,
        reread=44 * MS,
        ready=45 * MS,
        first_issue=46 * MS,
        open_issue=46 * MS,
    )
    return raw, old


@pytest.mark.parametrize("revision", [False, True])
def test_initial_proposal_and_enacted_source_stay_distinct(revision):
    raw, old = replacement(revision)
    expected = lookup.reconstruct(IDENTITY, raw, old)
    actual = join.session(IDENTITY, raw, old)
    lookup.equal(expected, actual)
    report = summary.group([actual])
    lookup.equal(reference.table([expected]), decimal_copy(report))
    (q,) = actual["queries"]
    assert (
        q["source"] == 4 and q["reread_source"] == actual["actions"][0]["before"] == 5
    )
    assert q["reread_call"] == 4 and q["initial_version"] == 1
    assert q["version"] == (2 if revision else 1)
    assert q["blocked_at"] == 40 * MS and q["ready_checks"] == [45 * MS]
    assert q["first_proposal"] == 40 * MS and q["first_issue"] == 17 * MS
    assert q["to_open_issue"] == 17 * MS and q["to_open_return"] == 20 * MS
    assert report["queries"]["revision_to_first_issue"]["p50_ms"] == (
        6 if revision else None
    )
    assert report["queries"]["revision_to_accept"]["p50_ms"] == (
        50 if revision else None
    )
    assert report["queries"]["to_end"]["p95_ms"] == 62
    assert report["rejections"]["conditions"]["E/risk"]["hits"] == 2


@pytest.mark.parametrize("revision", [False, True])
@pytest.mark.parametrize(
    "damage",
    [
        "first_proposal",
        "stale_action",
        "stale_version",
        "late_ready",
        "reread_owner",
        "reread_seq",
        "reread_clock",
        "first_open",
        "second_proposal",
        "registered",
        "old_reason",
        "lost_block",
        "extra_ready",
        "wrong_generation",
        "premature_ready",
        "old_version",
        "missing_effect",
        "wrong_target",
        "extra_visit",
        "wrong_event",
        "settle",
        "wrong_goal",
        "bad_owner_type",
    ],
)
def test_ambiguous_reread_or_outdated_dispatch_stops(revision, damage):
    raw, old = replacement(revision)
    (q,) = raw["queries"]
    (saved,) = old["queries"]
    if damage == "first_proposal":
        raw["commands"][3]["end"] = 41
    elif damage == "stale_action":
        raw["actions"][0]["seq"] = 4
    elif damage == "stale_version":
        raw["actions"][0]["version"] = 0
    elif damage == "late_ready":
        q["ready"] = 47
        saved["clock_ns"]["ready"] = 47 * MS
    elif damage == "reread_owner":
        raw["attempts"][-1]["owner"] += 1
    elif damage == "reread_seq":
        saved["reread_seq"] = 4
    elif damage == "reread_clock":
        saved["clock_ns"]["reread"] -= 1
    elif damage == "first_open":
        saved["clock_ns"]["open_return"] += 1
    elif damage == "second_proposal":
        q["proposal"] = 7
    elif damage == "registered":
        raw["requests"][-1]["registered_at"] = 47
    elif damage == "old_reason":
        raw["attempts"][0]["reason"] = "changed_view" if revision else "obsolete"
    elif damage == "lost_block":
        raw["attempts"].pop(0)
    elif damage == "extra_ready":
        raw["attempts"].append(raw["attempts"][-1].copy())
    elif damage == "wrong_generation":
        raw["attempts"][-1]["generation"] += 1
    elif damage == "premature_ready":
        raw["attempts"][-1]["at"] = 43
    elif damage == "old_version":
        raw["attempts"][0]["current"] = 0
    elif damage == "missing_effect":
        raw["actions"][0]["checks"][-1]["verdict"] = "retry"
    elif damage == "wrong_target":
        saved["target"] = "L"
    elif damage == "extra_visit":
        raw["outcomes"][0]["queries"][0]["opens"].append("L")
    elif damage == "wrong_event":
        raw["outcomes"][0]["queries"][0]["events"][0]["outcome"] = "ignored"
    elif damage == "settle":
        raw["outcomes"][0]["queries"][0]["settled"] = 90
    elif damage == "wrong_goal":
        raw["actions"][0]["goal"] = "K"
    elif damage == "bad_owner_type":
        raw["attempts"][0]["owner"] = True
    for method in (join.session, lookup.reconstruct):
        with pytest.raises(ValueError):
            method(IDENTITY, raw, old)


def two_actions():
    raw, old = replacement(False)
    raw["actions"].insert(
        0,
        {
            "kind": "page",
            "goal": "A",
            "version": 1,
            "seq": 4,
            "issue": 40,
            "sent": 40,
            "checks": [{"seq": 5, "at": 45, "verdict": "accept"}],
        },
    )
    old["actions"].insert(0, {"kind": "page", "issue": 40 * MS, "sent": 40 * MS})
    raw["queries"][0].update(action_end=2, displaced=False, ready=40)
    raw["attempts"][0].update(reason="ready", generation=0)
    outcome = raw["outcomes"][0]["queries"][0]
    outcome["events"].insert(0, {"event": ">", "outcome": "applied"})
    outcome["action_end"] = 2
    raw["reads"][4]["min_seq"] = old["calls"][4]["min_seq"] = 4
    old["sites"]["5"] = "check"
    old["frames"][4]["flags"].append("check_source")
    old["total"]["check_source"] += 1
    old["queries"][0].update(reread="none", reread_seq=None, route=["page", "open"])
    old["queries"][0]["clock_ns"].update(
        ready=40 * MS, first_issue=40 * MS, reread=None
    )
    return raw, old


def test_after_page_the_check_supplies_the_next_dispatch():
    raw, old = two_actions()
    trace = join.session(IDENTITY, raw, old)
    lookup.equal(lookup.reconstruct(IDENTITY, raw, old), trace)
    lookup.equal(reference.table([trace]), decimal_copy(summary.group([trace])))
    (q,) = trace["queries"]
    a, b = trace["actions"]
    assert q["blocked_at"] is None and q["ready_checks"] == [40 * MS, 45 * MS]
    assert q["first_issue"] == 11 * MS and q["to_open_issue"] == 17 * MS
    assert (
        q["source"] == a["before"] == 4 and a["checks"][0]["source"] == b["before"] == 5
    )


@pytest.mark.parametrize(
    "damage", ["before", "eligible", "lost", "time", "event", "stale", "target"]
)
def test_post_page_must_recheck_the_current_input(damage):
    raw, old = two_actions()
    if damage == "before":
        raw["actions"][1]["seq"] = 4
    elif damage == "eligible":
        raw["attempts"][1]["seq"] = 4
    elif damage == "lost":
        raw["attempts"].pop()
    elif damage == "time":
        raw["attempts"][1]["at"] = 44
    elif damage == "event":
        raw["outcomes"][0]["queries"][0]["events"].reverse()
    elif damage == "stale":
        raw["attempts"][1]["observation_generation"] = 0
    elif damage == "target":
        raw["actions"][0]["goal"] = "L"
    for method in (join.session, lookup.reconstruct):
        with pytest.raises(ValueError):
            method(IDENTITY, raw, old)


def interrupted():
    raw, old = fixture()
    raw["actions"] = [
        {
            "kind": "save",
            "seq": 4,
            "draft_seq": 6,
            "issue": 42,
            "sent": 61,
            "checks": [],
            "interrupted": True,
            "input": "not part of this study",
        }
    ]
    old["actions"] = [{"kind": "save", "issue": 42 * MS, "sent": 61 * MS}]
    raw["transactions"] = [{"seq": 4}]
    raw["queries"], old["queries"] = [], []
    raw["attempts"], raw["outcomes"] = [], []
    raw["reads"].pop()
    old["calls"].pop()
    raw["reads"][-1]["min_seq"] = old["calls"][-1]["min_seq"] = 0
    raw["rejects"], old["rejects"] = [], []
    old["sites"].update({"4": "foreground", "6": "draft"})
    del old["sites"]["9"]
    for seq, flags in (
        (4, ("initial_source",)),
        (6, ("check_source",)),
        (7, ("rejected",)),
        (8, ("rejected",)),
        (9, ("delivered", "source", "changed_source", "check_source")),
    ):
        for k in flags:
            old["frames"][seq - 1]["flags"].remove(k)
            old["total"][k] -= 1
    return raw, old


def test_interruption_keeps_draft_and_missing_check_in_both_methods():
    raw, old = interrupted()
    expected = lookup.reconstruct(IDENTITY, raw, old)
    actual = join.session(IDENTITY, raw, old)
    lookup.equal(expected, actual)
    report = summary.group([actual])
    lookup.equal(reference.table([expected]), decimal_copy(report))
    (action,) = actual["actions"]
    assert action["before"] == 6 and not action["checks"]
    assert report["actions"]["save"]["without_check"] == 1
    assert all(t is None for t in action["times"].values())
    assert "input" not in action and raw["actions"][0]["input"] not in json.dumps(
        actual
    )


@pytest.mark.parametrize("field,time", [("issue", 51), ("sent", 58)])
def test_interruption_cannot_borrow_a_draft_outside_dispatch(field, time):
    raw, old = interrupted()
    raw["actions"][0][field] = time
    old["actions"][0][field] = time * MS
    for method in (join.session, lookup.reconstruct):
        with pytest.raises(ValueError):
            method(IDENTITY, raw, old)


@pytest.mark.parametrize(
    "section,key,field,wrong",
    [
        ("captures", 7, "rgb", "damaged"),
        ("readings", 4, "entry_seq", None),
        ("readings", 4, "entry_seq", 4),
        ("readings", 5, "generation", 0),
        ("readings", 5, "source", 4),
        ("readings", 5, "signal_closing", True),
        ("readings", 5, "published_at", 70),
        ("readings", 5, "source_start", 49),
        ("readings", 7, "signal_generation", 2),
        ("readings", 9, "signal_generation", 2),
        ("reads", 5, "generation", 0),
        ("reads", 5, "after", 51),
        ("rejects", 0, "start", 62),
        ("rejects", 0, "end", 80),
        ("queries", 0, "start", 28),
        ("requests", 0, "submitted_at", 28),
        ("actions", 0, "issue", 40),
        ("actions", 0, "sent", 50),
        ("actions", 0, "interrupted", True),
        ("reads", 0, "seq", True),
        ("reads", 0, "source", True),
        ("reads", 0, "min_seq", False),
        ("reads", 0, "generation", False),
        ("rejects", 0, "generation", True),
        ("readings", 0, "source", True),
        ("readings", 0, "signal_generation", False),
        ("readings", 0, "generation", False),
        ("queries", 0, "version", True),
        ("queries", 0, "proposal", False),
        ("queries", 0, "displaced", 0),
        ("requests", 0, "version", True),
        ("attempts", 0, "current", True),
        ("actions", 0, "version", True),
        ("actions", 0, "interrupted", 0),
    ],
)
def test_either_method_detects_inconsistent_sources(section, key, field, wrong):
    raw, old = fixture()
    raw[section][key][field] = wrong
    for check in (lookup.reconstruct, join.session):
        with pytest.raises(ValueError):
            check(IDENTITY, raw, old)


@pytest.mark.parametrize(
    "when,closing,kind,owner,prior",
    [
        (4, 16, "idle", None, None),
        (5, 16, "tie", None, None),
        (6, 16, "check", 0, None),
        (7, 16, "tie", 0, None),
        (8, 16, "risk", 0, 1),
        (9, 16, "tie", 0, 1),
        (10, 16, "read", 1, 1),
        (11, 16, "tie", 1, 1),
        (11, 11, "closed", 1, 1),
        (12, 11, "closed", None, 1),
    ],
)
def test_strict_point_lookup(when, closing, kind, owner, prior):
    calls = [(5, 9, 1, 1), (9, 11, 2, 0)]
    answer = lookup.at_time(2, 3, when, calls, [(7, 1, 1)], closing)
    assert answer == {"at": when, "category": kind, "call": owner, "prior": prior}


@pytest.mark.parametrize(
    "values",
    [
        [],
        [None],
        [0],
        [1, 2, None],
        [30_000_000, 30_000_001, 29_999_999],
        [0, 1, 2, 9, 77, 78],
    ],
)
def test_integer_and_decimal_interpolation(values):
    lookup.equal(reference.elapsed(values), decimal_copy(summary.distribution(values)))


@pytest.mark.parametrize(
    "wrong", [True, -1, 0.001, Decimal("0.0000001"), Decimal("Infinity")]
)
def test_reference_needs_exact_ns(wrong):
    with pytest.raises(ValueError):
        lookup.ns(wrong)


@pytest.mark.parametrize(
    "value,corrupt",
    [
        (None, 0),
        (1, True),
        (0, Decimal(0)),
        (["x"], []),
        ({"x": None}, {}),
        ([1, 2], [2, 1]),
    ],
)
def test_structural_comparison_requires_identical_types(value, corrupt):
    with pytest.raises(ValueError):
        lookup.equal(value, corrupt)


@pytest.mark.parametrize(
    "field",
    [
        "https://example",
        "name@domain",
        "user",
        "tid",
        "token",
        "file_path",
        "a\\b",
        "文",
        "a" * 65,
    ],
)
def test_reject_non_projection_text(field):
    with pytest.raises(ValueError):
        archive.encode({field: 1}, [])


def test_synthetic_archive_is_exclusive_and_read_only(tmp_path):
    raw, old = fixture()
    item = join.session(IDENTITY, raw, old)
    data = {**archive.META, "summary": summary.group([item])}
    plain, compressed, count = archive.encode(data, [item])
    assert gzip.decompress(compressed) == plain and count > 50
    assert archive.encode(data, [item]) == (plain, compressed, count)
    dest = tmp_path / "synthetic.jsonl.gz"
    archive.write_new(dest, compressed)
    assert archive.verify(dest, plain)
    with pytest.raises(FileExistsError):
        archive.write_new(dest, b"")
    with pytest.raises(ValueError):
        archive.verify(dest, plain + b"\n")
    assert dest.read_bytes() == compressed
