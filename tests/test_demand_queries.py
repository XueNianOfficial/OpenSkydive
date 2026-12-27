"""Invented examples of attribution, strict edges, missing outcomes and pairing."""

from copy import deepcopy
from itertools import product

import pytest

from openskydive.demand import archive, queries, summary, timeline

MS = timeline.MS


def window(*, start=1, get=8, horizon=12, other=()):
    starts = [0, start, 4 * MS, 14 * MS]
    stop = timeline.events(
        [timeline.Call(get * MS, 15 * MS, 0, 0)],
        list(other),
        [],
        20 * MS,
    )
    return timeline.intervals(
        {1: 0}, starts, [0, 3 * MS, 10 * MS, 18 * MS], stop, horizon
    )


def test_attribution_requires_own_anchor_unique_get_and_next_frame():
    w = window()
    hit = queries.intersection(w, 1, 0, 2)
    assert hit == {
        "marked": True,
        "initial_only": True,
        "near_covered": True,
        "anchor_covers_cross": True,
        "any_covers_cross": True,
        "other_covers_cross": False,
        "match": True,
    }
    later = queries.intersection(w, 1, 0, 3)
    assert later["anchor_covers_cross"] and not later["match"]
    foreign = queries.intersection(w, 2, 0, 3)
    assert foreign["other_covers_cross"] and not foreign["match"]
    assert not queries.intersection(w, 1, 1, 2)["match"]
    assert not queries.intersection(w, 1, 0, None)["match"]
    assert not queries.intersection(w, 1, 0, 4)["anchor_covers_cross"]


@pytest.mark.parametrize(
    ("get", "extra", "causes", "matched"),
    [
        (11, (), ["get"], True),
        (12, (), ["get", "cap"], False),
        (13, (), ["cap"], False),
        (11, (11,), ["get", "reject"], False),
        (12, (12,), ["get", "reject", "cap"], False),
        (11, (10,), ["reject"], False),
        (10, (11,), ["get"], True),
    ],
)
def test_first_get_ties_and_expiry(get, extra, causes, matched):
    w = window(get=get, other=[(t * MS, 1, 3) for t in extra])
    assert [e[0] for e in w["marks"][1]["causes"]] == causes
    assert queries.intersection(w, 1, 0, 2)["match"] is matched


def test_one_nanosecond_before_limit_counts():
    before = timeline.events(
        [timeline.Call(12 * MS - 1, 12 * MS, 0, 0)], [], [], 20 * MS
    )
    w = timeline.intervals({1: 0}, [0, 0], [0, 12 * MS], before, 12)
    assert queries.intersection(w, 1, 0, 2)["match"]
    assert not queries.timely(None)
    assert queries.timely(30 * MS - 1)
    assert not queries.timely(30 * MS)
    assert not queries.timely(30 * MS + 1)


def test_inverse_design_and_pairing():
    rows = list(archive.design())
    assert len(rows) == 24
    assert [(r[2], r[3]) for r in rows[:12]] == [(r[2], r[3]) for r in rows[:11:-1]]
    assert rows[:4] == [
        ("rpage01", 1, 17, "H"),
        ("rpage02", 1, 17, "P4"),
        ("rpage03", 1, 18, "P4"),
        ("rpage04", 1, 18, "H"),
    ]
    assert rows[-1] == ("rpage24", 2, 17, "H")


@pytest.fixture
def navigated():
    row = {
        "queries": [
            {
                "first_action": 0,
                "action_end": 2,
                "start": 15,
                "end": 60,
                "version": 3,
                "ready": 25,
                "first_command": 0,
                "command": 0,
                "proposal": 0,
                "displaced": False,
            }
        ],
        "commands": [{"version": 3, "seq": 1, "start": 22, "end": 24, "proposal": 0}],
        "actions": [
            {
                "version": 3,
                "kind": "page",
                "seq": 1,
                "issue": 25,
                "sent": 26,
                "checks": [{"seq": 2, "at": 30, "verdict": "accept"}],
            },
            {
                "version": 3,
                "kind": "open",
                "seq": 2,
                "issue": 31,
                "sent": 38,
                "checks": [{"seq": 3, "at": 52, "verdict": "accept"}],
            },
        ],
        "outcomes": [
            {
                "queries": [
                    {
                        "index": 0,
                        "action_end": 2,
                        "opens": ["A"],
                        "window": "A",
                        "events": [{"outcome": "applied"}, {"outcome": "applied"}],
                    }
                ]
            }
        ],
    }
    return row


def test_keep_first_step_and_open_acceptance_separate(navigated):
    passed, clocks = queries.navigation(navigated, 0, "A")
    assert passed
    assert clocks == {
        "first_issue": 25 * MS,
        "open_issue": 31 * MS,
        "open_return": 38 * MS,
        "accept": 52 * MS,
        "end": 60 * MS,
    }
    assert queries.predecessor(navigated, 1) == 3
    q = navigated["queries"][0]
    assert queries.decision(navigated, q, {"seq": 1}, None, False) is None


@pytest.mark.parametrize(
    "case",
    ["extra_visit", "wrong_visit", "wrong_window", "ignored", "retry", "wrong_page"],
)
def test_keep_failures_in_denominator(navigated, case):
    result = navigated["outcomes"][0]["queries"][0]
    match case:
        case "extra_visit":
            result["opens"].append("A")
        case "wrong_visit":
            result["opens"] = ["B"]
        case "wrong_window":
            result["window"] = "B"
        case "ignored":
            result["events"][1]["outcome"] = "ignored"
        case "retry":
            navigated["actions"][1]["checks"][0]["verdict"] = "retry"
        case "wrong_page":
            navigated["actions"][0]["checks"][0]["verdict"] = "retry"
    passed, clocks = queries.navigation(navigated, 0, "A")
    assert not passed and clocks["first_issue"] == 25 * MS
    assert (clocks["accept"] is None) == (case == "retry")


def test_missing_dispatch_and_previous_final_read(navigated):
    navigated["queries"][0]["action_end"] = 0
    navigated["outcomes"][0]["queries"][0].update(action_end=0, opens=[], events=[])
    passed, clocks = queries.navigation(navigated, 0, "A")
    assert not passed
    assert clocks == {
        "first_issue": None,
        "open_issue": None,
        "open_return": None,
        "accept": None,
        "end": 60 * MS,
    }
    navigated["attempts"] = [
        {"kind": "navigate", "reason": "ready", "at": 25, "seq": 1, "owner": 3}
    ]
    assert queries.predecessor(navigated, 1) == 1
    navigated["attempts"] *= 2
    with pytest.raises(ValueError, match="ambiguous"):
        queries.predecessor(navigated, 1)


def test_save_predecessor_covers_all_termination_paths():
    row = {
        "transactions": [{"ordinal": None, "seq": 9}],
        "actions": [{"kind": "save", "seq": 9, "draft_seq": 10, "checks": []}],
    }
    assert queries.predecessor(row, 0) == 9
    row["transactions"][0]["ordinal"] = 0
    assert queries.predecessor(row, 0) == 10
    row["actions"][0]["checks"] = [{"seq": 11}, {"seq": 12}]
    assert queries.predecessor(row, 0) == 12
    row["actions"][0]["seq"] = 8
    with pytest.raises(ValueError, match="predecessor"):
        queries.predecessor(row, 0)


def test_replacement_clocks_and_displacement_do_not_exchange(navigated):
    q = navigated["queries"][0]
    first = {"seq": 10}
    replacement = {"seq": 1, "after": 24.5, "end": 24.6}
    q["displaced"] = True
    assert queries.decision(navigated, q, first, replacement, False) is None
    with pytest.raises(ValueError, match="original replacement"):
        queries.decision(navigated, q, first, None, False)
    q.update(displaced=False, command=1)
    navigated["commands"][0].update(version=2, seq=10)
    navigated["commands"].append(
        {
            "version": 3,
            "purpose": "change_before_click",
            "start": 24.7,
            "end": 24.8,
            "seq": 1,
            "proposal": 0,
        }
    )
    navigated["requests"] = [
        {},
        {},
        {"purpose": "change_before_click", "submitted_at": 24.25},
    ]
    assert queries.decision(navigated, q, first, replacement, True) == 24_250_000
    with pytest.raises(ValueError, match="original read"):
        navigated["actions"][0]["seq"] = 10
        queries.decision(navigated, q, first, replacement, True)


def test_distribution_keeps_missing_and_interpolates_once():
    assert summary.distribution([None, None]) == {
        "n": 2,
        "measured": 0,
        "under_30_ms": 0,
        "p50_ms": None,
        "p95_ms": None,
    }
    assert summary.distribution([30 * MS, None, 30 * MS - 1]) == {
        "n": 3,
        "measured": 2,
        "under_30_ms": 1,
        "p50_ms": 29.9999995,
        "p95_ms": 29.99999995,
    }
    assert summary.distribution([15])["p95_ms"] == 0.000015
    for v in (-1, True, 1.5):
        with pytest.raises(ValueError):
            summary.distribution([v])


def test_pairs_do_not_collapse_reused_run_names():
    q = {
        "condition": "refuse",
        "job": 1,
        "position": 0,
        "reread": "none",
        "route": ["open"],
        "target": "A",
    }
    sessions = [
        {
            "session": 0,
            "wave": wave,
            "layout": 4,
            "run": "s02",
            "arm": arm,
            "queries": [q.copy()],
        }
        for arm, wave in product(("H", "P4"), (1, 2))
    ]
    paired = summary.pairs(sessions)
    assert list(paired) == [(1, 4, "s02", 1, 0), (2, 4, "s02", 1, 0)]
    with pytest.raises(ValueError, match="missing"):
        summary.pairs(sessions[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        summary.pairs([*sessions, sessions[-1]])
    for k, alter in [
        ("condition", "clean"),
        ("reread", "revision"),
        ("target", "B"),
        ("route", ["page", "open"]),
    ]:
        modified = deepcopy(sessions)
        modified[-1]["queries"][0][k] = alter
        with pytest.raises(ValueError, match="differing"):
            summary.pairs(modified)
    assert summary.matrix(product([True, False], repeat=2)) == {
        "both": 1,
        "H_only": 1,
        "P4_only": 1,
        "neither": 1,
    }
    with pytest.raises(ValueError):
        summary.matrix([(True, 0)])


def test_exclusive_gzip_and_corrupt_content(tmp_path):
    file = tmp_path / "result.jsonl.gz"
    payload = archive.contents({"n": 1}, [{"x": [1, None, False]}])
    archive.write_new(file, payload)
    prior = file.read_bytes()
    archive.verify(file, payload)
    with pytest.raises(FileExistsError):
        archive.write_new(file, b"wrong")
    assert file.read_bytes() == prior
    with pytest.raises(ValueError):
        archive.verify(file, payload + b"\n")
    with pytest.raises(ValueError, match="compressed Reader"):
        list(archive.read(file))
