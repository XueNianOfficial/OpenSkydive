"""Constructed live journal prefixes. All scores are constants; no model is loaded."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from openskydive.check_forward import MS
from openskydive.check_forward.ledger import VISIBLE
from openskydive.check_forward.policy import PolicyAudit
from openskydive.check_forward.visible import (
    inspect_ticket,
    prefix,
    revision,
    snapshot,
    verify_validations,
)


def journal():
    """A cached draft, one WAIT, a cached accepted result and a concurrent publication."""
    captures = [{"seq": n, "start": 10 * n, "end": 10 * n + 1} for n in range(1, 10)]
    observations = []
    for n, source in enumerate([1, 2, 3, 3, 5, 6, 6, 8, 9], 1):
        generation = int(n >= 3) + int(n >= 5) + int(n >= 6)
        row = {
            "seq": n,
            "source": source,
            "source_start": 10 * source,
            "reason": "normal" if source == n else "cache",
            "entry_seq": n,
            "entry": 10 * n + 1,
            "start": 10 * n + 1.5,
            "end": 10 * n + 2,
            "published_at": 10 * n + 3,
            "signal_closing": False,
            "generation": generation,
            "signal_generation": generation,
        }
        if n == source:
            row["scores"] = [0.0] * 29
            row["scores"][13] = 0.75
        observations.append(row)
    reads = [
        {
            "seq": 4,
            "source": 3,
            "min_seq": 0,
            "generation": 1,
            "after": 24,
            "boundary": 24,
            "start": 25,
            "end": 44,
        },
        {
            "seq": 5,
            "source": 5,
            "min_seq": 4,
            "generation": 2,
            "after": 46,
            "boundary": 46,
            "start": 47,
            "end": 54,
        },
        {
            "seq": 7,
            "source": 6,
            "min_seq": 5,
            "generation": 3,
            "after": 46,
            "boundary": 46,
            "start": 56,
            "end": 74,
        },
    ]
    a = {
        "version": 4,
        "kind": "save",
        "goal": "A",
        "seq": 2,
        "issue": 23,
        "sent": 46,
        "draft_at": 45,
        "draft_seq": 4,
        "checks": [
            {"seq": 5, "at": 55, "raw": [0.0, 1.0, 0.0], "verdict": "wait"},
            {
                "seq": 7,
                "at": 77,
                "raw": [1.0, 0.0, 0.0],
                "verdict": "accept",
                "mismatch": 0.125,
            },
        ],
    }
    d = {
        "version": 4,
        "ordinal": 0,
        "queued": 79,
        "start": 79.5,
        "worker_start": 80.5,
        "computed": 83,
        "worker_end": 84,
        "gate_logits": [0.0, 1.0],
        "candidate_logits": [0.0] * 12 + [1.0],
        "end": 87,
        "result": "committed",
        "duplicate": "obsolete",
        "duplicate_end": 88,
        "receipt_publication_schema": "openskydive.online.v1",
        "live_producer_end": False,
    }
    tx = {
        "ordinal": 0,
        "goal": "A",
        "seq": 2,
        "version": 4,
        "receipt_at": 78,
        "delivery": d,
    }
    j = {
        "run": "fabricated",
        "format": "openskydive.online.v1",
        "publication": True,
        "publication_lifecycle": True,
        "actions": [a],
        "transactions": [tx],
        "readings": observations,
        "reads": reads,
        "commands": [
            {"version": 1, "purpose": "init"},
            {"version": 2, "purpose": "init"},
            {"version": 3, "purpose": "init"},
            {"version": 4, "purpose": "pause"},
            {"version": 4, "purpose": "select"},
            {"version": 4, "purpose": "receipt"},
            {"version": 5, "purpose": "resume"},
        ],
        "requests": [
            {
                "version": i,
                "submitted_at": begin,
                "registered_at": begin + 0.25,
                "invalidated_at": end,
                "end": end,
            }
            for i, begin, end in [
                (1, 1, 2),
                (2, 2, 3),
                (3, 3, 4),
                (4, 4, 90),
                (5, 90, None),
            ]
        ],
        "boundaries": [
            {"phase": "issue", "version": 4, "at": 23, "generation": 1},
            {"phase": "sent", "version": 4, "at": 46, "generation": 2},
        ],
        "receipts": [{"start": 75, "end": 76, "mismatch": 0.125}],
        "producer_end": {
            "closing_at": 95,
            "drained_at": 100,
            "generation": 3,
            "latest": 9,
            "unpublished": [],
        },
    }
    events = [
        {
            "kind": "validation",
            "action": 0,
            "id": n + 6,
            "version": 4,
            "revision": 10,
            "at": ms * MS + 1,
            "journal_at": ms,
            "terminal": False,
            "visible": {
                "requests": 4,
                "actions": 1,
                "boundaries": 2,
                "readings": 7 + n,
                "reads": 3,
                "receipts": 1,
                "captures": 7,
            },
        }
        for n, ms in enumerate((80, 85))
    ]
    return j, captures, tx, events


def test_live_ticket_matches_original_contract_twice_with_a_new_publication():
    from openskydive.recall.verified import ONLINE_PUBLICATION, Ticket, _validate

    j, captures, tx, events = journal()
    untouched = deepcopy([j, captures, tx, events])
    assert revision(j, 4) == 10
    assert revision(j, 5) == 13
    ticket = Ticket(j["run"], 4, 0, "A")
    proofs = []
    for n, event in enumerate(events):
        live = snapshot(j, captures, tx, event)
        assert set(event["visible"]) == set(VISIBLE)
        assert live["requests"][-1]["invalidated_at"] is None
        assert "end" not in live["requests"][-1] and "producer_end" not in live
        assert len(live["captures"]) == 7 and len(live["readings"]) == n + 7
        assert live["readings"][-1]["seq"] == 7 + n
        scores, proof, lifecycle = _validate(
            live, ticket, event["journal_at"], ONLINE_PUBLICATION
        )
        reason, other = inspect_ticket(live, tx)
        assert lifecycle is reason is None and len(proof) == len(other) == 3
        assert scores.tolist() == live["readings"][5]["scores"]
        proofs.append((proof, other))
    assert proofs[0] == proofs[1]
    verify_validations(j, captures, tx, events)
    assert untouched == [j, captures, tx, events]


@pytest.mark.parametrize(
    "n,allowed",
    [
        (-1, False),
        (0, False),
        (1, True),
        (2, True),
        (3, True),
        (4, False),
        (5, False),
        (True, False),
    ],
)
def test_equal_stamp_count_is_the_boundary(n, allowed):
    rows = [5, 6, 6, 7]
    if allowed:
        assert prefix(rows, n, int, 6, 6) == rows[:n]
    else:
        with pytest.raises(ValueError):
            prefix(rows, n, int, 6, 6)


@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize(
    "name", [*VISIBLE, "revision", "terminal", "version", "action", "instant", "shape"]
)
def test_validation_cannot_borrow_the_other_prefix(name, which):
    j, captures, tx, events = journal()
    e = events[which]
    if name in VISIBLE:
        e["visible"][name] -= 1
    elif name == "shape":
        e["visible"]["future"] = 0
    elif name == "instant":
        e["journal_at"] = 78 if which == 0 else 88
    else:
        e[name] = True if name == "terminal" else e[name] + 1
    with pytest.raises(ValueError):
        verify_validations(j, captures, tx, events)


@pytest.mark.parametrize(
    "change",
    [
        "close",
        "entry_id",
        "late_signal",
        "after_visible",
        "future_capture",
        "frozen_capture",
        "generation",
        "min_seq",
        "source",
        "wrong_compare",
        "duplicate_compare",
        "late_compare",
        "missing_gate",
        "no_candidate",
        "first_only",
        "time_travel",
        "duplicate_event",
        "late_invalidation",
        "wrong_schema",
        "fake_gate",
        "repeated_read",
        "interrupted",
    ],
)
def test_broken_live_proof_is_not_a_committed_save(change):
    j, captures, tx, events = journal()
    d = tx["delivery"]
    if change == "close":
        j["readings"][5]["signal_closing"] = True
    elif change == "entry_id":
        j["readings"][6]["entry_seq"] = 6
    elif change == "late_signal":
        j["readings"][6]["published_at"] = 74.1
    elif change == "after_visible":
        j["readings"][7]["published_at"] = 86
    elif change == "future_capture":
        events[0]["visible"]["captures"] = 8
    elif change == "frozen_capture":
        events[1]["visible"]["captures"] = 8
    elif change == "generation":
        j["readings"][5]["signal_generation"] = 4
    elif change == "min_seq":
        j["reads"][-1]["min_seq"] -= 1
    elif change == "source":
        j["reads"][-1]["source"] -= 1
    elif change == "wrong_compare":
        j["receipts"][0]["mismatch"] = 0.25
    elif change == "duplicate_compare":
        j["receipts"] *= 2
        for event in events:
            event["visible"]["receipts"] = 2
    elif change == "late_compare":
        j["receipts"][0]["end"] = 77.001
    elif change == "missing_gate":
        del d["gate_logits"]
    elif change == "no_candidate":
        del d["candidate_logits"]
    elif change == "first_only":
        events.pop()
    elif change == "time_travel":
        events[1]["journal_at"] = events[0]["journal_at"] - 0.1
        events[1]["visible"]["readings"] = 7
    elif change == "duplicate_event":
        events[1]["id"] = events[0]["id"]
    elif change == "late_invalidation":
        j["requests"][3]["invalidated_at"] = 82
    elif change == "wrong_schema":
        j["publication_lifecycle"] = False
    elif change == "fake_gate":
        events.clear()
    elif change == "repeated_read":
        j["reads"][1] = j["reads"][0]
    elif change == "interrupted":
        j["actions"][0]["interrupted"] = True
    with pytest.raises(ValueError):
        verify_validations(j, captures, tx, events)


@pytest.mark.parametrize(
    "reason", ["interrupted", "not_accepted", "foreground", "verdict"]
)
def test_rejections_have_an_observed_reason_and_no_gate(reason):
    from openskydive.recall.verified import (
        ONLINE_PUBLICATION,
        Rejected,
        Ticket,
        _validate,
    )

    j, captures, tx, events = journal()
    a = j["actions"][0]
    if reason == "interrupted":
        a["interrupted"] = True
    elif reason == "not_accepted":
        a["checks"][-1]["verdict"] = "retry"
    elif reason == "foreground":
        j["readings"][2]["scores"][14] = 0.5
    else:
        a["checks"][0]["raw"] = [0.0, 0.0, 1.0]
    d = tx["delivery"]
    for key in (
        "worker_start",
        "computed",
        "worker_end",
        "gate_logits",
        "candidate_logits",
    ):
        del d[key]
    d["result"] = reason
    live = snapshot(j, captures, tx, events[0])
    with pytest.raises(Rejected, match=reason):
        _validate(live, Ticket(j["run"], 4, 0, "A"), 80, ONLINE_PUBLICATION)
    verify_validations(j, captures, tx, events[:1])
    d["result"] = "committed"
    with pytest.raises(ValueError):
        verify_validations(j, captures, tx, events[:1])


def delivery_fixture(case):
    j, captures, tx, events = journal()
    d = tx["delivery"]
    row = {
        "version": 4,
        "request": 0,
        "target": "A",
        "effects": [{"write": ["A", "项目进度00完成"]}],
        "times": {"handled": 89 * MS, "invalidated": 90 * MS},
        "harm": {},
    }
    observations = {o["seq"]: o for o in j["readings"]}
    gates = [
        {
            "start": 81 * MS,
            "end": 82 * MS,
            "input": observations[6]["scores"],
            "logits": d["gate_logits"],
        }
    ]
    register = [{"kind": "registered"}]
    admission = [
        {
            "id": 5,
            "at": 80 * MS - 1,
            "action": 0,
            "permission": {"at": 80 * MS - 3, "finished": 80 * MS - 2, "reasons": []},
        }
    ]
    publish = [
        {
            "id": 8,
            "at": 86 * MS,
            "action": 0,
            "permission": {"at": 86 * MS - 2, "finished": 86 * MS - 1, "reasons": []},
        }
    ]
    discarded = []
    if case == "queued":
        d["result"] = "obsolete"
        publish[0]["permission"]["reasons"] = ["superseded"]
        discarded.append({"id": 9, "at": 86 * MS + 1, "action": 0})
    elif case == "registered":
        d["result"] = "obsolete"
        events.pop()
        j["requests"][3]["invalidated_at"] = 82
        row["times"]["invalidated"] = 82 * MS
        publish.clear()
    elif case == "rejected":
        events.pop()
        publish.clear()
        d["result"] = "visual_gate"
        d["gate_logits"][:] = [1.0, 0.0]
        for key in ("computed", "worker_end", "candidate_logits"):
            del d[key]
    groups = {"validation": events, "discard_candidate": discarded}
    guards = {"commit": publish, "delivery": admission}
    audit = PolicyAudit.__new__(PolicyAudit)
    audit.tl = SimpleNamespace(
        clock=lambda ms: int(ms * MS),
        events=register + [{"kind": "other"}] * 10,
        guards=lambda i, point, **kw: guards[point],
        group=lambda i, kind: groups[kind],
    )
    audit.models, audit.vision = (
        {"gate": gates},
        SimpleNamespace(observations=observations),
    )
    audit.j, audit.previous, audit.steps, audit.gates = j, None, [], []
    return audit, row, captures, tx, groups, guards


@pytest.mark.parametrize("case", ["committed", "queued", "registered", "rejected"])
def test_only_a_retained_candidate_can_advance_delta(case):
    audit, row, captures, tx, groups, _ = delivery_fixture(case)
    audit.delivery(row, 0, tx["delivery"])
    verify_validations(audit.j, captures, tx, groups["validation"])
    assert row["committed"] is (case == "committed")
    assert ("commit" in row["times"]) is row["committed"]
    assert ("revalidation" in row["times"]) is (case in {"committed", "queued"})
    assert len(audit.steps) == int(case != "rejected") and len(audit.gates) == 1
    if audit.steps:
        assert audit.steps[0]["advance"] is row["committed"]


@pytest.mark.parametrize(
    "change",
    [
        "missing_discard",
        "early_discard",
        "wrong_result",
        "wrong_duplicate",
        "bypassed",
        "early_publish",
        "early_revalidation",
        "worker_after_end",
        "second_revision",
        "duplicate_guard",
    ],
)
def test_denied_candidate_must_be_accounted_for_in_order(change):
    audit, row, _, tx, groups, guards = delivery_fixture("queued")
    d = tx["delivery"]
    if change == "missing_discard":
        groups["discard_candidate"].clear()
    elif change == "early_discard":
        groups["discard_candidate"][0]["at"] = 85 * MS
    elif change == "wrong_result":
        d["result"] = "committed"
    elif change == "wrong_duplicate":
        d["duplicate"] = "committed"
    elif change == "bypassed":
        guards["delivery"].clear()
    elif change == "early_publish":
        guards["commit"][0]["permission"]["at"] = 84 * MS
    elif change == "early_revalidation":
        groups["validation"][1]["journal_at"] = 83
    elif change == "worker_after_end":
        d["worker_end"] = 88
    elif change == "second_revision":
        groups["validation"][1]["revision"] += 1
    else:
        guards["commit"] *= 2
    with pytest.raises(ValueError):
        audit.delivery(row, 0, d)
