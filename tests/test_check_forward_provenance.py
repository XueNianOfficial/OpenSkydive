"""Artificial producer evidence, without a capture loop, model, CPU probe or browser."""

from types import SimpleNamespace

import pytest

from openskydive.check_forward import MS
from openskydive.check_forward.provenance import VisionAudit, check_generation, demands


def targets(case="complete"):
    """A registration, one action and a second registration. Stamps in invented milliseconds."""
    a = {
        "version": 1,
        "kind": "open",
        "goal": "B",
        "issue": 10,
        "sent": 12,
        "checks": [{"at": 20}],
    }
    changes = [[2, 1, None], [9, 1, "B"]]
    current = 1
    if case in {"blocked_save", "expired_save"}:
        a.update(kind="save", interrupted=True, checks=[])
        current = 2 if case == "expired_save" else 1
    elif case == "blocked_click":
        a.update(input_blocked=True, interrupted=True, checks=[])
    elif case == "timeout":
        a.update(timed_out=True, checks=[{"at": 19}])
    elif case == "cleanup":
        a["checks"][0]["at"] = 32
    elif case == "tie":
        a["checks"][0]["at"] = 30
    if case == "blocked_save":
        changes.append([15, 1, None])
    if case == "complete":
        changes.append([21, 1, None])
    changes.append([31, 2, None])
    j = {
        "demands": changes,
        "end": 50,
        "requests": [
            {"registered_at": 1, "invalidated_at": 30, "end": 30},
            {"registered_at": 31, "invalidated_at": None, "end": 50},
        ],
        "actions": [a],
        "readings": [
            {"entry": 0, "version_at_entry": 0, "goal_at_entry": None},
            {"entry": 5, "version_at_entry": 1, "goal_at_entry": None},
            {"entry": 11, "version_at_entry": 1, "goal_at_entry": "B"},
            {
                "entry": 24,
                "version_at_entry": 1,
                "goal_at_entry": None if case in {"complete", "blocked_save"} else "B",
            },
            {"entry": 33, "version_at_entry": 2, "goal_at_entry": None},
        ],
    }

    def guard(i, point, action):
        assert i == 0 and action == 0
        if point == "save_return":
            return {"version": current, "finished": (32 if current == 2 else 14) * MS}
        assert point == "dispatch"
        return {"finished": 8 * MS, "reasons": []}

    return SimpleNamespace(
        j=j,
        origin=0,
        clock=lambda x: x * MS,
        guard=guard,
        data={"page": []},
        by_version={1: {"request": 0, "times": {"handled": 40 * MS}}},
        events=[
            {"kind": "registered", "version": v, "at": t * MS}
            for v, t in ((1, 3), (2, 32))
        ],
    )


@pytest.mark.parametrize(
    "case",
    [
        "complete",
        "cleanup",
        "blocked_save",
        "expired_save",
        "blocked_click",
        "timeout",
        "tie",
    ],
)
def test_required_and_ignored_target_changes(case):
    tl = targets(case)
    demands(tl)
    if case in {"blocked_save", "complete"}:
        tl.j["demands"].pop(2)
        tl.j["readings"][3]["goal_at_entry"] = "B"
    else:
        tl.j["demands"].insert(2, [25, 1, None])
    with pytest.raises(ValueError):
        demands(tl)


@pytest.mark.parametrize(
    "change",
    [
        "early",
        "missing",
        "late",
        "extra",
        "wrong",
        "past_owner",
        "early_clear",
        "new_owner",
        "late_registration",
        "late_initial",
        "entry",
        "goal",
        "unobserved",
        "orphan_clear",
    ],
)
def test_no_substitution_of_demand_or_version_at_entry(change):
    tl = targets()
    d = tl.j["demands"]
    if change == "early":
        d[1][0] = 7
    elif change == "missing":
        d.pop(1)
    elif change == "late":
        d[1][0] = 11
    elif change == "extra":
        d.insert(2, [10, 1, "B"])
    elif change == "wrong":
        d[1][2] = "C"
    elif change == "past_owner":
        d[2][0] = 31
    elif change == "early_clear":
        d[2][0] = 19
    elif change == "new_owner":
        d[2][1] = 2
    elif change == "late_registration":
        d[3][0] = 33
    elif change == "late_initial":
        d[0][0] = 4
    elif change == "entry":
        tl.j["readings"][2]["version_at_entry"] = 2
    elif change == "goal":
        tl.j["readings"][2]["goal_at_entry"] = None
    elif change == "unobserved":
        d.pop()
    else:
        d.append([34, 2, None])
    with pytest.raises(ValueError):
        demands(tl)


def test_initial_demand_is_synchronous_with_registration():
    tl = targets()
    tl.events.pop(0)
    tl.data["page"] = [{"kind": "before_setup", "slot": -3, "at": 3 * MS}]
    demands(tl)
    tl.data["page"][0]["at"] = MS
    with pytest.raises(ValueError):
        demands(tl)


def refresh():
    q = [
        {
            "id": 0,
            "start": 3 * MS,
            "exit": 7 * MS,
            "after": 2 * MS,
            "reject_begin": 0,
            "reject_end": 0,
        },
        {
            "id": 1,
            "start": 21 * MS,
            "exit": 29 * MS,
            "after": 18 * MS,
            "reject_begin": 0,
            "reject_end": 1,
        },
    ]
    generations = [
        {
            "number": 1,
            "call": 0,
            "marks": 0,
            "reject_count": 0,
            "start": 4,
            "end": 5,
            "after": 2,
            "boundary": 2,
        },
        {
            "number": 2,
            "call": None,
            "marks": 0,
            "reject_count": 0,
            "start": 11,
            "end": 13,
            "after": None,
            "boundary": 12,
        },
        {
            "number": 3,
            "call": None,
            "marks": 1,
            "reject_count": 0,
            "start": 19,
            "end": 20,
            "after": 18,
            "boundary": 18,
        },
        {
            "number": 4,
            "call": 1,
            "marks": 2,
            "reject_count": 1,
            "start": 24,
            "end": 25,
            "after": 18,
            "boundary": 18,
        },
    ]
    j = {
        "generations": generations,
        "actions": [{"issue": 10, "sent": 18, "version": 4}],
        "boundaries": [
            {"phase": "issue", "at": 10, "generation": 2, "version": 4},
            {"phase": "sent", "at": 18, "generation": 3, "version": 4},
        ],
        "rejects": [{"generation": 3, "end": 23}],
        "producer_end": {"generation": 4},
    }
    audit = VisionAudit.__new__(VisionAudit)
    audit.j, audit.calls, audit.real = j, q, [(6 * MS, 1, 3 * MS)]
    return audit


def test_get_entry_refresh_then_one_refresh_per_rejection():
    v = refresh()
    v.stamps, v.floors = check_generation(v.j, v.calls)
    assert v.stamps == [5 * MS, 13 * MS, 20 * MS, 25 * MS]
    assert v.floors == [0, 2 * MS, 12 * MS, 18 * MS, 18 * MS]
    v.refreshes()
    v.real.insert(0, (2 * MS + 3, 0, 2 * MS))
    with pytest.raises(ValueError):
        v.refreshes()


@pytest.mark.parametrize(
    "n,field,value",
    [
        (0, "call", True),
        (0, "marks", 1),
        (0, "call", -1),
        (0, "reject_count", 1),
        (1, "boundary", 10),
        (1, "start", 9),
        (1, "after", 10),
        (1, "reject_count", 1),
        (2, "number", 2),
        (2, "marks", 0),
        (2, "boundary", 17),
        (2, "call", 0),
        (3, "marks", 1),
        (3, "start", 22),
        (3, "end", 30),
        (3, "call", 0),
        (3, "after", 17),
        (3, "reject_count", 0),
        (3, "reject_count", 2),
    ],
)
def test_refresh_identity_and_chronology(n, field, value):
    v = refresh()
    v.j["generations"][n][field] = value
    with pytest.raises(ValueError):
        check_generation(v.j, v.calls)


@pytest.mark.parametrize("removed", ["issue", "rejection", "mark", "last", "entry"])
def test_incomplete_freshness_history(removed):
    v = refresh()
    if removed == "issue":
        v.j["generations"].pop(1)
    elif removed == "rejection":
        v.j["generations"].pop()
        v.j["producer_end"]["generation"] -= 1
    elif removed == "mark":
        v.j["boundaries"].pop()
    elif removed == "last":
        v.j["producer_end"]["generation"] += 1
    elif removed == "entry":
        v.stamps, v.floors = check_generation(v.j, v.calls)
        v.j["generations"].pop(0)
        with pytest.raises(ValueError):
            v.refreshes()
        return
    with pytest.raises(ValueError):
        check_generation(v.j, v.calls)
