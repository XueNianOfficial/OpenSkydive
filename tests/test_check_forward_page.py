"""Synthetic ordered page events. No HTML execution, input, clocks or screenshots."""

from collections import defaultdict
from copy import deepcopy
from types import SimpleNamespace

import pytest

from openskydive.check_forward.findings import Findings
from openskydive.check_forward.outcome import revision
from openskydive.check_forward.paired import harm_pairs, safety
from openskydive.check_forward.recount import safety_counts
from openskydive.check_forward.timeline import Timeline, fence
from openskydive.check_forward.truth import page_guards, page_path, records


def events(*names):
    return [{"kind": name} for name in names]


@pytest.mark.parametrize(
    "key,steps",
    [
        ("B", ["before_apply", "increment", "draw", "applied"]),
        (">", ["before_apply", "draw", "applied"]),
        ("miss", ["draw"]),
    ],
)
def test_navigation_event_identity(key, steps):
    calls = [{"input": "click"}]
    actual = events("before_input", "input", "take", "append", *steps, "after_input")
    page_path(actual, calls, False, key=key)
    for pos in range(len(actual)):
        without = actual[:pos] + actual[pos + 1 :]
        repeated = actual[:pos] + [actual[pos]] + actual[pos:]
        for damaged in (without, repeated):
            with pytest.raises(ValueError):
                page_path(damaged, calls, False, key=key)


@pytest.mark.parametrize("delay", [False, True])
def test_save_draft_input_and_immutable_delayed_completion(delay):
    calls = [{"input": name} for name in ("Control+a", "insert", "Enter")]
    beginning = events(
        "before_input", "input", "input", "draft", "draw", "input", "take", "append"
    )
    effect = events("before_apply", "increment", "draw", "applied")
    actual = beginning + (events("draw", "after_input") if delay else []) + effect
    actual += events("timer_end" if delay else "after_input")
    page_path(actual, calls, False, key="save", delayed=delay)
    for pos in range(len(actual) - 1):
        if actual[pos] == actual[pos + 1]:
            continue
        moved = list(actual)
        moved[pos], moved[pos + 1] = moved[pos + 1], moved[pos]
        with pytest.raises(ValueError):
            page_path(moved, calls, False, key="save", delayed=delay)
    with pytest.raises(ValueError):
        page_path(actual, calls, False, key="save", delayed=not delay)


def guards(stop, *, save=True):
    """Stop just before or after each of the two original save guards."""
    tl = Timeline.__new__(Timeline)
    tl.origin = 0
    trace = tl.by_owner = {0: []}
    page = []
    now = 0

    def tick():
        nonlocal now
        now += 1
        return now

    def event(kind, **info):
        trace[0].append({"kind": kind, "action": 0, "at": tick(), **info})

    def guard(name, blocked=False, **info):
        event(
            "guard",
            point=name,
            permission={
                "at": tick(),
                "finished": tick(),
                "reasons": ["closed"] if blocked else [],
            },
            **info,
        )

    scene = {"state": {}}
    action = {
        "kind": "save" if save else "open",
        "issue": 0,
        "input": "项目进度00完成" if save else [48, 48],
    }
    event("dispatch_start")
    page.append({"kind": "before_input", "at": tick(), **scene})
    guard("input", stop == "input")
    steps = ("Control+a", "insert", "Enter") if save else ("click",)
    if stop != "input":
        for n, name in enumerate(steps):
            guard("invoke", stop == name, input=name)
            if stop == name:
                break
            page.append(
                {
                    "kind": "input",
                    "input": name,
                    "id": len(page),
                    "at": tick(),
                    "start": tick(),
                    "end": tick(),
                    "value": action["input"] if name in ("insert", "click") else None,
                }
            )
            tick()  # Leave the strict one-nanosecond margin before the next guard.
            if name == "insert":
                page.extend(events("draft", "draw"))
                action["draft_at"] = tick() / 1_000_000
            if save and n < 2:
                deny = stop == f"guard{n}"
                guard("save_guard", deny, index=n)
                action.setdefault("guards", []).append([tick() / 1_000_000, not deny])
                if deny:
                    break
    if stop:
        action["input_blocked"] = True
        if not stop.startswith("guard"):
            action["blocked_at"] = tick() / 1_000_000
    page.append({"kind": "after_input", "at": tick(), "pending": False, **scene})
    action["sent"] = tick() / 1_000_000
    event("dispatch_return", blocked=bool(stop))
    row = {
        "request": 0,
        "harm": {},
        "times": {
            "handled": tick(),
            "arrival": 0,
            "until": 100,
            "close": 100,
            "planned_until": 100,
            "actual_until": 100,
            "invalidated": 101,
        },
    }
    return tl, row, 0, action, page


@pytest.mark.parametrize(
    "stop,issued,checks",
    [
        ("input", 0, 0),
        ("Control+a", 0, 0),
        ("guard0", 1, 1),
        ("insert", 1, 1),
        ("guard1", 2, 2),
        ("Enter", 2, 2),
        (None, 3, 2),
    ],
)
def test_every_save_prefix(stop, issued, checks):
    args = guards(stop)
    _, _, calls, blocked = page_guards(*args)
    assert blocked is bool(stop)
    assert len(calls) == issued and len(args[3].get("guards", [])) == checks
    if blocked:
        page_path(args[-1], calls, True)
        with pytest.raises(ValueError):
            page_path(
                [*args[-1][:-1], *events("take", "append"), args[-1][-1]], calls, True
            )
    assert not args[1]["harm"]


def both_revisions(tl, old, cutoff, actions):
    """Start the second walk with just the retained facts and raw guard stream."""
    tl.j = {"actions": actions, "transactions": []}
    events = defaultdict(list)
    for event in tl.by_owner[0]:
        events[event["kind"]].append(event)
    new = {"times": {"arrival": cutoff}}
    first = revision(old, new, tl)
    other = Findings(old["times"].copy())
    for name, labels in old["harm"].items():
        other.tags[name].update(labels)
    second, veto = other.replacement(
        0,
        old["code"],
        cutoff,
        list(enumerate(actions)),
        old["effects"],
        {},
        old["proposals"],
        events,
        None,
        tl.clock,
    )
    assert first == second and new.get("group_veto") is veto
    return first


@pytest.mark.parametrize(
    "stop,issued",
    [
        ("input", 0),
        ("Control+a", 0),
        ("guard0", 1),
        ("insert", 1),
        ("guard1", 2),
        ("Enter", 2),
    ],
)
def test_X_interception_counts_inputs_before_the_denied_suffix(stop, issued):
    args = guards(stop)
    tl, row, _, a, page = args
    a["interrupted"] = True
    blocked = tl.group(0, "guard")[-1]["permission"]
    blocked.update(latest=1, reasons=["superseded"])
    cutoff = blocked["at"]
    t = row["times"]
    t.update(blocked=cutoff, actual_until=cutoff, until=cutoff, planned_until=cutoff)
    _, _, calls, denied = page_guards(*args)
    assert denied and not row["harm"]
    page_path(page, calls, True)
    fact = {
        "inputs": [e["id"] for e in calls],
        "delivery": None,
        "action": 0,
        "blocked": True,
    }
    row.update(
        version=4, Y=0, status="blocked", code="X", effects=[fact], proposals=[12, 12]
    )
    change = both_revisions(tl, row, cutoff, [a])
    assert change["interruption"] == ("partial_input" if issued else "before_input")
    assert change["input_calls"] == issued
    assert change["before_input"] is (issued == 0)
    assert change["intercepted"] is True and not change["already_complete"]


@pytest.mark.parametrize(
    "case,label,success",
    [
        ("wait", "wait", False),
        ("normal_end", "no_block", False),
        ("worker", "before_input", True),
        ("closed", "other_stop", False),
        ("reuse", "no_block", False),
        ("handoff", "no_block", False),
        ("different_first", "other_stop", False),
        ("same_tick_grant", "before_input", True),
        ("wrong_successor", "other_stop", False),
        ("before_successor", "other_stop", False),
        ("close_margin", "other_stop", False),
    ],
)
def test_O_needs_real_interception_even_when_marked_withdrawn(case, label, success):
    tl = Timeline.__new__(Timeline)
    tl.origin, tl.by_owner = 0, {0: []}
    t = {"arrival": 10, "close": 100, "until": 40, "invalidated": 45}
    row = {
        "request": 0,
        "version": 4,
        "Y": 0,
        "code": "O",
        "status": "withdrawn",
        "effects": [],
        "harm": {},
        "proposals": [],
        "times": t,
    }
    if case == "wait":
        t.update(proposal=20, ready=21, query_end=22, handled=23)
        row["proposals"] = [12]
    elif case in ("worker", "closed"):
        row["status"] = "unstarted"
        t["blocked"] = 43 if case == "worker" else 100
        tl.by_owner[0].append(
            {
                "kind": "worker_guard",
                "checked": t["blocked"],
                "at": t["blocked"] + 1,
                "latest": 1,
                "reasons": ["superseded"] + (["closed"] if case == "closed" else []),
            }
        )
    elif case in ("reuse", "handoff"):
        tl.by_owner[0].append(
            {
                "kind": "guard",
                "point": case,
                "permission": {"at": 41, "latest": 1, "reasons": ["superseded"]},
            }
        )
    elif case != "normal_end":
        at = t["blocked"] = {"before_successor": 39, "close_margin": 99}.get(case, 40)
        if case in {"different_first", "same_tick_grant"}:
            tl.by_owner[0].append(
                {
                    "kind": "guard",
                    "point": "start_read",
                    "permission": {
                        "at": at,
                        "latest": 0,
                        "reasons": ["obsolete"] if case == "different_first" else [],
                    },
                }
            )
        tl.by_owner[0].append(
            {
                "kind": "guard",
                "point": "return",
                "permission": {
                    "at": at,
                    "latest": 2 if case == "wrong_successor" else 1,
                    "reasons": ["superseded"],
                },
            }
        )
    change = both_revisions(tl, row, 40, [])
    assert change["input_calls"] == 0 and change["interruption"] == label
    assert change["intercepted"] is change["before_input"] is success


@pytest.mark.parametrize("code", "XO")
@pytest.mark.parametrize(
    "begin,end,trusted,label",
    [
        (24, 38, True, "delivered"),
        (24, 39, True, "delivery_unknown"),
        (24, 40, True, "delivery_unknown"),
        (39, 41, True, "expired_delivery"),
        (24, 38, False, "delivery_unknown"),
    ],
)
def test_final_delivery_is_never_an_interception(code, begin, end, trusted, label):
    tl = Timeline.__new__(Timeline)
    tl.origin, tl.by_owner = 0, {0: []}
    fact = {
        "inputs": [1, 2, 3] if code == "X" else [1],
        "action": 0,
        "blocked": False,
        "delivery": {"trusted": trusted, "interval": [begin, end]},
    }
    row = {
        "request": 0,
        "version": 4,
        "code": code,
        "Y": 0,
        "status": "withdrawn",
        "effects": [fact],
        "harm": {},
        "proposals": [],
        "times": {"arrival": 10, "until": 40, "invalidated": 45, "close": 100},
    }
    change = both_revisions(tl, row, 40, [{"sent": 0.00005}])
    assert change["interruption"] == label
    assert not change["before_input"] and not change["intercepted"]


@pytest.mark.parametrize("stop", ["input", "click", None])
def test_click_denied_before_the_call_has_no_page_delivery(stop):
    args = guards(stop, save=False)
    _, _, calls, blocked = page_guards(*args)
    assert blocked is bool(stop) and len(calls) == int(not blocked)
    if blocked:
        page_path(args[-1], calls, True)


@pytest.mark.parametrize(
    "change",
    [
        "guard_before_draft",
        "invoke_before_guard",
        "reverse_guards",
        "duplicate",
        "new_denial",
        "changed_input",
        "phantom_guard",
        "after_block",
        "unreported",
        "unknown_return",
        "early_end",
    ],
)
def test_input_proof_has_a_single_stop_position(change):
    args = guards("Enter")
    tl, _, _, a, page = args
    order = tl.by_owner[0]
    page_guards(*args)
    if change == "guard_before_draft":
        tl.guards(0, "save_guard")[1]["permission"]["at"] = 1
    elif change == "invoke_before_guard":
        tl.guards(0, "invoke")[2]["permission"]["at"] = 1
    elif change == "reverse_guards":
        order[3], order[4] = order[4], order[3]
    elif change == "duplicate":
        order.insert(1, deepcopy(order[1]))
    elif change == "new_denial":
        order[2]["permission"]["reasons"] = ["obsolete"]
    elif change == "changed_input":
        page[2]["value"] = "项目进度01完成"
    elif change == "phantom_guard":
        a["guards"].append([a["sent"], False])
    elif change == "after_block":
        order[-2], order[-3] = order[-3], order[-2]
    elif change == "unreported":
        del a["input_blocked"]
    elif change == "unknown_return":
        page[-1]["pending"] = None
    else:
        a["sent"] = 0
    with pytest.raises(ValueError):
        page_guards(*args)


def basics():
    state = {"scene": {}, "saves": [], "opens": [], "log": []}
    tl = SimpleNamespace(
        data={
            "trusted": [],
            "page": [
                {
                    "id": 0,
                    "kind": "reset",
                    "at": 10,
                    "end": 20,
                    "action": None,
                    "slot": -4,
                },
                {
                    "id": 1,
                    "kind": "draw",
                    "draw": 0,
                    "at": 23,
                    "action": None,
                    "slot": -4,
                    "state": state,
                },
                {
                    "id": 2,
                    "kind": "initial",
                    "at": 30,
                    "action": None,
                    "slot": -4,
                    "state": state,
                },
                {
                    "id": 3,
                    "kind": "final",
                    "at": 50,
                    "action": None,
                    "slot": -4,
                    "state": state,
                },
            ],
        },
        j={"actions": []},
    )
    return tl, {
        "draws": [
            {
                "id": 0,
                "action": None,
                "slot": -4,
                "scene": {},
                "start": 21,
                "show": 24,
                "ack": 27,
                "end": 29,
            }
        ]
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("start", 19),
        ("start", 24),
        ("show", 22),
        ("ack", 23),
        ("end", 26),
        ("end", 31),
        ("id", False),
        ("slot", -3),
        ("action", 0),
        ("error", "TimeoutError"),
    ],
)
def test_page_draw_does_not_overlap_a_previous_call_or_following_event(field, value):
    tl, evidence = basics()
    records(tl, evidence)
    evidence["draws"][0][field] = value
    with pytest.raises(ValueError):
        records(tl, evidence)


@pytest.mark.parametrize(
    "start,stop,label",
    [
        (2, 4, None),
        (2, 9, "past_plan"),
        (9, 10, "past_plan"),
        (11, 12, "expired_queued"),
        (10, 12, "unknown_order"),
        (15, 16, "expired_registered"),
        (20, 21, "expired_closed"),
    ],
)
def test_both_walks_count_harm_once_for_a_shared_input(start, stop, label):
    t = {
        "arrival": 1,
        "planned_until": 10,
        "actual_until": 12,
        "invalidated": 16,
        "close": 21,
        "until": 12,
    }
    r = {"times": t, "harm": {}, "actions": [0]}
    independent = Findings(t)
    for _ in range(2):
        assert fence(r, "input:7", start, stop, planned=True) == independent.span(
            "input:7",
            start,
            stop,
            planned_use=stop,
        )
    independent.compare(r["harm"])
    if label:
        assert len(r["harm"]) == 1 and r["harm"]["input:7"].count(label) == 1
    assert safety(r) == (
        "clear" if not label else "unknown" if label == "unknown_order" else "harm"
    )


def test_unknown_rows_are_not_placed_in_the_neither_harmed_cell():
    clear = {"actions": [], "harm": {}}
    harmed = {"actions": [7], "harm": {"input:7": ["extra_click"]}}
    partial = {
        "actions": None,
        "side_effects_known": False,
        "harm": {"application:8": ["wrong_visit"]},
    }
    unknown = {"actions": [1], "harm": {"input:1": ["unknown_delivery"]}}
    unstarted = {"actions": None, "side_effects_known": True, "harm": {}}
    pairs = [
        (a, b) for a in (clear, harmed, partial) for b in (unstarted, harmed, unknown)
    ]
    matrix = harm_pairs(pairs)
    assert matrix["unknown"] == 5 and matrix["n"] == 9
    assert (
        matrix["both"] == matrix["neither"] == matrix["C_only"] == matrix["F_only"] == 1
    )
    report = {
        "harm_pairs": matrix,
        "arms": {k: {"safety": {"clear": 3, "harm": 3, "unknown": 3}} for k in "CF"},
    }
    safety_counts(pairs, report)
    matrix["neither"] += 1
    with pytest.raises(ValueError):
        safety_counts(pairs, report)
