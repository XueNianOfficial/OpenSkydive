"""Artificial damaged ledgers and scratch archives. Never open a study output directory."""

import gzip
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from openskydive.check_forward import ADDENDUM, DESIGN, FORMAT, MS
from openskydive.check_forward import release as pub
from openskydive.check_forward.audit import lost, summarize, unverified
from openskydive.check_forward.disclosure import (
    WINDOW,
    Clock,
    duration,
    integer,
    note,
    number,
    partial_page,
    sha,
    value_or_xy,
    vector,
)
from openskydive.check_forward.plan import PINS, anchored, plan, schedule, sessions
from openskydive.check_forward.projection import projected
from openskydive.check_forward.rebuild import T0, Rebuild, components, recover
from openskydive.check_forward.store import digest, fingerprint, read, stable, write

BASE = 3_456_789_123_456_789
SECRET = "private-fixture-never-release"


def first():
    spec = plan()
    return spec, next(sessions(spec))


def test_relative_clock_uses_an_exact_integer_translation():
    before = BASE - 123_456_789
    clock = Clock(BASE, before)
    rebuilt = object.__new__(Rebuild)
    rebuilt.offset = clock.offset
    assert clock.host(BASE) == 0
    assert clock.journal(0) == -123_456_789
    assert clock.journal(1.000001) == -122_456_788
    assert clock.relative(123_456_790) == 1
    assert rebuilt.ms(-122_456_788) == 1.000001
    assert rebuilt.ms(1) == 123.45679
    assert clock.host(None) is clock.journal(None) is rebuilt.ms(None) is None
    assert duration(-WINDOW) == -WINDOW and duration(WINDOW) == WINDOW
    assert integer(2**53 - 1) == 2**53 - 1
    for callback, arg in (
        (clock.journal, 0.0000001),
        (clock.host, 1.0),
        (clock.host, True),
        (clock.host, 0),
        (clock.relative, False),
        (clock.relative, BASE),
        (rebuilt.ms, clock.offset - 1),
        (duration, WINDOW + 1),
        (duration, -WINDOW - 1),
        (duration, True),
        (integer, 2**53),
        (integer, -(2**53)),
    ):
        with pytest.raises(ValueError):
            callback(arg)


@pytest.mark.parametrize(
    "rejected",
    [
        {"pId": 7},
        {"thread_id": 1},
        {"tId": 2},
        {"Mask": 0},
        {"raw": {"affinity": [1]}},
        {"data": [{"Origin_NS": 0}]},
        {"TiCket": {}},
        {"traceback": []},
        {"command_line": []},
        {"runtime": "fixture"},
        {"token": None},
        {0: False},
        "file:local",
        "https:site",
        "A:\\fixture",
        "dir/file",
        "A\x00B",
        "<tag>",
        "a>b",
        "A&B",
        "a\nb",
        "x" * 91,
        "-".join("0" * width for width in (8, 4, 4, 4, 12)),
        "Bearer example",
        "github_pat_fixture",
        "--user-data-dir",
        2**53,
        float("nan"),
        float("inf"),
        b"image",
    ],
)
def test_private_keys_and_nonportable_values_are_vetoed(rejected):
    with pytest.raises(ValueError):
        pub.privacy({"safe": [rejected]})


def test_positive_field_selection_precedes_the_veto():
    pub.privacy(
        {">": ">", "labels": ["A", "项目进度09完成", "application:2"], "at": -345}
    )
    assert value_or_xy([0, 575]) == [0, 575]
    assert note("项目进度09完成") == "项目进度09完成"
    digest_text = "a" * 64
    assert sha(digest_text) == digest_text
    for fn, value in (
        (value_or_xy, [-1, 0]),
        (value_or_xy, [960, 0]),
        (value_or_xy, [0, 576]),
        (note, SECRET),
        (note, "项目进度10完成"),
        (note, "项目进度07完成 "),
        (sha, "A" * 64),
        (sha, digest_text[:-1]),
        (sha, "0" * 65),
        (number, True),
        (number, float("inf")),
        (number, 1_000_001),
        (lambda v: vector(v, 3), [0, 1]),
    ):
        with pytest.raises(ValueError):
            fn(value)


def insertion(serial, item):
    return {
        "serial": serial,
        "item": asdict(item),
        "wake": item.due,
        "inserted": item.due + 1,
        "notified": item.due + 2,
        "notify_end": item.due + 3,
    }


def damaged(anchored_times):
    """An interrupted D and R, with an incorrect write, a wrong visit and a repeat visit."""
    spec, session = first()
    agenda, _ = schedule(spec, session)
    events, page, actions, commands, calls = [], [], [], [], []
    setup, d, r = tuple(anchored(agenda, BASE))[:3]
    deliveries = [insertion(0, setup)]
    for i, item in enumerate((d, r)):
        t = item.due + 1
        deliveries.append(insertion(i + 1, item))
        version = 4 + i
        for stage in ("received", "registered", "acquire"):
            events.append(
                {"kind": stage, "id": len(events), "request": i, "version": version}
            )
            if stage != "acquire":
                events[-1].update(serial=i + 1, slot=0)
        commands.append({"version": version})
        calls.append({"id": i, "request": i})
        events.append({"kind": "command", "id": len(events), "request": i, "index": i})
        first_action = len(actions)
        for j in range(i + 1):
            k = len(actions)
            kind = "open" if i else "save"
            actions.append({"version": version, "kind": kind})
            events.append(
                {
                    "kind": "guard",
                    "point": "dispatch",
                    "operation": kind,
                    "id": len(events),
                    "request": i,
                    "action": k,
                    "permission": {
                        "owner": version,
                        "version": version,
                        "request": i,
                        "latest": i,
                        "stopped": False,
                        "reasons": [],
                    },
                }
            )
            events.append(
                {"kind": "dispatch_start", "id": len(events), "request": i, "action": k}
            )
            start = t + (j + 1) * MS
            page.append(
                {
                    "kind": "input",
                    "slot": 0,
                    "action": k,
                    "id": len(page),
                    "at": start,
                    "start": start + 1,
                    "end": start + 2,
                    "input": "click" if i else "Enter",
                    "value": [64, 96] if i else None,
                    "error": SECRET,
                    "state": {"private": SECRET},
                }
            )
            page.append(
                {
                    "kind": "increment",
                    "slot": 0,
                    "action": k,
                    "id": len(page),
                    "at": start + 5,
                    "before": start + 4,
                    "index": j,
                    "effect": "opens" if i else "saves",
                    "value": ("C" if j else "L") if i else ["I", "项目进度00完成"],
                    "traceback": SECRET,
                }
            )
        events.append(
            {
                "kind": "handled",
                "id": len(events),
                "request": i,
                "version": version,
                "first": first_action,
                "last": len(actions),
            }
        )
    return {
        "ready": True,
        "t0": BASE if anchored_times else None,
        "deliveries": deliveries,
        "events": events,
        "journal": {"actions": actions, "commands": commands},
        "page": page,
        "calls": calls,
        "trace": SECRET,
    }


def partial(folder, anchored_times=True, *, raw=None, tl=None):
    spec, session = first()
    raw = damaged(anchored_times) if raw is None else raw
    unclaimed, sender = [], {}
    rows = lost(
        schedule(spec, session)[1],
        "page",
        folder,
        raw,
        tl,
        unclaimed=unclaimed,
        sender=sender,
    )
    summary = {
        "name": session[0] + session[3],
        "stage": "page",
        "supervision": False,
        "verified": False,
        "t0": raw["t0"],
        "rows": rows,
        "unclaimed": unclaimed,
        "sender": sender,
        "failure": SECRET,
    }
    return projected(spec, session, summary)


@pytest.mark.parametrize("anchored_times", [False, True])
def test_partial_facts_keep_identity_but_never_credit(tmp_path, anchored_times):
    public = partial(tmp_path, anchored_times)
    pub.privacy(public)
    assert SECRET.encode() not in stable(public) and str(BASE).encode() not in stable(
        public
    )
    assert "events" not in public and "frames" not in public and "cost" not in public
    assert not public["unclaimed"]
    assert len(public["rows"]) == 20
    d, r = public["rows"][:2]
    assert d["harm"] == {"application:0": ["wrong_write"]}
    assert r["harm"] == {
        "application:1": ["wrong_visit"],
        "application:2": ["extra_visit"],
    }
    assert all(x["status"] == "unknown" for x in (d, r))
    assert all(x["status"] == "not_arrived" for x in public["rows"][2:])
    assert all(x["sender_prefix"] == 3 for x in public["rows"])
    assert public["sender"]["anchored"] is anchored_times
    assert [e["serial"] for e in public["sender"]["releases"]] == [0, 1, 2]
    assert public["sender"]["releases"][1]["inserted"] == 160 * MS + 1
    assert d["seen"]["registration"] == {"id": 1, "slot": 0, "serial": 1, "version": 4}
    assert not any(
        x["Y"] or x["T_a"] or x["T_d"] or x["side_effects_known"]
        for x in public["rows"]
    )
    assert d["actions"] is r["eligible"] is None
    assert d["seen"]["inputs"] == [0] and r["seen"]["increments"] == [3, 5]
    assert [e["action"] for e in r["seen"]["dispatches"]] == [1, 2]
    item = d["seen"]["page"][0]
    if anchored_times:
        assert d["times"] == {"arrival": 160 * MS + 1, "d": 160 * MS}
        assert item["start"] == 161 * MS + 2
    else:
        assert not d["times"] and not {"at", "start", "end"} & item.keys()
    result = recover(*first(), public)
    assert result["verified"] is result["supervision"] is False
    assert public["has_origin"] is anchored_times
    assert result["t0"] == (T0 if anchored_times else None)
    assert stable(projected(*first(), result)) == stable(public)


@pytest.mark.parametrize(
    "path,value",
    [
        (("rows", 0, "harm"), {}),
        (("rows", 1, "harm"), {"application:1": ["wrong_visit"]}),
        (("rows", 0, "status"), "not_launched"),
        (("rows", 0, "status"), "correct"),
        (("rows", 0, "seen", "inputs"), []),
        (("rows", 0, "seen", "commands"), [0, 0]),
        (("rows", 0, "seen", "page", 0, "slot"), 1),
        (("rows", 0, "seen", "page", 1, "action"), 1),
        (("rows", 0, "seen", "page", 0, "input"), "click"),
        (("rows", 0, "seen", "page", 0, "pid"), 7),
        (("rows", 0, "seen", "page", 0, "end"), 0),
        (("rows", 1, "seen", "page", 1, "before"), WINDOW),
        (("rows", 1, "seen", "calls"), [0]),
        (("rows", 0, "seen", "received"), []),
        (("rows", 0, "seen", "registration", "slot"), False),
        (("rows", 0, "seen", "registration", "serial"), 2),
        (("rows", 0, "seen", "registration", "id"), 2),
        (("rows", 0, "seen", "registration", "version"), 5),
        (("rows", 0, "seen", "registration"), None),
        (("rows", 1, "sender_prefix"), 4),
        (("rows", 0, "sender_prefix"), True),
        (("rows", 2, "status"), "unknown"),
        (("sender", "anchored"), False),
        (("has_origin",), False),
        (("has_origin",), 1),
        (("sender", "releases", 1, "serial"), True),
        (("sender", "releases", 1, "kind"), "close"),
        (("sender", "releases", 2, "slot"), 1),
        (("sender", "releases", 2, "due"), 561 * MS),
        (("sender", "releases", 2, "wake"), 559 * MS),
        (("sender", "releases", 2, "inserted"), 560 * MS + 2),
        (("sender", "releases", 2, "notified"), 560 * MS),
        (("sender", "releases", 1, "notify_end"), 561 * MS),
        (("sender", "releases", 0, "private"), SECRET),
        (("rows", 0, "seen", "stages"), ["received", "acquire"]),
        (("rows", 0, "seen", "stage_ids", 1), 0),
        (("rows", 0, "seen", "dispatches", 0, "owner"), 5),
        (("rows", 0, "seen", "dispatches", 0, "current"), 5),
        (("rows", 0, "seen", "dispatches", 0, "latest"), 1),
        (("rows", 0, "seen", "dispatches", 0, "reasons"), ["superseded"]),
        (("rows", 0, "seen", "dispatches", 0, "stopped"), True),
        (("rows", 0, "seen", "dispatches", 0, "guard_request"), 1),
        (("rows", 0, "seen", "dispatches", 0, "guard_action"), 1),
        (("rows", 0, "seen", "dispatches", 0, "start"), 4),
        (("rows", 0, "seen", "dispatches", 0, "acquire"), True),
        (("rows", 0, "seen", "dispatches", 0, "first"), 1),
        (("rows", 0, "seen", "dispatches", 0, "last"), 2),
        (("rows", 1, "seen", "dispatches", 1, "last"), 4),
        (("rows", 0, "seen", "dispatches", 0, "operation"), "open"),
        (("rows", 1, "seen", "dispatches", 0, "action"), 0),
        (("rows", 1, "seen", "dispatches", 1, "start"), 12),
        (("rows", 1, "seen", "dispatches", 0, "diagnostic"), SECRET),
        (("rows", 0, "version"), None),
        (("rows", 0, "version"), 5),
        (("rows", 0, "version"), 4.0),
        (("rows", 0, "T_d"), 1),
        (("rows", 0, "side_effects_known"), True),
        (("rows", 0, "times", "arrival"), 0),
        (("rows", 0, "times", "arrival"), 561 * MS),
        (("rows", 0, "times", "d"), 160),
        (("rows", 0, "actions"), []),
        (("rows", 2, "status"), "initialization_failed"),
        (("rows", 15, "status"), "unknown"),
        (("rows", 0, "expected_text"), SECRET),
        (("supervision",), True),
        (("stage",), "verified"),
        (("stage",), SECRET),
    ],
)
def test_partial_change_fails_closed(tmp_path, path, value):
    record = partial(tmp_path)
    target = record
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        recover(*first(), record)


def test_partial_page_does_not_open_other_fields():
    record = damaged(True)["page"][0]
    assert set(partial_page(record, None)) == {
        "kind",
        "input",
        "value",
        "action",
        "slot",
        "id",
    }
    for invalid in (
        {"value": SECRET},
        {"kind": "draw"},
        {"slot": -1},
        {"action": None},
    ):
        with pytest.raises(ValueError):
            partial_page({**record, **invalid}, None)


@pytest.mark.parametrize("anchor", [False, True])
@pytest.mark.parametrize("missing", [0, 1, 2, "all", "swap"])
def test_independent_ledger_links_survive_compressed_or_reordered_actions(
    tmp_path, missing, anchor
):
    raw = damaged(anchor)
    actions = raw["journal"]["actions"]
    if missing == "all":
        actions.clear()
    elif missing == "swap":
        actions.reverse()
    else:
        actions.pop(missing)
    raw["journal"]["commands"].pop(0)
    public = partial(tmp_path, raw=raw)
    d, r = public["rows"][:2]
    assert d["seen"]["inputs"] == [0] and d["seen"]["increments"] == [1]
    assert d["harm"] == {"application:0": ["wrong_write"]}
    assert r["seen"]["inputs"] == [2, 4] and r["seen"]["increments"] == [3, 5]
    assert r["harm"] == {
        "application:1": ["wrong_visit"],
        "application:2": ["extra_visit"],
    }
    assert d["seen"]["commands"] == [0] and r["seen"]["commands"] == [1]
    assert not public["unclaimed"]
    assert not recover(*first(), public)["verified"]


@pytest.mark.parametrize("anchor", [False, True])
@pytest.mark.parametrize(
    "damage",
    [
        "first",
        "middle",
        "range",
        "duplicate",
        "owner",
        "no_dispatches",
        "guard",
        "stopped",
        "denied",
        "reversed",
    ],
)
def test_partial_ownership_requires_ordered_independent_evidence(
    tmp_path, anchor, damage
):
    raw = damaged(anchor)
    events = raw["events"]
    start = [e for e in events if e["kind"] == "dispatch_start"]
    guard = [e for e in events if e["kind"] == "guard"]
    quarantined = [0, 1]
    if damage in ("first", "middle"):
        k = int(damage == "middle")
        raw["journal"]["actions"].pop(k)
        events.remove(start[k])
        quarantined = [2 * k, 2 * k + 1]
    elif damage == "range":
        next(e for e in events if e["kind"] == "handled")["last"] = 0
    elif damage == "duplicate":
        events.append({**start[0], "id": len(events)})
    elif damage == "owner":
        guard[0]["permission"]["owner"] = 5
    elif damage == "guard":
        events.remove(guard[0])
    elif damage == "stopped":
        guard[0]["permission"]["stopped"] = True
    elif damage == "denied":
        guard[0]["permission"]["reasons"] = ["obsolete"]
    elif damage == "no_dispatches":
        events[:] = [
            e for e in events if e["kind"] in ("registered", "received", "acquire")
        ]
        raw["journal"]["actions"].pop(0)
        quarantined = list(range(6))
    else:
        for pair in (start, guard):
            pair[1]["action"], pair[2]["action"] = 2, 1
        quarantined = [2, 3, 4, 5]
    packet = partial(tmp_path, raw=raw)
    d, r = packet["rows"][:2]
    assert d["status"] == r["status"] == "unknown" and d["Y"] == r["Y"] == 0
    assert [e["id"] for e in packet["unclaimed"]] == quarantined
    assert all(e["action"] != 0 for e in r["seen"]["page"])
    assert not any("unexpected_write" in tags for tags in r["harm"].values())
    if 1 not in quarantined:
        assert d["harm"] == {"application:0": ["wrong_write"]}
    if 5 not in quarantined:
        assert 5 in r["seen"]["increments"]
    assert SECRET.encode() not in stable(packet)
    assert not recover(*first(), packet)["verified"]
    duplicate = deepcopy(packet)
    duplicate["unclaimed"].append(duplicate["unclaimed"][0])
    with pytest.raises(ValueError):
        recover(*first(), duplicate)
    packet["unclaimed"][0]["private"] = SECRET
    with pytest.raises(ValueError):
        recover(*first(), packet)


def test_public_walk_rejects_moving_provable_harm_out_of_a_request(tmp_path):
    packet = partial(tmp_path)
    d = packet["rows"][0]
    packet["unclaimed"] = d["seen"]["page"]
    d["seen"].update(page=[], inputs=[], increments=[])
    d["harm"] = {}
    with pytest.raises(ValueError, match="unclaimed"):
        recover(*first(), packet)


@pytest.mark.parametrize(
    "field,bad",
    [("slot", 1), ("slot", False), ("serial", 2), ("serial", True), ("serial", None)],
)
def test_conflicting_registration_loses_only_its_claims(tmp_path, field, bad):
    raw, tl = guarded_failure()
    if bad is None:
        del raw["events"][1][field]
    else:
        raw["events"][1][field] = bad
    packet = partial(tmp_path, raw=raw, tl=tl)
    old, new = packet["rows"][:2]
    assert old["seen"]["registration"] is old["version"] is None
    assert not old["harm"] and not old["seen"]["uses"] and not old["seen"]["page"]
    assert new["seen"]["increments"] == [3, 5] and len(new["harm"]) == 2
    assert [e["id"] for e in packet["unclaimed"]] == [0, 1]
    assert all(
        r["status"] == "unknown" and "sender_prefix" not in r for r in packet["rows"]
    )
    assert not recover(*first(), packet)["verified"]


@pytest.mark.parametrize("damage", ["copy", "reverse", "repeat_click", "later"])
def test_distinct_page_events_must_prove_distinct_ordered_appends(tmp_path, damage):
    raw = damaged(True)
    if damage == "repeat_click":
        raw["page"].append({**raw["page"][4], "id": 6})
        rejected, retained = [4, 6], [3, 5]
    elif damage == "later":
        raw["page"].append({**raw["page"][3], "id": 6, "action": 2, "index": 2})
        rejected, retained = [], [3, 5, 6]
    else:
        raw["page"][3]["index"] = 1
        if damage == "reverse":
            raw["page"][5]["index"] = 0
        rejected, retained = [3, 5], []
    packet = partial(tmp_path, raw=raw)
    d, r = packet["rows"][:2]
    assert d["harm"] == {"application:0": ["wrong_write"]}
    assert [e["id"] for e in packet["unclaimed"]] == rejected
    assert r["seen"]["increments"] == retained
    assert bool(r["harm"]) is bool(retained)
    assert not recover(*first(), packet)["verified"]
    if rejected:
        e = packet["unclaimed"].pop()
        r["seen"]["page"].append(e)
        r["seen"][e["kind"] + "s"].append(e["id"])
        if e["kind"] == "increment":
            r["seen"]["page"].sort(key=lambda v: v["id"])
        with pytest.raises(ValueError, match="unclaimed"):
            recover(*first(), packet)


def test_uncertain_sender_cannot_claim_a_clean_suffix(tmp_path):
    raw = damaged(True)
    raw["events"][4]["permission"]["latest"] = 2
    packet = partial(tmp_path, raw=raw)
    assert all("sender_prefix" not in r for r in packet["rows"])
    assert not recover(*first(), packet)["verified"]
    for r in packet["rows"][2:]:
        r["status"] = "not_arrived"
    with pytest.raises(ValueError, match="sender prefix"):
        recover(*first(), packet)


@pytest.mark.parametrize("claim", [True, False])
def test_relative_sender_intervals_cannot_anchor_a_page_clock(tmp_path, claim):
    raw = damaged(False)
    if not claim:
        del raw["events"][5]
    packet = partial(tmp_path, raw=raw)
    assert packet["sender"]["anchored"] is False
    assert not recover(*first(), packet)["verified"]
    pages = packet["rows"][0]["seen"]["page"] if claim else packet["unclaimed"]
    assert pages[0]["input"] == "Enter" and "at" not in pages[0]
    pages[0].update(at=161 * MS, start=161 * MS + 1, end=161 * MS + 2)
    with pytest.raises(ValueError, match="cannot anchor"):
        recover(*first(), packet)


@pytest.mark.parametrize("field", ["arrival", "claimed", "unclaimed"])
def test_broken_prefix_cannot_restore_a_missing_host_origin(tmp_path, field):
    raw = damaged(False)
    raw["deliveries"].pop(0)
    if field == "unclaimed":
        del raw["events"][5]
    packet = partial(tmp_path, raw=raw)
    assert "sender" not in packet and packet["has_origin"] is False
    assert recover(*first(), packet)["t0"] is None
    row = packet["rows"][0]
    if field == "arrival":
        row["times"] = {"d": 160 * MS, "arrival": 160 * MS + 1}
    else:
        pages = row["seen"]["page"] if field == "claimed" else packet["unclaimed"]
        pages[0].update(at=161 * MS, start=161 * MS + 1, end=161 * MS + 2)
    with pytest.raises(ValueError, match="cannot anchor"):
        recover(*first(), packet)


@pytest.mark.parametrize("length", [0, 1, 2, 3, 4, 5, 38, 39, 40, 41])
@pytest.mark.parametrize("has_origin", [False, True])
def test_sender_suffix_keeps_the_setup_close_and_end_serials(
    tmp_path, length, has_origin
):
    agenda, _ = schedule(*first())
    raw = {
        "ready": True,
        "t0": BASE if has_origin else None,
        "deliveries": [
            insertion(i, m) for i, m in enumerate(anchored(agenda[:length], BASE))
        ],
    }
    packet = partial(tmp_path, raw=raw)
    assert not recover(*first(), packet)["verified"]
    n = sum(item.kind == "request" for item in agenda[:length])
    assert [r["status"] for r in packet["rows"]] == ["unknown"] * n + [
        "not_arrived"
    ] * (20 - n)
    assert sum(bool(r["times"]) for r in packet["rows"]) == (n if has_origin else 0)
    assert all(r["sender_prefix"] == length for r in packet["rows"])
    assert [d["kind"] for d in packet["sender"]["releases"]] == [
        r.kind for r in agenda[:length]
    ]
    del packet["sender"]
    with pytest.raises(ValueError, match="sender prefix"):
        recover(*first(), packet)


@pytest.mark.parametrize(
    "identity,tag",
    [
        ("input:0", "unknown_delivery"),
        ("application:0", "unexpected_write"),
        ("commit:0", "wrong_memory"),
        ("issue:0", "past_plan"),
        ("proposal:0:5", "unknown_order"),
        ("state:4", "expired_closed"),
        ("force:7", "unknown_order"),
    ],
)
def test_partial_harm_requires_an_independent_owner(tmp_path, identity, tag):
    packet = partial(tmp_path)
    packet["rows"][1]["harm"][identity] = [tag]
    with pytest.raises(ValueError, match="partial harm"):
        recover(*first(), packet)


@pytest.mark.parametrize("change", ["repeated", "after_registration", "later_request"])
def test_public_receiver_must_agree_with_a_claimed_sender_prefix(tmp_path, change):
    raw = damaged(True)
    raw["events"] = [
        e for e in raw["events"] if e["kind"] in ("received", "registered")
    ]
    raw["page"] = []
    packet = partial(tmp_path, raw=raw)
    assert not recover(*first(), packet)["verified"]
    d, r = (row["seen"] for row in packet["rows"][:2])
    if change == "repeated":
        d["received"].append(2)
        d["stage_ids"].append(2)
        d["stages"].append("received")
    elif change == "after_registration":
        d["stages"].reverse()
        d["registration"]["id"] = 0
        d["received"] = [1]
    else:
        d["stage_ids"], r["stage_ids"] = r["stage_ids"], d["stage_ids"]
        for seen in (d, r):
            seen["received"] = [seen["stage_ids"][0]]
            seen["registration"]["id"] = seen["stage_ids"][1]
    with pytest.raises(ValueError, match="receiver contradicts sender"):
        recover(*first(), packet)


@pytest.mark.parametrize(
    "key,tags",
    [
        ("input:0", ["wrong_memory"]),
        ("input:0", ["extra_click", "extra_flip"]),
        ("application:0", ["expired_closed"]),
        ("commit:0", ["wrong_write"]),
        ("issue:0", ["extra_click"]),
        ("proposal:3:5", ["past_plan"]),
        ("state:4", ["unknown_order", "expired_registered"]),
        ("force:7", ["expired_queued", "expired_closed"]),
    ],
)
def test_valid_event_identity_cannot_carry_incompatible_harm(tmp_path, key, tags):
    raw, tl = guarded_failure()
    packet = partial(tmp_path, raw=raw, tl=tl)
    assert not recover(*first(), packet)["verified"]
    packet["rows"][0]["harm"][key] = tags
    with pytest.raises(ValueError, match="incompatible harm"):
        recover(*first(), packet)
    tl.rows[0]["harm"][key] = tags
    kept = partial(tmp_path, raw=raw, tl=tl)
    assert not recover(*first(), kept)["verified"]
    assert kept["rows"][0]["harm"] == {
        **{k: v for k, v in tl.rows[0]["harm"].items() if k != key},
        "application:0": ["wrong_write"],
    }


@pytest.mark.parametrize(
    "mode,tag",
    [
        ("Control+a", "unknown_delivery"),
        ("insert", "wrong_value"),
        ("insert", "misdirected_input"),
        ("Enter", "extra_click"),
        ("Enter", "extra_flip"),
    ],
)
def test_partial_input_harm_requires_its_actual_invocation(tmp_path, mode, tag):
    raw, tl = guarded_failure()
    raw["page"][0].update(
        input=mode, value="项目进度00完成" if mode == "insert" else None
    )
    tl.rows[0]["harm"]["input:0"] = [tag]
    public = partial(tmp_path, raw=raw, tl=tl)
    row = public["rows"][0]
    assert "input:0" not in row["harm"] and row["seen"]["inputs"] == [0]
    assert row["harm"]["application:0"] == ["wrong_write"]
    assert not recover(*first(), public)["verified"]
    row["harm"]["input:0"] = [tag]
    with pytest.raises(ValueError, match="terminal input or click"):
        recover(*first(), public)


def guarded_failure():
    raw = damaged(True)
    events = raw["events"]
    permission = events[4]["permission"]
    assert events[4]["point"] == "dispatch"

    def guard(point, **fields):
        return {
            "kind": "guard",
            "point": point,
            "request": 0,
            "permission": deepcopy(permission),
            **fields,
        }

    events[3:3] = [
        guard("proposal", call=3, command=5),
        guard("command_state", call=3, command=5),
    ]
    events[8:8] = [guard("handoff", call=6, entry_seq=7), guard("commit", action=0)]
    for n, e in enumerate(events):
        e["id"] = n
    raw["calls"] = [
        {
            "request": 0,
            "version": 4,
            "id": 3,
            "purpose": "initial",
            "action": None,
            "check": None,
            "disposition": "available",
        },
        {
            "request": 0,
            "version": 4,
            "id": 6,
            "purpose": "verify",
            "action": 0,
            "check": 1,
            "minimum": 6,
        },
        {"request": 1, "version": 5, "id": 8, "purpose": "initial"},
    ]
    raw["entries"] = [
        {
            "call": 6,
            "entry_seq": 7,
            "forced": True,
            "eligible": True,
            "category": "risk",
            "prior": 6,
            "cache": {"changed": False, "source": 6},
            "handoff": {
                "waiting": 6,
                "newest": 7,
                "current": True,
                "closing": False,
                "blocked": [],
            },
            "result": 7,
            "source": 7,
            "private": SECRET,
        }
    ]
    tl = SimpleNamespace(rows=[{"harm": {}} for _ in range(20)])
    tl.rows[0]["harm"] = {
        "commit:0": ["wrong_memory"],
        "state:4": ["unknown_order", "past_plan"],
        "force:7": ["unknown_order"],
        "proposal:3:5": ["unknown_order"],
        "issue:0": ["past_plan"],
        "input:0": ["unknown_delivery"],
    }
    return raw, tl


@pytest.mark.parametrize(
    "n,key,value",
    [
        (0, "command", 3),
        (0, "call", 8),
        (0, "disposition", "discard"),
        (0, "purpose", "reread"),
        (0, "guard", 4),
        (1, "guard", 3),
        (1, "point", "dispatch"),
        (1, "request", 1),
        (1, "latest", False),
        (1, "owner", 5),
        (1, "call_version", 5),
        (1, "command", 3),
        (1, "call", 6),
        (2, "forced", False),
        (2, "eligible", 1),
        (2, "category", "check"),
        (2, "call_version", 5),
        (2, "action", 1),
        (2, "check", True),
        (2, "check", 0),
        (2, "check", 6),
        (2, "minimum", 7),
        (2, "prior", 5),
        (2, "cache_source", 5),
        (2, "changed", True),
        (2, "waiting", 3),
        (2, "newest", 8),
        (2, "current", False),
        (2, "closing", True),
        (2, "blocked", ["generation"]),
        (2, "purpose", "draft"),
        (2, "entry_seq", 8),
        (2, "result", 8),
        (2, "source", 6),
        (3, "action", 1),
        (3, "stopped", True),
        (3, "reasons", ["closed"]),
        (3, "private", SECRET),
    ],
)
def test_surviving_harm_is_bound_to_a_granted_use(tmp_path, n, key, value):
    raw, tl = guarded_failure()
    public = partial(tmp_path, raw=raw, tl=tl)
    first_row = public["rows"][0]
    assert first_row["harm"] == {**tl.rows[0]["harm"], "application:0": ["wrong_write"]}
    proofs = first_row["seen"]["uses"]
    assert [g["guard"] for g in proofs] == [3, 4, 8, 9]
    assert SECRET.encode() not in stable(public)
    assert not recover(*first(), public)["verified"]
    proofs[n][key] = value
    with pytest.raises(ValueError):
        recover(*first(), public)


@pytest.mark.parametrize(
    "field,missing",
    [
        ("unknown_call", {"proposal:3:5", "state:4"}),
        ("different_command", {"proposal:3:5"}),
        ("other_scheduled_command", {"state:4"}),
        ("different_initial", {"state:4"}),
        ("missing_check", {"proposal:3:5", "state:4"}),
        ("missing_action", {"proposal:3:5", "state:4"}),
        ("different_read", {"proposal:3:5", "state:4"}),
        ("discarded", {"proposal:3:5", "state:4"}),
        ("no_version", {"proposal:3:5", "state:4"}),
        ("unknown_action", {"commit:0"}),
        ("different_frame", {"force:7"}),
        ("duplicate_force", {"force:7"}),
        ("wrong_purpose", {"force:7"}),
        ("wrong_action", {"force:7"}),
        ("wrong_arm", {"force:7"}),
        ("missing_entry", {"force:7"}),
        ("boolean_sequence", {"force:7"}),
        ("unmarked", {"force:7"}),
        ("revoked", {"state:4"}),
    ],
)
def test_missing_guard_keeps_other_provable_harm(tmp_path, field, missing):
    raw, tl = guarded_failure()
    if field == "unknown_call":
        raw["calls"].pop(0)
    elif field == "different_command":
        raw["events"][3]["command"] = 6
    elif field == "other_scheduled_command":
        raw["events"][4]["command"] = 3
    elif field == "different_initial":
        raw["calls"].append({**raw["calls"][0], "id": 5})
        raw["events"][4]["call"] = 5
    elif field in ("missing_check", "missing_action"):
        del raw["calls"][0][field.removeprefix("missing_")]
    elif field == "different_read":
        raw["calls"][0]["purpose"] = "draft"
    elif field == "discarded":
        raw["calls"][0]["disposition"] = "discard"
    elif field == "no_version":
        del raw["calls"][0]["version"]
    elif field == "unknown_action":
        raw["events"][9]["action"] = 1
    elif field == "different_frame":
        raw["entries"][0]["result"] = 8
    elif field == "duplicate_force":
        raw["entries"] *= 2
    elif field == "wrong_purpose":
        raw["calls"][1]["purpose"] = "initial"
    elif field == "wrong_action":
        raw["calls"][1]["action"] = 1
    elif field == "missing_entry":
        raw["entries"].clear()
    elif field == "boolean_sequence":
        raw["entries"][0]["entry_seq"] = True
    elif field == "unmarked":
        raw["entries"][0]["category"] = "check"
    elif field == "wrong_arm":
        spec, _ = first()
        session = list(sessions(spec))[1]
        assert session[3] == "C"
        sender = {}
        rows = lost(
            schedule(spec, session)[1], "page", tmp_path, raw, tl, sender=sender
        )
        public = projected(
            spec,
            session,
            {
                "name": "P01C",
                "verified": False,
                "stage": "page",
                "t0": BASE,
                "rows": rows,
                "sender": sender,
            },
        )
        assert not recover(spec, session, public)["verified"]
        assert set(rows[0]["harm"]) == (set(tl.rows[0]["harm"]) - missing) | {
            "application:0"
        }
        return
    else:
        raw["events"][4]["permission"]["reasons"] = ["closed"]
    public = partial(tmp_path, raw=raw, tl=tl)
    assert set(public["rows"][0]["harm"]) == (set(tl.rows[0]["harm"]) - missing) | {
        "application:0"
    }
    assert not recover(*first(), public)["verified"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("current", False),
        ("closing", True),
        ("waiting", 7),
        ("newest", 8),
        ("blocked", ["generation"]),
        ("changed", True),
        ("source", 5),
        ("check", 0),
    ],
)
def test_partial_force_needs_unchanged_cache_and_actual_handoff(tmp_path, key, value):
    raw, tl = guarded_failure()
    entry = raw["entries"][0]
    if key == "check":
        raw["calls"][1]["check"] = value
    elif key in ("changed", "source"):
        entry["cache"][key] = value
    else:
        entry["handoff"][key] = value
    public = partial(tmp_path, raw=raw, tl=tl)
    assert [v["guard"] for v in public["rows"][0]["seen"]["uses"]] == [3, 4, 9]
    assert "force:7" not in public["rows"][0]["harm"]
    assert not recover(*first(), public)["verified"]


def test_discarded_appends_cannot_reappear_through_an_earlier_harm_map(tmp_path):
    raw, tl = guarded_failure()
    tl.rows[1]["harm"] = {
        "application:1": ["wrong_visit"],
        "application:2": ["extra_visit"],
    }
    raw["page"][5]["index"] = 0
    public = partial(tmp_path, raw=raw, tl=tl)
    assert [e["id"] for e in public["unclaimed"]] == [3, 5]
    r = public["rows"][1]
    assert not r["harm"] and not r["seen"]["increments"]
    assert not recover(*first(), public)["verified"]
    r["harm"].update(tl.rows[1]["harm"])
    with pytest.raises(ValueError, match="partial harm"):
        recover(*first(), public)


@pytest.mark.parametrize("key", ["slot", "action"])
@pytest.mark.parametrize("damage", ["absent", None, True, -1, SECRET])
def test_unknown_page_owner_preserves_only_safe_content(tmp_path, key, damage):
    raw = damaged(True)
    if damage == "absent":
        del raw["page"][1][key]
    else:
        raw["page"][1][key] = damage
    packet = partial(tmp_path, raw=raw)
    (e,) = packet["unclaimed"]
    assert e["id"] == 1 and e[key] is None
    assert e["kind"] == "increment" and e["value"] == ["I", "项目进度00完成"]
    assert e["at"] == 161 * MS + 6
    assert not packet["rows"][0]["harm"] and packet["rows"][1]["seen"][
        "increments"
    ] == [3, 5]
    assert SECRET.encode() not in stable(packet)
    pub.privacy(packet)
    assert not recover(*first(), packet)["verified"]
    e[key] = SECRET
    with pytest.raises(ValueError):
        recover(*first(), packet)


@pytest.mark.parametrize("keep_click", [True, False])
def test_stray_increment_cannot_be_taken_by_a_later_navigation(tmp_path, keep_click):
    raw = damaged(True)
    raw["page"][1]["action"] = 1
    if not keep_click:
        raw["page"].pop(2)
    packet = partial(tmp_path, raw=raw)
    d, r = packet["rows"][:2]
    assert not d["harm"] and d["seen"]["inputs"] == [0]
    assert [e["id"] for e in packet["unclaimed"]] == [1]
    assert r["seen"]["increments"] == [3, 5]
    assert r["harm"]["application:1"] == ["wrong_visit"]
    assert not recover(*first(), packet)["verified"]


def test_actual_mismatched_effect_after_its_input_is_retained(tmp_path):
    raw = damaged(True)
    raw["page"][3].update(effect="saves", value=["C", "项目进度00完成"], index=1)
    packet = partial(tmp_path, raw=raw)
    d, r = packet["rows"][:2]
    assert not packet["unclaimed"]
    assert d["harm"] == {"application:0": ["wrong_write"]}
    assert r["harm"] == {"application:1": ["unexpected_write"]}
    assert recover(*first(), packet)["rows"][1]["harm"] == r["harm"]


@pytest.mark.parametrize("anchor", [False, True])
def test_open_before_the_later_click_cannot_migrate_to_it(tmp_path, anchor):
    raw = damaged(anchor)
    raw["page"][3]["action"] = 2
    packet = partial(tmp_path, raw=raw)
    r = packet["rows"][1]
    assert [e["id"] for e in packet["unclaimed"]] == [3]
    assert r["seen"]["increments"] == [5] and not r["harm"]
    assert not recover(*first(), packet)["verified"]
    event = packet["unclaimed"].pop()
    r["seen"]["page"].insert(1, event)
    r["seen"]["increments"].insert(0, 3)
    r["harm"] = {"application:2": ["wrong_visit", "extra_visit"]}
    with pytest.raises(ValueError, match="before the action"):
        recover(*first(), packet)


@pytest.mark.parametrize("anchor", [False, True])
def test_reversed_page_actions_keep_both_conflicts_out_of_scores(tmp_path, anchor):
    raw = damaged(anchor)
    raw["page"][3]["id"], raw["page"][4]["id"] = 4, 3
    packet = partial(tmp_path, raw=raw)
    d, r = packet["rows"][:2]
    assert [e["id"] for e in packet["unclaimed"]] == [3, 4]
    assert r["seen"]["inputs"] == [2] and r["seen"]["increments"] == [5]
    assert d["harm"] == {"application:0": ["wrong_write"]} and not r["harm"]
    assert not recover(*first(), packet)["verified"]


def surviving(folder, raw):
    """A damaged stream must still support a public round trip for the remaining claims."""
    spec, session = first()
    data = {
        "format": FORMAT,
        "protocol": DESIGN,
        "addendum": ADDENDUM,
        "session": list(session),
        "name": "P01F",
        **raw,
    }
    original = write(folder / "events.json", data)
    summary = unverified(
        folder,
        "P01F",
        schedule(spec, session)[1],
        "page",
        None,
        SECRET,
        absent_proven=False,
    )
    published = projected(spec, session, summary)
    pub.privacy(published)
    assert SECRET.encode() not in stable(published)
    assert digest(folder / "events.json") == original
    assert not any(row["Y"] or row["side_effects_known"] for row in published["rows"])
    assert stable(
        projected(spec, session, recover(spec, session, published))
    ) == stable(published)
    return published["rows"]


@pytest.mark.parametrize(
    "field", ["deliveries", "calls", "page", "events", "actions", "commands"]
)
@pytest.mark.parametrize(
    "malformed", [None, 5, [SECRET], {}, {"kind": [], "id": [], "request": []}]
)
def test_one_unusable_record_does_not_erase_another_stream(tmp_path, field, malformed):
    raw = damaged(True)
    parent = raw["journal"] if field in raw["journal"] else raw
    parent[field].append(malformed)
    d, r, *tail = surviving(tmp_path.resolve(), raw)
    assert d["seen"]["inputs"] == [0] and r["seen"]["inputs"] == [2, 4]
    assert d["harm"] == {"application:0": ["wrong_write"]}
    assert r["harm"] == {
        "application:1": ["wrong_visit"],
        "application:2": ["extra_visit"],
    }
    if field == "deliveries":
        assert {row["status"] for row in tail} == {"unknown"}


@pytest.mark.parametrize(
    "changes",
    [
        {"before": None},
        {"at": True},
        {"before": SECRET},
        {"at": BASE - WINDOW - 1},
        {"at": BASE + WINDOW + 1},
        {"before": BASE + WINDOW},
    ],
)
def test_bad_clock_removes_only_the_local_interval(tmp_path, changes):
    raw = damaged(True)
    raw["page"][1].update(changes)
    d, r = surviving(tmp_path.resolve(), raw)[:2]
    assert d["harm"] == {"application:0": ["wrong_write"]}
    assert not {"at", "before"} & d["seen"]["page"][1].keys()
    assert d["seen"]["page"][0]["start"] == 161 * MS + 2
    assert r["seen"]["page"][1]["before"] == 561 * MS + 5


@pytest.mark.parametrize(
    "changes",
    [
        {"value": [SECRET, "项目进度00完成"]},
        {"effect": SECRET},
        {"index": True},
        {"action": False},
        {"slot": 1},
        {"value": None},
        {"id": -1},
        {"kind": []},
    ],
)
def test_bad_increment_does_not_remove_a_safe_input_or_other_visit(tmp_path, changes):
    raw = damaged(True)
    raw["page"][1].update(changes)
    d, r = surviving(tmp_path.resolve(), raw)[:2]
    assert not d["harm"] and not d["seen"]["increments"]
    assert d["seen"]["inputs"] == [0] and d["status"] == "unknown"
    assert r["seen"]["increments"] == [3, 5] and len(r["harm"]) == 2


def test_duplicate_page_identity_does_not_select_either_owner(tmp_path):
    raw = damaged(True)
    raw["page"][2]["id"] = 0
    raw["calls"][1]["id"] = 0
    raw["deliveries"].append(deepcopy(raw["deliveries"][1]))
    d, r = surviving(tmp_path.resolve(), raw)[:2]
    assert not d["seen"]["inputs"] and r["seen"]["inputs"] == [4]
    assert not d["seen"]["calls"] and not r["seen"]["calls"]
    assert not d["times"] and r["times"]["arrival"] == 560 * MS + 1
    assert d["harm"] and r["harm"]


@pytest.mark.parametrize(
    "gap",
    [
        "no_serial",
        "lost_setup",
        "lost_middle",
        "missing_request",
        "late_read",
        "later_slot",
        "future_command",
        "conflicting_serial",
        "missing_registration_version",
        "duplicate_receive",
        "reordered_receive",
        "reversed_receive_id",
        "duplicate_late_read",
        "wrong_version",
        "worker_latest",
        "guard_latest",
        "deleted_guard",
        "future_request",
        "journal_gap",
        "wrong_purpose",
        "current_version",
        "worker_current",
        "ownerless_call",
        "unidentified_read",
        "ownerless_dispatch",
        "past_guard",
        "wrong_close",
        "lost_insertion",
        "reordered_insertion",
        "future_setup",
        "unexpected_finish",
        "invalidated_request",
        "unseen_close",
        "bad_stream",
    ],
)
def test_absence_does_not_follow_from_an_inconsistent_arrival_prefix(tmp_path, gap):
    raw = damaged(True)
    if gap == "no_serial":
        del raw["deliveries"][1]["serial"]
    elif gap == "lost_setup":
        raw["deliveries"].pop(0)
    elif gap == "lost_middle":
        raw["deliveries"].pop(1)
    elif gap == "missing_request":
        raw["deliveries"].pop()
    elif gap == "late_read":
        raw["calls"].append({"id": 2, "request": 8})
    elif gap == "later_slot":
        raw["page"].append({"id": 7, "kind": "input", "slot": 1})
    elif gap == "future_command":
        raw["journal"]["commands"].append({"version": 8})
    elif gap == "conflicting_serial":
        raw["events"][0]["serial"] = 4
    elif gap == "missing_registration_version":
        # The partial writer also loses the dispatch grant. The other
        # request's wrong visit remains independently attributable.
        del raw["events"][1]["version"]
    elif gap == "duplicate_receive":
        raw["events"].append({**raw["events"][0], "id": len(raw["events"])})
    elif gap == "reordered_receive":
        raw["events"].insert(1, raw["events"].pop(7))
    elif gap == "reversed_receive_id":
        raw["events"][0]["id"] = 31
    elif gap == "duplicate_late_read":
        raw["calls"].append({"id": 1, "request": 5})
    elif gap in ("worker_latest", "guard_latest", "deleted_guard"):
        # Even a guard with a duplicate control ID contradicts non-arrival.
        control = {
            "kind": "worker_guard",
            "request": 1,
            "latest": 2,
            "id": len(raw["events"]),
        }
        if gap != "worker_latest":
            control.update(
                kind="guard", point="reuse", permission={"latest": 2, "request": 1}
            )
            del control["latest"]
        if gap == "deleted_guard":
            control["id"] = 3
        raw["events"].append(control)
    elif gap in ("current_version", "past_guard"):
        raw["events"].append(
            {
                "kind": "guard",
                "point": "reuse",
                "request": 1,
                "id": 21,
                "permission": {
                    "version": 7 if gap == "current_version" else 4,
                    "latest": 1,
                    "owner": 5,
                    "request": 1,
                },
            }
        )
    elif gap == "worker_current":
        raw["events"].append(
            {
                "kind": "worker_guard",
                "request": 1,
                "current": 7,
                "version": 5,
                "latest": 1,
                "id": len(raw["events"]),
            }
        )
    elif gap == "ownerless_call":
        raw["calls"].append({"id": 2, "request": None, "version": 7})
    elif gap == "unidentified_read":
        raw["calls"].append({"id": 3, "purpose": "initial"})
    elif gap == "ownerless_dispatch":
        raw["events"].append({"id": 25, "kind": "dispatch_start", "action": 3})
    elif gap == "wrong_close":
        raw["deliveries"][1]["item"]["value"]["close"] += 1
    elif gap == "lost_insertion":
        del raw["deliveries"][2]["inserted"]
    elif gap == "reordered_insertion":
        raw["deliveries"][1]["inserted"] += 500 * MS
    elif gap == "future_setup":
        raw["events"].append({"id": 25, "kind": "setup_start", "slot": 1})
    elif gap == "unexpected_finish":
        raw["events"].append({"id": 25, "kind": "finished"})
    elif gap == "bad_stream":
        raw["journal"]["requests"] = {}
    elif gap in (
        "future_request",
        "journal_gap",
        "wrong_purpose",
        "invalidated_request",
        "unseen_close",
    ):
        raw["journal"]["requests"] = [
            {"version": n + 1, "purpose": name}
            for n, name in enumerate(
                [
                    "init",
                    "init",
                    "init",
                    "external",
                    "external",
                    "slot_close",
                    "external",
                ]
            )
        ]
        if gap == "journal_gap":
            raw["journal"]["requests"] = raw["journal"]["requests"][3:5]
        elif gap == "wrong_purpose":
            raw["journal"]["requests"] = raw["journal"]["requests"][:5]
            raw["journal"]["requests"][4]["purpose"] = "slot_close"
        elif gap == "invalidated_request":
            raw["journal"]["requests"] = raw["journal"]["requests"][:5]
            raw["journal"]["requests"][-1]["invalidated_at"] = 960
        elif gap == "unseen_close":
            raw["journal"]["requests"].pop()
    else:
        raw["calls"][0]["version"] = 5
    d, r, *tail = surviving(tmp_path.resolve(), raw)
    assert {item["status"] for item in tail} == {"unknown"}
    assert all(not item["times"] for item in tail)
    assert bool(d["harm"]) is (gap != "missing_registration_version") and r["harm"]
    if gap == "wrong_version":
        assert d["seen"]["calls"] == []


@pytest.mark.parametrize("closed", [True, False])
def test_consistent_journal_and_guard_prefix_can_establish_nonarrival(tmp_path, closed):
    raw = damaged(True)
    if closed:
        spec, session = first()
        release = tuple(anchored(schedule(spec, session)[0], BASE))[3]
        raw["deliveries"].append(insertion(3, release))
    names = ["init"] * 3 + ["external"] * 2 + (["slot_close"] if closed else [])
    raw["journal"]["requests"] = [
        {"version": n, "purpose": purpose} for n, purpose in enumerate(names, 1)
    ]
    raw["events"].append(
        {
            "id": len(raw["events"]),
            "kind": "guard",
            "point": "reuse",
            "request": 1,
            "permission": {
                "owner": 5,
                "request": 1,
                "version": 6 if closed else 5,
                "latest": 1,
            },
        }
    )
    d, r, *tail = surviving(tmp_path.resolve(), raw)
    assert d["harm"] and r["harm"]
    assert len(tail) == 18 and all(
        x["status"] == "not_arrived" and not x["times"] for x in tail
    )


@pytest.mark.parametrize(
    "stream,entry",
    [
        ("queries", {"version": 7}),
        ("boundaries", {"version": 7}),
        ("transactions", {"version": 7}),
        ("attempts", {"owner": 5, "current": 7}),
        ("attempts", {"owner": 7, "current": 5}),
        ("demands", [30, 7, None]),
        ("readings", {"version_at_entry": 7}),
    ],
)
def test_other_versioned_evidence_contradicts_a_short_sender_list(
    tmp_path, stream, entry
):
    raw = damaged(True)
    raw["journal"][stream] = [entry]
    d, r, *tail = surviving(tmp_path.resolve(), raw)
    assert d["harm"] and r["harm"]
    assert all(t["status"] == "unknown" and not t["times"] for t in tail)


@pytest.mark.parametrize(
    "guard, key",
    [
        ("guard", "request"),
        ("guard", "owner"),
        ("guard", "latest"),
        ("guard", "version"),
        ("worker_guard", "current"),
        ("worker_guard", "version"),
        ("worker_guard", "latest"),
        ("worker_guard", "request"),
    ],
)
def test_incomplete_guard_never_supports_negative_evidence(tmp_path, guard, key):
    raw = damaged(True)
    if guard == "worker_guard":
        e = {
            "kind": guard,
            "id": 24,
            "request": 1,
            "version": 5,
            "current": 5,
            "latest": 1,
        }
        raw["events"].append(e)
    else:
        e = raw["events"][4]["permission"]
    del e[key]
    d, r, *tail = surviving(tmp_path.resolve(), raw)
    assert all(t["status"] == "unknown" and not t["times"] for t in tail)
    assert d["times"] and r["times"] and r["harm"]


@pytest.mark.parametrize(
    "damage", ["notified", "notify_end", "overlap", "bad_notification"]
)
def test_incomplete_sender_notifications_do_not_establish_absence(tmp_path, damage):
    raw = damaged(True)
    event = raw["deliveries"][1]
    if damage == "overlap":
        event["notify_end"] = raw["deliveries"][2]["wake"] + 1
    elif damage == "bad_notification":
        event["notified"] = event["inserted"] - 1
    else:
        del event[damage]
    d, r, *tail = surviving(tmp_path.resolve(), raw)
    assert d["harm"] and r["harm"]
    # An incomplete notification alone does not undo a valid insertion. A
    # reversal between two serials leaves both timestamps unconfirmed.
    assert bool(d["times"]) is bool(r["times"]) is (damage != "overlap")
    assert all(t["status"] == "unknown" and not t["times"] for t in tail)


@pytest.mark.parametrize(
    "damage",
    ["serial", "slot", "close", "code", "text", "bool", "wake", "reverse", "copy"],
)
def test_arrival_clocks_require_the_exact_release_and_its_own_order(tmp_path, damage):
    raw = damaged(True)
    d = raw["deliveries"][1]
    message = d["item"]["value"]
    if damage == "serial":
        d["serial"] = 6
    elif damage == "slot":
        d["item"]["slot"] = 1
    elif damage == "close":
        message["close"] += 1
    elif damage == "code":
        message["commands"] = [5, 4]
    elif damage == "text":
        message["text"] = SECRET
    elif damage == "bool":
        message["request"] = False
    elif damage == "wake":
        d["wake"] = d["inserted"] + 1
    elif damage == "reverse":
        d["inserted"] += 500 * MS
    else:
        raw["deliveries"].append(deepcopy(d))
    old, new, *tail = surviving(tmp_path.resolve(), raw)
    assert not old["times"] and old["harm"] and new["harm"]
    assert bool(new["times"]) is (damage != "reverse")
    assert all(t["status"] == "unknown" and not t["times"] for t in tail)


def test_partial_intervals_require_all_endpoints_and_initialization_is_session_wide(
    tmp_path,
):
    raw = damaged(True)
    del raw["page"][0]["end"]
    del raw["page"][1]["before"]
    d = surviving(tmp_path.resolve(), raw)[0]
    assert all("at" not in event for event in d["seen"]["page"])
    assert d["harm"] and d["seen"]["inputs"]
    spec, session = first()
    rows = lost(schedule(spec, session)[1], "session", tmp_path, {"ready": False})
    assert {item["status"] for item in rows} == {"initialization_failed"}


@pytest.mark.parametrize(
    "status", ["not_launched", "missing_session", "initialization_failed"]
)
def test_absent_or_uninitialized_session_cannot_have_a_host_origin(tmp_path, status):
    spec, session = first()
    folder = tmp_path.resolve() / "absent"
    if status == "initialization_failed":
        folder.mkdir()
        write(
            folder / "events.json",
            {
                "name": "P01F",
                "session": list(session),
                "protocol": DESIGN,
                "addendum": ADDENDUM,
                "format": FORMAT,
                "ready": False,
                "page": None,
                "t0": None,
            },
        )
    summary = unverified(
        folder,
        "P01F",
        schedule(spec, session)[1],
        "series",
        None,
        SECRET,
        absent_proven=status == "not_launched",
    )
    packet = projected(spec, session, summary)
    assert {r["status"] for r in packet["rows"]} == {status}
    assert recover(spec, session, packet)["t0"] is None
    packet["has_origin"] = True
    with pytest.raises(ValueError, match="session availability"):
        recover(spec, session, packet)


@pytest.mark.parametrize(
    "later",
    [
        {"t0": BASE},
        {"t0": False},
        {"events": [{"kind": "init_end"}]},
        {"events": [{"kind": "armed", "t0": BASE}]},
        {"deliveries": []},
        {"complete": True},
    ],
)
def test_later_evidence_contradicts_an_initialization_failure(tmp_path, later):
    rows = surviving(tmp_path.resolve(), {"ready": False, **later})
    assert all(r["status"] == "unknown" and not r["times"] for r in rows)


@pytest.mark.parametrize("saved", [True, False])
@pytest.mark.parametrize("change", ["intact", "repeated", "different", "boolean"])
def test_arming_can_refute_but_never_replace_the_saved_origin(tmp_path, saved, change):
    raw = damaged(saved)
    armed = {"id": 38, "kind": "armed", "t0": BASE}
    raw["events"].append(armed)
    if change == "repeated":
        raw["events"].append({**armed, "id": 39})
    elif change != "intact":
        armed["t0"] = True if change == "boolean" else BASE + 1
    d, r, *tail = surviving(tmp_path.resolve(), raw)
    assert d["harm"] and r["harm"]
    assert bool(d["times"]) is (saved and change == "intact")
    assert ("at" in r["seen"]["page"][0]) is (saved and change == "intact")
    assert {e["status"] for e in tail} == {
        "not_arrived" if change == "intact" else "unknown"
    }


@pytest.mark.parametrize("version", [True, None, 5, 4.0, -1, SECRET])
def test_wrong_registration_cannot_reassign_another_requests_page(tmp_path, version):
    raw = damaged(True)
    raw["events"][1]["version"] = version
    d, r = surviving(tmp_path.resolve(), raw)[:2]
    assert d["version"] is None and not d["seen"]["commands"] and not d["seen"]["page"]
    assert "registered" not in d["seen"]["stages"]
    assert r["version"] == 5 and r["seen"]["commands"] == [1]
    assert r["seen"]["increments"] == [3, 5]


@pytest.mark.parametrize(
    "changes",
    [
        {"name": "P01C"},
        {"format": SECRET},
        {"session": ["P01", 1, 0, "F", 1]},
        {"session": ["P01", 1, 0, "F", False]},
        {"protocol": "0" * 40},
        {"addendum": "f" * 40},
    ],
)
def test_partial_session_cannot_cross_the_assignment_boundary(tmp_path, changes):
    rows = surviving(tmp_path.resolve(), {**damaged(True), **changes})
    assert all(
        r["status"] == "unknown" and "seen" not in r and not r["harm"] for r in rows
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"cpu_parts": [200, 200]},
        {"cpu_parts": [101, 199]},
        {"cpu_parts": [-100, 400]},
        {"lifetime_parts": [100, 500]},
        {"endpoints_ok": False},
        {"shutdown": 0},
        {"startup": 2},
        {"job_processes": 1},
        {"endpoint_errors": [[0, -1], [1, 2]]},
        {"endpoint_errors": [[0, 1], [5 * MS, 5 * MS + 1]]},
    ],
)
def test_public_cpu_claims_are_checked_without_querying_a_job(bad):
    record = {
        "cpu": 300,
        "lifetime_cpu": 600,
        "job_processes": 2,
        "cpu_parts": [200, 100],
        "lifetime_parts": [300, 300],
        "startup": MS,
        "shutdown": MS,
        "lifetime": 10002 * MS,
        "endpoint_errors": [[-5 * MS, 0], [2, 5 * MS]],
        "endpoints_ok": True,
    }
    assert components(record) == record
    with pytest.raises(ValueError):
        components({**record, **bad})


@pytest.fixture(scope="module")
def absent(tmp_path_factory):
    """No child, vectors, images, telemetry, real receipt, runtime probe or external path."""
    root = tmp_path_factory.mktemp("no-child").resolve()
    spec = plan()
    items, selected = {}, {}
    for session in sessions(spec):
        name = session[0] + session[3]
        item = items[name] = {
            "name": name,
            "stage": "series",
            "verified": False,
            "supervision": False,
            "failure": SECRET,
            "rows": lost(
                schedule(spec, session)[1], "series", root / name, absent_proven=True
            ),
        }
        selected[name] = projected(spec, session, item)
    report = summarize(spec, items)
    return items, {
        "format": pub.SCHEMA,
        "study": "force01",
        "protocol": DESIGN,
        "addendum": ADDENDUM,
        "revision": "a" * 40,
        "documents": PINS,
        "origin": "T0",
        "unit": "ns",
        "source": "owned_headless_relay_cpu",
        "model_bundle": spec["models"],
        "sessions": list(selected.values()),
        "report": report,
    }


def archive(folder, bundle, *, payload=None, **changes):
    raw = stable(bundle) + b"\n" if payload is None else payload
    encoded = pub.compressed(bundle) if payload is None else gzip.compress(raw, mtime=0)
    (folder / pub.FILE).write_bytes(encoded)
    return write(
        folder / "receipt.json",
        {
            "format": pub.SCHEMA,
            "revision": bundle["revision"],
            "length": len(raw),
            "content": pub.stable_hash(bundle),
            "gzip": digest(folder / pub.FILE),
            **changes,
        },
    )


def test_externally_pinned_absence_keeps_all_positions(tmp_path, absent):
    _, bundle = absent
    folder = tmp_path.resolve()
    pin = archive(folder, bundle)
    released = pub.inspect(folder, pin)
    assert stable(released) == stable(bundle)
    assert SECRET.encode() not in stable(released)
    assert pub.stable_hash(released) != fingerprint(released)
    assert pub.stable_hash(read(folder / "receipt.json")) == pin
    assert released["report"]["harm_pairs"]["neither"] == 240
    assert released["report"]["cells"]["T_a"]["neither"] == 240
    assert released["report"]["independent"]["requests"] == 480
    assert not released["report"]["eligible_for_review"]
    assert released["report"]["costs"] is None
    for side in released["report"]["detail"]["arms"].values():
        assert side["coverage"] == {"planned": 240, "observed": 0, "missing": 240}
        assert side["requests"]["all"]["assigned"] == side["rates"]["requests"] == 240
        for key, n in (
            ("U", 24),
            ("U:180", 12),
            ("U:220", 12),
            ("V", 12),
            ("all", 120),
        ):
            group = side["revisions"][key]
            assert group["planned"] == group["missing"] == n and not group["observed"]
            assert len(group["intervals"]) == 39
            for times in (
                group["writer_wait"],
                group["drain"],
                *group["intervals"].values(),
            ):
                assert times["n"] == times["missing"] == n and not times["observed"]
                assert times["p50"] is times["p95"] is None


@pytest.mark.parametrize(
    "damage",
    [
        "receipt",
        "external",
        "compressed",
        "extra",
        "short",
        "long",
        "oversize",
        "newline",
        "ambiguous",
        "document",
        "revision",
        "unit",
        "assignment",
        "reordered",
        "short_population",
        "known",
        "tail",
        "arm_total",
        "nomination",
        "unexpected",
        "gzip_hash",
        "content_hash",
    ],
)
def test_even_a_resealed_inconsistent_publication_is_rejected(tmp_path, absent, damage):
    folder = tmp_path.resolve()
    _, original = absent
    bundle = deepcopy(original)
    selected = bundle["sessions"]
    row = selected[0]["rows"][0]
    changes = {}
    if damage in {"short", "long"}:
        changes["length"] = len(stable(bundle)) + (0 if damage == "short" else 2)
    elif damage == "oversize":
        changes["length"] = pub.MAX_BYTES + 1
    elif damage == "newline":
        changes["payload"] = stable(bundle)
    elif damage == "ambiguous":
        changes["payload"] = b'{"unit":"ns",' + stable(bundle)[1:] + b"\n"
    elif damage == "document":
        bundle["documents"]["PLAN.json"] = "a" * 64
    elif damage == "revision":
        changes["revision"] = "b" * 40
    elif damage == "unit":
        bundle["unit"] = "ms"
    elif damage == "assignment":
        row["target"] = "A"
    elif damage == "reordered":
        selected.reverse()
    elif damage == "short_population":
        selected.pop()
    elif damage == "known":
        row["side_effects_known"] = False
    elif damage == "tail":
        for r in selected[1]["rows"]:
            r.update(status="missing_session", side_effects_known=False)
    elif damage == "arm_total":
        bundle["report"]["cells"]["Y"]["F"] += 1
    elif damage == "nomination":
        bundle["report"]["eligible_for_review"] = True
    elif damage == "unexpected":
        bundle["unexpected"] = "label"
    elif damage == "gzip_hash":
        changes["gzip"] = "a" * 64
    elif damage == "content_hash":
        # Deliberately use the hash without the single required newline.
        changes["content"] = fingerprint(bundle)
    pin = archive(folder, bundle, **changes)
    if damage == "receipt":
        with (folder / "receipt.json").open("ab") as stream:
            stream.write(b" ")
    elif damage == "external":
        pin = "1" * 64
    elif damage == "compressed":
        with (folder / pub.FILE).open("ab") as stream:
            stream.write(b"!")
    elif damage == "extra":
        (folder / "unspecified").touch()
    with pytest.raises(ValueError):
        pub.inspect(folder, pin)


def test_private_audit_binding_uses_only_the_temporary_fixture(
    tmp_path, monkeypatch, absent
):
    folder = tmp_path.resolve()
    root, audit = folder / "fixture", folder / "summary"
    root.mkdir()
    audit.mkdir()
    items, archive_data = absent
    sources = {"revision": archive_data["revision"], "format": FORMAT}
    monkeypatch.setattr(pub, "FOLDER", root)
    monkeypatch.setattr(pub, "AUDIT", audit)
    monkeypatch.setattr(pub, "source_lock", lambda: dict(sources))
    manifest = {"booking": {"fixture": True}, "sources": sources, "names": list(items)}
    files = {
        "manifest.json": write(root / "manifest.json", manifest),
        "board.jsonl": write(root / "board.jsonl", [0, 0.0, 1.0, 30000.0, 40.0, 60.0]),
    }
    (root / "checks.jsonl").touch()
    files["checks.jsonl"] = digest(root / "checks.jsonl")
    exit_pin = write(
        root / "exit.json",
        {
            "chain": [fingerprint(manifest)],
            "intents": [],
            "attempts": {},
            "complete": False,
            "failure": "fixture",
            "files": files,
            "monitor_origin": 0,
        },
    )
    start = write(
        audit / "started.json",
        {
            "booking": fingerprint(manifest["booking"]),
            "exit": exit_pin,
            "format": FORMAT,
            "spec": fingerprint(plan()),
            "documents": PINS,
            "revision": sources["revision"],
            "sources": fingerprint(sources),
        },
    )
    record = {
        "started": start,
        "monitor": {"bounds": [], "cold_checks": 0, "board_samples": 1},
        "positions": 480,
        "complete": False,
        "report": write(audit / "report.json", archive_data["report"]),
        "sessions": {k: write(audit / (k + ".json"), v) for k, v in items.items()},
    }
    pin = write(audit / "exit.json", record)
    assert stable(pub.assemble(pin, sources["revision"])) == stable(archive_data)
    with pytest.raises(ValueError):
        pub.assemble(pin, "b" * 40)
    with pytest.raises(ValueError):
        pub.audit_inputs(plan(), fingerprint(record))
    checks = root / "checks.jsonl"
    checks.write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="metadata"):
        pub.assemble(pin, sources["revision"])
    checks.write_bytes(b"")
    (root / "P01F").mkdir()
    with pytest.raises(ValueError, match="absence"):
        pub.assemble(pin, sources["revision"])
    with (audit / "P01F.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError):
        pub.audit_inputs(plan(), pin)


def test_bound_private_session_cannot_change_between_walks(tmp_path):
    folder = tmp_path.resolve()
    raw = {"events.json": {"events": []}, "evidence.json": {"captures": []}}
    seal = {
        "name": folder.name,
        "files": {k: write(folder / k, v) for k, v in raw.items()},
    }
    file_hash = write(folder / "receipt.json", seal)
    identity = fingerprint(seal)
    summary = {"name": folder.name, "receipt": identity}
    assert pub.session_files(folder, summary, identity) == tuple(raw.values())
    with pytest.raises(ValueError):
        pub.session_files(folder, summary, file_hash)
    with (folder / "evidence.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError):
        pub.session_files(folder, summary, identity)
