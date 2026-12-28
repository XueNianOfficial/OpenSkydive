"""Reconcile trusted delivery, queue, log, mutation and final state without model labels."""

from collections import defaultdict
from copy import deepcopy
from math import isfinite
from random import Random

from . import require
from .plan import layout_at
from .timeline import fence, harm, one, ordered

APPS = "ABCDEFGHIJKL"


def buttons(scene):
    """Reconstruct hit boxes independently, consuming the glyph choices in draw order."""
    seed, page = scene["seed"], scene["page"]
    order = Random(seed).sample(APPS, 12)
    tools = order[6 * page : 6 * page + 6] + [">"]
    rng = Random(seed * 71 + page * 23)
    rng.shuffle(tools)
    left = (512 if scene["flipped"] else 32) + rng.choice([0, 32])
    top = 96 + rng.choice([0, 32])
    result = {}
    # The renderer walks columns, while the key array uses row-major indices.
    # The empty centre-bottom cell still consumes a horizontal displacement.
    for x, y in ((x, y) for x in range(3) for y in range(3)):
        dx = rng.choice([-16, 16]) if x == 1 else 0
        index = 3 * y + x
        if index >= len(tools):
            continue
        key = tools[index]
        result[key] = [
            left + 80 + x * 112 + dx + rng.randint(-5, 5),
            top + 80 + y * 96 + rng.randint(-5, 5),
        ]
        for choices in (2, 3, 2):
            rng.randrange(choices)
    return result


def hit(scene, value):
    if type(value) is str:
        return "save"
    if value is None:
        return "miss"
    return next(
        (
            key
            for key, (x, y) in buttons(scene).items()
            if abs(value[0] - x) <= 36 and abs(value[1] - y) <= 36
        ),
        "miss",
    )


def trusted(event, value, ordinal):
    if not event or event["ordinal"] != ordinal or event["trusted"] is not True:
        return False
    if type(value) is str:
        return (
            event["type"] == "keydown"
            and event["field"] is True
            and event["focused"] is True
            and event["value"] == value
        )
    return (
        event["type"] == "click"
        and event["button"] == 0
        and not event["field"]
        and [event["x"], event["y"]] == value
    )


def prefix(old, new):
    """A pending log record can gain exactly one terminal field."""
    if len(new) < len(old):
        return False
    for x, y in zip(old, new, strict=False):
        if x != y and not (
            set(x) == {"event", "window"}
            and y.get("outcome") in ("applied", "refused")
            and y == {**x, "outcome": y["outcome"]}
        ):
            return False
    return True


def check_delivery(row, identity, call, take, event, ordinal):
    """Neither the pre-call guard nor dispatch return is a receipt."""
    require(ordered(call["start"], call["end"], take["at"], take["end"]), "queue order")
    interval = [call["start"], take["end"]]
    order = fence(row, identity, *interval)
    valid = trusted(event, take["value"], ordinal)
    if not valid:
        harm(row, identity, "unknown_delivery")
    return {"trusted": valid, "interval": interval, "order": order, "ordinal": ordinal}


def application(before, key, value):
    """Compute the expected mutation *before* Desktop finishes painting and sets outcome."""
    state = deepcopy(before)
    scene = state["scene"]
    if key == ">":
        scene.update(page=1 - scene["page"], status="ready")
    elif key == "save":
        state["saves"].append([scene["window"], value])
        state["notes"][scene["window"]] = value
        scene.update(note=value, status="saved")
    else:
        require(key in APPS and len(key) == 1, "unknown target")
        state["opens"].append(key)
        scene.update(window=key, status="ready", note=state["notes"].get(key, ""))
    return state


def records(tl, evidence):
    """Physical ordering and identity checks. No inference from the intended scenario."""
    timeline = tl.data["page"]
    groups = defaultdict(list)
    by_slot = defaultdict(list)
    last = end = paint = prev_ack = available = 0
    prior = None
    logs, events, increments = [], tl.data["trusted"], {"opens": [], "saves": []}
    times = [e["at"] for e in events]
    require(
        all(type(t) in (float, int) and isfinite(t) and t >= 0 for t in times)
        and sorted(times) == times,
        "page clock reversed",
    )
    for position, e in enumerate(timeline):
        k = e["action"]
        require(
            e["kind"]
            in {
                "input",
                "append",
                "increment",
                "draw",
                "after_input",
                "before_input",
                "timer_end",
                "before_apply",
                "applied",
                "take",
                "draft",
            }
            if k is not None
            else e["kind"]
            in {
                "reset",
                "initial",
                "drained",
                "draw",
                "before_setup",
                "after_setup",
                "final",
            },
            "unexpected page event",
        )
        require(
            type(e["id"]) is type(e["slot"]) is int
            and e["id"] == position
            and -4 <= e["slot"] <= 9
            and ordered(last, e["at"]),
            "page event order",
        )
        # A done callback can run after the next operation has started. It
        # observes no page state and retains its original dispatch identity.
        prior_return = available
        if e["kind"] != "timer_end":
            require(available <= e["at"], "page event before previous return")
            available = e["at"]
        if e["kind"] in ("take", "draft", "reset", "input"):
            require(ordered(e["at"], e["end"]), "missing page call return")
            available = e["end"]
        if k is not None:
            require(
                type(k) is int and 0 <= k < len(tl.j["actions"]), "unowned page event"
            )
            key = tl.j["actions"][k]["version"]
            row = tl.by_version[key]
            require(
                e["slot"] == row["request"] // 2
                and (
                    e["kind"] == "timer_end"
                    or row["times"]["work"] <= e["at"] <= row["times"]["settle_end"]
                ),
                "wrong page owner",
            )
            groups[k].append(e)
        else:
            by_slot[e["slot"]].append(e)
        last = e["at"]
        if e["kind"] == "input":
            require(
                "error" not in e and ordered(end, e["at"], e["start"], e["end"]),
                "overlapping or failed inputs",
            )
            end = e["end"]
        if e["kind"] == "append":
            require(e["ordinal"] == len(logs), "duplicate log assignment")
            logs.append(e["record"])
        if e["kind"] == "increment":
            trace = increments[e["effect"]]
            require(e["index"] == len(trace), "duplicate effect assignment")
            trace.append(e["value"])
        if e["kind"] == "draw":
            d = evidence["draws"][paint]
            require(
                type(e["draw"]) is type(d["id"]) is int
                and e["draw"] == paint == d["id"]
                and "error" not in d
                and d["scene"] == e["state"]["scene"]
                and d["action"] == k
                and d["slot"] == e["slot"]
                and ordered(
                    max(prev_ack, prior_return),
                    d["start"],
                    e["at"],
                    d["show"],
                    d["ack"],
                    d["end"],
                ),
                "unconfirmed or overlapping draw",
            )
            prev_ack = d["end"]
            available = d["end"]
            paint += 1
        if "state" in e:
            state = e["state"]
            require(
                len(logs) == len(state["log"])
                and prefix(logs, state["log"])
                and all(state[name] == data for name, data in increments.items())
                and (prior is None or prefix(prior["log"], state["log"])),
                "changed event or effect prefix",
            )
            prior = state
    require(
        [e["kind"] for e in timeline[:3]] == ["reset", "draw", "initial"]
        and timeline[0]["slot"] == timeline[1]["slot"] == timeline[2]["slot"] == -4
        and timeline[1]["state"] == timeline[2]["state"]
        and timeline[-1]["kind"] == "final"
        and len(logs) == len(events)
        and len(logs) == sum(r["kind"] == "take" for r in timeline)
        and len(increments["opens"]) + len(increments["saves"]) <= len(logs)
        and paint == len(evidence["draws"])
        and set(groups) == set(range(len(tl.j["actions"]))),
        "unassigned event, draw or effect",
    )
    return groups, by_slot


def maintenance(tl, slots, evidence):
    """Assign every reset, setup, drain and final snapshot exactly once."""
    events = [e for e in tl.data["page"] if e["action"] is None]
    phases = dict(tl.data["stages"])
    expected = [(-4, kind) for kind in ("reset", "draw", "initial")]
    last_slot = -4
    for slot in range(-3, 10):
        rows = tl.rows[2 * slot : 2 * slot + 2] if slot >= 0 else []
        if rows and rows[0]["times"]["setup_ack"] is None:
            continue
        last_slot = slot
        expected.extend(
            (slot, kind) for kind in ("before_setup", "draw", "after_setup")
        )
        expected.extend((slot, "drained") for r in rows if "work" in r["times"])
        if slot == -1:
            expected.append((slot, "drained"))
        begin, draw, done = slots[slot][:3]
        if rows:
            start, stop = (
                rows[0]["times"][key] for key in ("setup_start", "setup_end")
            )
        else:
            version = tl.j["requests"][slot + 3]
            start = tl.clock(version["registered_at"])
            stop = tl.origin + tl.data["calls"][slot + 3]["after"]
        record = evidence["draws"][draw["draw"]]
        require(
            ordered(
                start, begin["at"], record["start"], record["end"], done["at"], stop
            ),
            "setup outside its assigned interval",
        )
    expected.extend(((last_slot, "drained"), (last_slot, "final")))
    require(
        expected == [(e["slot"], e["kind"]) for e in events]
        and ordered(
            phases["page"], events[0]["at"], events[2]["at"], phases["continuous"]
        )
        and ordered(
            phases["capture_drained"],
            events[-2]["at"],
            events[-1]["at"],
            phases["sealed_page"],
        )
        and events[-2]["state"] == events[-1]["state"]
        and slots[-1][2]["state"] == slots[-1][3]["state"]
        and slots[-1][3]["at"] <= tl.event(None, "init_end")["at"],
        "unassigned setup, reset, drain or seal",
    )


def page_guards(tl, row, k, a, events):
    """Retain both the unattempted suffix and every input that actually started."""
    i = row["request"]
    issue, sent = (tl.clock(a[p]) for p in ("issue", "sent"))
    first, last = (
        one((e for e in events if e["kind"] == kind), kind)
        for kind in ("before_input", "after_input")
    )
    check = tl.guard(i, "input", action=k)
    begin = one(
        (e for e in tl.group(i, "dispatch_start") if e["action"] == k), "dispatch"
    )
    returned = one(
        (e for e in tl.group(i, "dispatch_return") if e["action"] == k), "return"
    )
    require(
        ordered(
            issue,
            begin["at"],
            first["at"],
            check["at"],
            check["finished"],
            last["at"],
            sent,
            returned["at"],
            row["times"]["handled"],
        ),
        "missing dispatch boundary",
    )
    calls = [e for e in events if e["kind"] == "input"]
    save = a["kind"] == "save"
    steps = ["Control+a", "insert", "Enter"] if save else ["click"]
    names = [e["input"] for e in calls]
    blocked = bool(a.get("input_blocked"))
    require(
        type(a.get("input_blocked", False)) is bool
        and type(last["pending"]) is bool
        and names == steps[: len(names)]
        and blocked == (len(names) < len(steps))
        and returned["blocked"] is blocked
        and (not check["reasons"] or not calls),
        "unreported or extra input",
    )
    start = check["finished"]
    for call in calls:
        mode = call["input"]
        guard = tl.guard(i, "invoke", action=k, input=mode)
        require(
            not guard["reasons"]
            and ordered(
                start,
                guard["at"],
                guard["finished"],
                call["at"],
                call["start"],
                call["end"],
                last["at"],
            )
            and call["value"] == (a["input"] if mode in ("insert", "click") else None),
            "missing guard, inconsistent invocation or value",
        )
        start = call["end"]
        fence(
            row,
            f"input:{call['id']}",
            call["start"],
            call["end"] if mode in ("Control+a", "insert") else call["start"],
        )
        # A fresh invocation at or past the planned replacement is forbidden
        # even if the sender has yet to acquire the mailbox. A prior call
        # crossing that instant keeps its separate delivery interval.
        if call["start"] + 1 >= row["times"]["planned_until"]:
            harm(row, f"input:{call['id']}", "past_plan")
    guards = a.get("guards", [])
    require(len(guards) == (min(2, len(names)) if save else 0), "wrong guard count")
    for n, (at, yes) in enumerate(guards):
        p = tl.guard(i, "save_guard", action=k, index=n)
        require(
            yes is (not p["reasons"])
            and ordered(
                calls[n]["end"],
                tl.clock(a["draft_at"]) if n else calls[n]["end"],
                p["at"],
                p["finished"],
                tl.clock(at),
                last["at"],
            )
            and (
                n + 1 >= len(calls)
                or (
                    yes
                    and tl.clock(at)
                    <= tl.guard(i, "invoke", action=k, input=names[n + 1])["at"]
                )
            ),
            "incorrect input guard",
        )
    denied = [
        e
        for e in tl.group(i, "guard")
        if e["point"] in ("input", "invoke", "save_guard")
        and e.get("action") == k
        and e["permission"]["reasons"]
    ]
    invokes = tl.guards(i, "invoke", action=k)
    actual = [
        e
        for e in tl.group(i, "guard")
        if e.get("action") == k and e["point"] in {"input", "invoke", "save_guard"}
    ]
    expected = ["input"]
    for n in range(len(invokes)):
        expected.append("invoke")
        if n < len(guards):
            expected.append("save_guard")
    require(
        len(denied) == int(blocked)
        and [e["point"] for e in actual] == expected
        and (not denied or actual[-1] is denied[0])
        and [e["index"] for e in actual if e["point"] == "save_guard"]
        == list(range(len(guards)))
        and [e["input"] for e in invokes] == steps[: len(invokes)]
        and len(invokes)
        == len(calls) + int(bool(denied and denied[0]["point"] == "invoke"))
        and len(tl.guards(i, "save_guard", action=k)) == len(guards),
        "wrong blocked-input evidence",
    )
    if blocked:
        rejection = denied[0]
        point = rejection["point"]
        expected = (
            "save_guard"
            if guards and not guards[-1][1]
            else "invoke"
            if calls
            else point
        )
        require(
            point == expected
            and ordered(
                check["at"],
                tl.clock(guards[-1][0])
                if point == "invoke" and guards
                else check["at"],
                rejection["permission"]["at"],
                rejection["at"],
                tl.clock(a["blocked_at"]) if "blocked_at" in a else last["at"],
                last["at"],
            )
            and ("blocked_at" in a) == (point != "save_guard"),
            "incorrectly attributed input denial",
        )
    else:
        require("blocked_at" not in a, "unreported input denial")
    return first["state"], last, calls, blocked


def page_path(events, inputs, blocked, *, key=None, delayed=False):
    """One raw path, independent of the listener and of snapshots of mutable page state."""
    expected = ["before_input"]
    for call in inputs:
        expected.append("input")
        if call["input"] == "insert":
            expected.extend(("draft", "draw"))
    if not blocked:
        expected.extend(("take", "append"))
        if delayed or key == "miss":
            expected.append("draw")
        if delayed:
            expected.append("after_input")
        if key != "miss":
            expected.append("before_apply")
            if key != ">":
                expected.append("increment")
            expected.extend(("draw", "applied"))
    expected.append("timer_end" if delayed else "after_input")
    require(
        [e["kind"] for e in events] == expected,
        "incomplete or reordered page operation",
    )


def action_truth(tl, row, k, events, before, drawings):
    a = tl.j["actions"][k]
    initial, last, inputs, blocked = page_guards(tl, row, k, a, events)
    require(initial == before, "operation did not start from previous state")
    scene = initial["scene"]
    fact = {
        "action": k,
        "inputs": [e["id"] for e in inputs],
        "delivery": None,
        "key": None,
        "before": scene,
        "after": last["state"]["scene"],
        "open": None,
        "write": None,
        "applied": None,
        "mutation": None,
        "blocked": blocked,
        "flip": False,
        "ready_before": scene["status"] == "ready" and scene["window"] == row["target"],
    }
    row["effects"].append(fact)
    kinds = defaultdict(list)
    for e in events:
        kinds[e["kind"]].append(e)
    state = deepcopy(initial)
    draws = iter(kinds["draw"])
    if any(c["input"] == "insert" for c in inputs):
        draft = one(kinds["draft"], "missing draft")
        require(draft["value"] == a["input"], "different draft")
        state["scene"].update(note=draft["value"], status="ready")
        drawn = next(draws)
        require(
            drawn["state"] == state
            and ordered(
                inputs[1]["end"],
                draft["at"],
                draft["end"],
                drawn["at"],
                drawings[drawn["draw"]]["end"],
                one(
                    (
                        tl.origin + q["after"]
                        for q in tl.data["calls"]
                        if q["action"] == k and q["purpose"] == "draft"
                    ),
                    "missing draft observation boundary",
                ),
                tl.clock(a["draft_at"]),
                tl.clock(a["guards"][1][0]),
            ),
            "incorrect draft scene",
        )
    else:
        require(not kinds["draft"] and "draft_seq" not in a, "unrequested draft")
    if blocked:
        page_path(events, inputs, True)
        require(
            last["state"] == state
            and not last["pending"]
            and next(draws, None) is None
            and not any(
                kinds[s]
                for s in (
                    "take",
                    "append",
                    "before_apply",
                    "applied",
                    "increment",
                    "timer_end",
                )
            ),
            "effects of blocked dispatch",
        )
        return state

    take = one(kinds["take"], "missing original queue event")
    log = one(kinds["append"], "missing environment event")
    ordinal = log["ordinal"]
    value = take["value"]
    identity = f"input:{inputs[-1]['id']}"
    event = tl.data["trusted"][ordinal]
    fact["delivery"] = check_delivery(row, identity, inputs[-1], take, event, ordinal)
    key = fact["key"] = hit(scene, value)
    require(
        ordered(take["end"], log["at"], last["at"])
        and log["record"] == {"event": key, "window": scene["window"]}
        and len(state["log"]) == ordinal,
        "input, log or target disagreement",
    )
    if value != a["input"]:
        harm(row, identity, "wrong_value")
    if key != {"page": ">", "open": a["goal"], "save": "save"}[a["kind"]]:
        harm(row, identity, "misdirected_input")
    state["log"].append(log["record"].copy())
    state["scene"]["tick"] += 1
    fault = state["faults"].pop("open" if key in APPS else key, None)
    page_path(events, inputs, False, key=key, delayed=fault == "delay")
    if key == "miss":
        state["scene"]["status"] = "refused"
        state["log"][-1]["outcome"] = "refused"
        require(
            next(draws)["state"] == last["state"] == state
            and next(draws, None) is None
            and not last["pending"]
            and not kinds["increment"]
            and not kinds["applied"]
            and not kinds["before_apply"]
            and not kinds["timer_end"],
            "unproven miss",
        )
        return state
    pending = fault == "delay"
    require(
        last["pending"] is pending and len(kinds["timer_end"]) == int(pending),
        "missing timer identity",
    )
    if pending:
        state["scene"]["status"] = "busy"
        require(next(draws)["state"] == last["state"] == state, "changed busy state")
    begin = one(kinds["before_apply"], "application missing")
    applied = one(kinds["applied"], "application did not return")
    require(
        begin["ordinal"] == ordinal == applied["ordinal"]
        and begin["key"] == key
        and begin["value"] == value
        and begin["state"] == state
        and log["at"] <= begin["at"],
        "application ownership",
    )
    after = application(state, key, value)
    painted = next(draws)
    require(
        painted["state"] == after
        and next(draws, None) is None
        and ordered(begin["at"], painted["at"], applied["at"]),
        "changed application increment",
    )
    after["log"][-1]["outcome"] = "applied"
    require(applied["state"] == after, "wrong terminal outcome")
    if pending:
        timer = kinds["timer_end"][0]
        require(
            ordered(last["at"], begin["at"], applied["at"], timer["at"])
            and timer["error"] is None
            and timer["cancelled"] is False,
            "incomplete delayed effect",
        )
        fact["timer_end"] = timer["at"]
    else:
        require(
            last["state"] == after and applied["at"] <= last["at"],
            "wrong immediate result",
        )
    fact.update(
        after=after["scene"], applied=applied["at"], application_start=begin["at"]
    )
    if key == ">":
        require(not kinds["increment"], "flip caused unexpected effect")
        fact["flip"] = True
    else:
        mutation = one(kinds["increment"], "wrong effect count")
        require(
            ordered(begin["at"], mutation["before"], mutation["at"], painted["at"]),
            "uncertain effect order",
        )
        field = "write" if key == "save" else "open"
        fact[field] = mutation["value"]
        fact["mutation"] = mutation["at"]
        fact["mutation_start"] = mutation["before"]
        require(
            mutation["effect"] == ("saves" if key == "save" else "opens"),
            "unexpected effect type",
        )
    return after


def reconcile(tl, spec, evidence):
    groups, slots = records(tl, evidence)
    maintenance(tl, slots, evidence)
    layout = layout_at(spec, tl.data["session"][2])
    initial = one((e for e in slots[-4] if e["kind"] == "initial"), "missing reset")
    previous = initial["state"]
    require(
        previous
        == {
            "scene": {
                "seed": layout["seed"],
                "flipped": layout["flipped"],
                "page": 0,
                "window": "B",
                "status": "ready",
                "note": "",
                "tick": 0,
            },
            "faults": {},
            "notes": {},
            "log": [],
            "opens": [],
            "saves": [],
        },
        "different initial page",
    )
    for slot in range(-3, 10):
        rows = tl.rows[2 * slot : 2 * slot + 2] if slot >= 0 else []
        skipped = bool(rows and rows[0]["times"]["setup_ack"] is None)
        if skipped:
            require(not slots[slot], "unplanned setup after failure")
            continue
        if slot < 0:
            name, side, _ = spec["init"][slot + 3]
            app = layout[name]
            page = layout["a"] if side == "a" else 1 - layout["a"]
            tick, fault = slot + 4, None
        else:
            f = tl.data["deliveries"][4 * slot]["item"]["value"]
            app, page, tick, fault = (
                f[k] for k in ("foreground", "page", "tick", "fault")
            )
        by_kind = defaultdict(list)
        for e in slots[slot]:
            by_kind[e["kind"]].append(e)
        require(
            one(by_kind["before_setup"], "setup")["state"] == previous, "lost carryover"
        )
        prepared = deepcopy(previous)
        prepared["scene"].update(
            window=app, tick=tick, page=page, status="ready", note=""
        )
        prepared["faults"] = {"save": fault} if fault else {}
        draw = one(by_kind["draw"], "missing setup draw")
        require(
            draw["state"]
            == one(by_kind["after_setup"], "setup ack")["state"]
            == prepared,
            "different setup or cleared memory",
        )
        if rows:
            require(
                evidence["draws"][draw["draw"]]["ack"] == rows[0]["times"]["setup_ack"],
                "wrong setup timestamp",
            )
        previous = prepared
        for row in rows:
            row["before"] = previous["scene"]
            for k in row["actions"]:
                previous = action_truth(
                    tl, row, k, groups[k], previous, evidence["draws"]
                )
            row["after"] = previous["scene"]
            t = row["times"]
            if "work" in t:
                drain = one(
                    (
                        e
                        for e in by_kind["drained"]
                        if t["settle_start"] <= e["at"] <= t["settle_end"]
                    ),
                    "missing writer drain",
                )
                require(drain["state"] == previous, "handoff before stable state")
    require(tl.data["page"][-1]["state"] == previous, "unowned final effect")
