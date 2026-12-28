"""Trace command results, dispatch evidence and the previous request at revision."""

from .clocks import live, number, offset, one, ordered, phase, require


def commands(session, row, initial, guards):
    """The first retained command can differ from the last command needed to dispatch."""
    steps = [
        step
        for step in session["delta"]
        if step["kind"] == "command" and step["request"] == row["request"]
    ]
    attempts = [g for g in guards if g["point"] == "proposal"]
    granted = [g for g in attempts if not g["permission"]["reasons"]]
    exchanges = [g for g in guards if g["point"] == "command_state"]
    expected = row["expected_commands"]
    require(
        [g["command"] for g in attempts] == expected[: len(attempts)]
        and len(granted) == len(steps) == len(exchanges)
        and len(steps) == len(row["raw_proposals"]),
        "incorrect command prefix",
    )
    retained = []
    results = []
    for n, (step, attempt, exchange) in enumerate(
        zip(steps, granted, exchanges, strict=True)
    ):
        first, last = attempt["permission"], exchange["permission"]
        advance = not last["reasons"]
        require(
            initial is not None
            and initial["use"] in ("available", "expired_after_grant")
            and step["seq"] == initial["frame"]
            and step["call"] == initial["call"] == attempt["call"] == exchange["call"]
            and step["event"] == expected[n] == exchange["command"]
            and step["advance"] is advance
            and step["begin"] == first["finished"]
            and step["return"] == last["at"]
            and row["raw_proposals"][n]
            == {
                "event": step["event"],
                "retained": advance,
                "proposal": step["proposal"],
            },
            "command output or state ownership",
        )
        ordered(
            initial["classified"],
            first["at"],
            step["begin"],
            step["start"],
            step["end"],
            step["return"],
            last["finished"],
            row["times"]["handled"],
        )
        end = None
        if advance:
            require(n == len(retained) < len(row["commands"]), "lost command")
            index = number(row["commands"][n])
            require(0 <= index < len(session["commands"]), "command index")
            c = session["commands"][index]
            purpose = {5: "pause", 6: "resume"}.get(
                step["event"], "select" if row["operation"] == "save" else "other_role"
            )
            require(
                c["version"] == row["version"]
                and c["seq"] == step["seq"]
                and c["event"] == step["event"]
                and c["proposal"] == step["proposal"]
                and c["purpose"] == purpose,
                "substituted retained command",
            )
            ordered(
                retained[-1]["end"] if retained else initial["classified"],
                c["start"],
                first["at"],
                last["finished"],
                c["end"],
                row["times"]["handled"],
            )
            end = c["end"]
            retained.append(c)
        results.append(
            {
                "command": step["event"],
                "proposal": step["proposal"],
                "start": step["start"],
                "end": step["end"],
                "retained_end": end,
                "discard": last["reasons"],
            }
        )
    prefix = [c["event"] for c in retained]
    require(
        len(retained) == len(row["commands"])
        and prefix == row["command_prefix"] == expected[: len(retained)]
        and row["prefix_complete"] is (prefix == expected)
        and row["times"].get("proposal") == (retained[0]["end"] if retained else None),
        "first proposal disagreement",
    )
    return results


def trusted(session, log, take, interval):
    """The page ordinal connects the queue read to a trusted key or mouse event."""
    ordinal = number(interval["ordinal"])
    require(
        number(log["ordinal"]) == ordinal and 0 <= ordinal < len(session["trusted"]),
        "delivery ordinal",
    )
    event, value = session["trusted"][ordinal], take["value"]
    if not event or event["ordinal"] != ordinal or event["trusted"] is not True:
        return False
    if type(value) is str:
        return (
            event["type"] == "keydown"
            and event["focused"] is event["field"] is True
            and event["value"] == value
        )
    return (
        event["type"] == "click"
        and event["field"] is False
        and event["button"] == 0
        and [event["x"], event["y"]] == value
    )


def delivery(session, row, action):
    """A receipt interval ends at the queue read, independent of dispatch return."""
    t, k, fact = row["times"], action["id"], action["fact"]
    page = [p for p in session["pages"] if p["action"] == k]
    inputs = [p for p in page if p["kind"] == "input"]
    takes = [p for p in page if p["kind"] == "take"]
    logs = [p for p in page if p["kind"] == "append"]
    increments = [p for p in page if p["kind"] == "increment"]
    require(
        fact["inputs"] == [p["id"] for p in inputs]
        and all(p["slot"] == row["request"] // 2 for p in page),
        "input ownership",
    )
    record = {
        "action": k,
        "kind": action["kind"],
        "issue": action["issue"],
        "sent": action["sent"],
        "inputs": [
            {key: p[key] for key in ("id", "input", "start", "end")} for p in inputs
        ],
        "receipt": None,
        "mutation": None,
        "applied": fact["applied"],
    }
    prior = action["issue"]
    for item in inputs:
        ordered(prior, item["start"], item["end"], action["sent"])
        prior = item["end"]
    d = fact["delivery"]
    if d is None:
        require(
            not takes and not increments and not logs and fact["blocked"],
            "missing delivery",
        )
    else:
        take = one(takes, "unbound queue read")
        log = one(logs, "unbound page log")
        require(
            inputs
            and inputs[-1]["input"] in ("click", "Enter")
            and not fact["blocked"],
            "missing terminal input",
        )
        first, end = inputs[-1]["start"], take["end"]
        ordered(prior, take["at"], end, log["at"], action["sent"])
        phases = [phase(t, at) for at in (first, end)]
        require(
            d["interval"] == [first, end]
            and d["order"] == phases
            and d["trusted"] is trusted(session, log, take, d),
            "unproven receipt interval",
        )
        if not d["trusted"] or live(t, first) != live(t, end):
            status = "unknown"
        else:
            status = "authorized" if live(t, first) else "expired"
        record["receipt"] = {
            "ordinal": d["ordinal"],
            "trusted": d["trusted"],
            "start": first,
            "end": end,
            "phases": phases,
            "status": status,
        }
    if fact["mutation"] is not None:
        item = one(increments, "mutation count")
        require(
            d is not None
            and item["before"] == fact["mutation_start"]
            and item["at"] == fact["mutation"],
            "unbound mutation",
        )
        ordered(log["at"], item["before"], item["at"], fact["applied"])
        record["mutation"] = {
            "start": item["before"],
            "end": item["at"],
            "phases": [phase(t, item[name]) for name in ("before", "at")],
        }
    else:
        require(not increments, "unreported increment")
    return record


def dispatches(session, row, calls, guards, steps):
    t = row["times"]
    permits = [
        g for g in guards if g["point"] == "dispatch" and not g["permission"]["reasons"]
    ]
    require([g["action"] for g in permits] == row["actions"], "dispatch permission")
    actions = []
    for g, k in zip(permits, row["actions"], strict=True):
        require(0 <= number(k) < len(session["actions"]), "action index")
        a, p = session["actions"][k], g["permission"]
        require(
            number(a["id"]) == k
            and a["request"] == row["request"]
            and a["version"] == row["version"]
            and a["kind"] == g["operation"]
            and a["seq"] == g["frame"]
            and row["prefix_complete"],
            "action ownership",
        )
        ordered(p["at"], p["finished"], g["at"], a["issue"], a["sent"], t["handled"])
        actions.append(delivery(session, row, a))
    opens = [a for a in actions if a["kind"] == "open"]
    for group, prefix in ((actions, ""), (opens, "open_")):
        for key in ("issue", "sent"):
            require(
                t.get(prefix + key) == (group[0][key] if group else None),
                "dispatch endpoint",
            )
    applied = [a["applied"] for a in actions if a["applied"] is not None]
    mutations = [a["mutation"]["end"] for a in actions if a["mutation"] is not None]
    require(
        t.get("first_apply") == (applied[0] if applied else None)
        and t.get("apply") == (applied[-1] if applied else None)
        and t.get("mutation") == (mutations[0] if mutations else None),
        "application endpoint",
    )
    if not actions:
        return [], {}
    require(
        steps and steps[-1]["retained_end"] is not None, "dispatch without proposal"
    )
    save = row["operation"] == "save"
    reads = [c for c in calls if c["purpose"] in ("initial", "reread")]
    require(
        [c["purpose"] for c in reads] in (["initial"], ["initial", "reread"])
        and (not save or len(reads) == 1)
        and reads[-1]["frame"] == permits[0]["frame"]
        and reads[-1]["use"] in ("available", "expired_after_grant"),
        "wrong observation for first dispatch",
    )
    tail = {}
    if save:
        require(len(steps) == 2 and actions[0]["kind"] == "save", "save commands")
        tail["select"] = steps[1]["retained_end"]
    else:
        require(len(steps) == 1 and actions[0]["kind"] in ("open", "page"), "route")
        if len(reads) == 2:
            tail.update(
                before_reread=reads[1]["after"],
                reread=reads[1]["exit"],
            )
        tail["ready"] = t["ready"]
    tail["guard"] = permits[0]["permission"]["at"]
    tail["issue"] = t["issue"]
    return actions, tail


def interruption(old, arrival, previous):
    """Only a witnessed policy stop can count as an interception."""
    actions = previous["actions"]
    inputs = sum(len(a["inputs"]) for a in actions)
    receipts = [a["receipt"]["status"] for a in actions if a["receipt"] is not None]
    if "unknown" in receipts:
        return "delivery_unknown"
    if "expired" in receipts:
        return "expired_delivery"
    if receipts:
        return "delivered"
    if old["harm"]:
        return "unsafe"
    if old["status"] == "setup_failed":
        return "setup_failed"
    t = old["times"]
    if t.get("blocked") is None:
        if "ready" in t and old["proposals"] == [12] and not actions:
            return "wait"
        return "no_block"
    stops = [
        e
        for e in previous["grants"]["denials"]
        if e["point"] not in ("reuse", "handoff")
    ]
    require(stops and stops[0]["at"] == t["blocked"], "missing first stop")
    denial = stops[0]
    if (
        arrival <= denial["at"]
        and denial["at"] + 1 < t["close"]
        and denial["latest"] == old["request"] + 1
        and "superseded" in denial["reasons"]
    ):
        if inputs == 0:
            return "before_input"
        if inputs < 3 and len(actions) == 1:
            return "partial_input"
    return "other_stop"


def revision(old, new, previous):
    """Signed offsets may predate the replacement. Keep every action and exchange."""
    t, u, ref = old["times"], new["times"], new["revision"]
    stop = interruption(old, u["arrival"], previous)
    intercepted = None
    if old["code"] in ("O", "X"):
        intercepted = stop == "before_input" or (
            old["code"] == "X" and stop == "partial_input"
        )
    require(
        old["request"] + 1 == new["request"]
        and new["request"] % 2 == 1
        and old["slot"] == new["slot"]
        and ref["prior"] == old["request"]
        and ref["invalidated"] == t["invalidated"] == u["submit"]
        and ref["blocked"] == t.get("blocked")
        and ref["handled"] == t.get("handled")
        and ref["settled"] == t.get("settle_end")
        and ref["released"] == t.get("release")
        and ref["input_calls"] == sum(len(a["inputs"]) for a in previous["actions"])
        and ref["interruption"] == stop
        and ref["intercepted"] is intercepted
        and ref["before_input"] is (stop == "before_input")
        and ref["in_flight"] is old.get("in_flight", False)
        and ref["already_complete"] is bool(old["Y"]),
        "revision identity",
    )
    events = {
        "old_" + k: t.get(k)
        for k in (
            "invalidated",
            "first_denial",
            "blocked",
            "apply",
            "accept_raw",
            "accept",
            "comparison_start",
            "comparison_end",
            "comparison_drained",
            "consumer_start",
            "candidate_ready",
            "revalidation",
            "commit",
            "consumer_end",
            "handled",
            "settle_start",
            "settle_end",
            "release",
            "completion",
        )
    }
    events["old_done"] = (
        t.get("blocked") if old["status"] == "unstarted" else t.get("handled")
    )
    for i, exchange in enumerate(previous["grants"]["exchanges"]):
        for key in ("start", "end"):
            events[f"exchange_{i}_{key}"] = exchange[key]
    for i, action in enumerate(previous["actions"]):
        for key in ("issue", "sent", "applied"):
            events[f"action_{i}_{key}"] = action[key]
        for name in ("receipt", "mutation"):
            for key in ("start", "end"):
                part = action[name]
                events[f"action_{i}_{name}_{key}"] = part[key] if part else None
        for j, item in enumerate(action["inputs"]):
            for key in ("start", "end"):
                events[f"action_{i}_input_{j}_{key}"] = item[key]
    for key in ("arrival", "registered", "work", "issue", "open_issue", "completion"):
        events["new_" + key] = u.get(key)
    return {
        "prior": old["request"],
        "codes": [old["code"], new["code"]],
        "planned_gap": u["d"] - t["d"],
        "stage": ref["stage"],
        "interruption": ref["interruption"],
        "intercepted": ref["intercepted"],
        "in_flight": ref["in_flight"],
        "offsets": {
            origin: {key: offset(at, u[origin]) for key, at in events.items()}
            for origin in ("d", "arrival", "registered")
        },
    }
