"""Action, check, revision and net work diagnostics. No membership changes to the pairs."""

from collections import Counter, defaultdict

from . import require
from .ledger import ns
from .paired import distribution, paired_times

ACTION_ENDS = (
    "observe",
    "raw_read",
    "signal",
    "last_check",
    "terminal_at",
    "comparison_start",
    "comparison_end",
    "comparison_drained",
)
REVISION_ENDS = (
    "invalidated",
    "blocked",
    "old_done",
    "old_settle",
    "old_release",
    "old_apply",
    "old_comparison",
    "old_comparison_drained",
    "old_consumer",
    "work",
    "issue",
    "open",
    "finish",
)


def elapsed(end, start):
    return None if end is None or start is None else end - start


def first(values):
    return next((v for v in values if v is not None), None)


def action_clocks(tl, vision, observations):
    """Never substitute a later successful call for a missing next check after WAIT."""
    windows = observations["windows"]
    actions, waits = [], []
    for k, a in enumerate(tl.j["actions"]):
        owner = tl.by_version[a["version"]]
        calls = [
            vision.calls[i]
            for i in owner["calls"]
            if windows[i]["action"] == k and windows[i]["purpose"] == "verify"
        ]
        parameters = {
            "action": k,
            "request": owner["request"],
            "code": owner["code"],
            "kind": a["kind"],
        }
        pending = a.get("comparison_timeout")
        timed = bool(a.get("timed_out"))
        terminal = a["checks"][-1] if a["checks"] and not timed else None
        waiting = a["checks"] if timed else a["checks"][:-1]
        require(
            len(calls) == len(a["checks"]) + int(timed)
            and all(c["verdict"] == "wait" for c in waiting)
            and (terminal is None or terminal["verdict"] in ("accept", "retry"))
            and (bool(a.get("interrupted")) == (not calls))
            and (
                not timed
                or ((pending is None) == (calls[-1]["disposition"] == "aborted"))
            ),
            "terminal verdict or timeout count differs from actual calls",
        )
        require(
            not pending
            or (
                timed
                and a["kind"] == "save"
                and calls
                and pending["call"] == calls[-1]["id"]
                and pending["check"] == len(a["checks"])
                and "read" in calls[-1]
                and owner.get("consumer") is None
            ),
            "comparison drain misreported as a check or consumption",
        )
        comparisons = {
            key: owner["times"][key] - tl.origin
            if a["kind"] == "save" and key in owner["times"]
            else None
            for key in ("comparison_start", "comparison_end", "comparison_drained")
        }
        require(
            comparisons["comparison_drained"]
            == (ns(pending["drained"]) if pending else None),
            "different drain clock",
        )
        clocks = {
            "issue": ns(a["issue"]),
            "sent": ns(a["sent"]),
            "observe": first(windows[q["id"]]["effective"] for q in calls),
            "raw_read": first(q.get("exit") for q in calls if "read" in q),
            "signal": first(
                ns(vision.observations[windows[q["id"]]["first_real"]]["published_at"])
                for q in calls
                if windows[q["id"]]["first_real"] is not None
            ),
            "last_check": ns(a["checks"][-1]["at"]) if a["checks"] else None,
            "terminal_at": ns(terminal["at"]) if terminal else None,
            **comparisons,
        }
        actions.append(
            {
                **parameters,
                **clocks,
                "verdict": terminal["verdict"] if terminal else None,
                "checks": len(a["checks"]),
                "waits": sum(c["verdict"] == "wait" for c in a["checks"]),
                "calls": len(calls),
                "effects": sum("read" in q for q in calls),
                "timed_out": timed,
                "comparison_timeout": pending is not None,
                "read_timeout": timed and pending is None,
                "interrupted": bool(a.get("interrupted")),
                "rejects": sum(q["reject_end"] - q["reject_begin"] for q in calls),
                "durations": {
                    f"{origin}_{end}": elapsed(clocks[end], clocks[origin])
                    for origin in ("issue", "sent")
                    for end in ACTION_ENDS
                },
            }
        )
        for n, check in enumerate(a["checks"]):
            if check["verdict"] != "wait":
                continue
            q = calls[n + 1] if n + 1 < len(calls) else None
            w = windows[q["id"]] if q is not None else {}
            at = ns(check["at"])
            ready = w.get("effective")
            start = q["start"] if q else None
            waits.append(
                {
                    **parameters,
                    "check": n,
                    "at": at,
                    "next_call": q["id"] if q else None,
                    "start": start,
                    "effective": ready,
                    "usage": w.get("use"),
                    "first": w.get("first"),
                    "first_after": w.get("first_after"),
                    "first_real": w.get("first_real"),
                    "source": w.get("used"),
                    "strict": w.get("strict"),
                    "wait_read": elapsed(ready, at),
                    "enter_read": elapsed(ready, start),
                }
            )
    return actions, waits


def revision_clocks(tl):
    results = []
    for i in range(1, 20, 2):
        new, old = tl.rows[i], tl.rows[i - 1]
        record = new["revision"]
        t = new["times"]
        end = old["times"].get("handled")
        if end is None and old["status"] == "unstarted":
            end = old["times"]["blocked"]
        stages = {
            "invalidated": record["invalidated"],
            "blocked": record["blocked"],
            "old_done": end,
            "old_settle": record["settled"],
            "old_release": record["released"],
            "old_apply": old["times"].get("apply"),
            "old_comparison": old["times"].get("comparison_end"),
            "old_comparison_drained": old["times"].get("comparison_drained"),
            "old_consumer": old["times"].get("consumer_end"),
            "work": t.get("work"),
            "issue": t.get("issue"),
            "open": t.get("open_issue"),
            "finish": t.get("completion"),
        }
        require(tuple(stages) == REVISION_ENDS, "revision clock mismatch")
        results.append(
            {
                **record,
                "request": i,
                "code": new["code"],
                "previous": old["code"],
                "gap": t["d"] - old["times"]["d"],
                "wait": new["writer_wait"],
                "drain": sum(duration for _, duration in new["settle_blocks"]),
                "stages": stages,
                "durations": {
                    f"{origin}_{name}": elapsed(when, t[origin])
                    for origin in ("arrival", "d", "registered")
                    for name, when in stages.items()
                },
            }
        )
    return results


def stratify(tl, observations, actions):
    """Frame attribution uses the entry call; a rejection is also counted by its real call."""
    names = (
        "different",
        "replaced",
        "unencoded",
        "original_reuse",
        "eligible",
        "forced",
        "actual_cache",
        "real",
        "published",
        "same_reject",
        "other_reject",
        "same_read",
        "later_read",
        "unread",
    )
    table = defaultdict(Counter)
    for item in observations["frames"]:
        k = item.get("action")
        kind = tl.j["actions"][k]["kind"] if k is not None else "no_action"
        check = item.get("check")
        which = (
            ("wait" if check else "first")
            if check is not None
            else item.get("purpose", "none")
        )
        keys = {"all", f"kind:{kind}", f"phase:{which}", f"{kind}:{which}"}
        if item["different"]:
            keys.add("changed")
        if item.get("request") is not None:
            r = tl.rows[item["request"]]
            route = (
                "save"
                if r["operation"] == "save"
                else (
                    "unattempted"
                    if "actual_page_change" not in r
                    else "cross"
                    if r["actual_page_change"]
                    else "direct"
                )
            )
            keys.update((f"actual:{route}", f"code:{r['code']}"))
        if item["eligible"]:
            keys.add("eligible")
        if item["forced"]:
            keys.add("forced")
        if item["category"] == "risk":
            keys.add("risk")
        for key in keys:
            c = table[key]
            c["captures"] += 1
            if item["category"] is not None:
                c["entries"] += 1
                c["entry_" + item["category"]] += 1
            if item["source_read"] is not None:
                c["consumed"] += 1
            if item["rejected"] is not None:
                c["rejections"] += 1
            for field in names:
                c[field] += int(item[field])
    actual = observations["rejections"]
    require(
        sum(a["rejects"] for a in actions)
        == sum(r["check"] is not None for r in actual),
        "check rejection accounting",
    )
    return {
        "frames": {key: dict(c) for key, c in table.items()},
        "rejection_rates": {
            "requests": len(tl.rows),
            "rejections": len(actual),
            "affected_requests": len(
                {r["request"] for r in actual if r["request"] is not None}
            ),
            "actions": len(actions),
            "verification_calls": sum(a["calls"] for a in actions),
            "evaluations": sum(a["effects"] for a in actions),
            "recorded_checks": sum(a["checks"] for a in actions),
            "read_timeouts": sum(a["read_timeout"] for a in actions),
            "comparison_timeouts": sum(a["comparison_timeout"] for a in actions),
            "without_terminal": sum(a["terminal_at"] is None for a in actions),
            "checked_actions": sum(bool(a["checks"]) for a in actions),
            "checked_with_reject": sum(
                bool(a["checks"] and a["rejects"]) for a in actions
            ),
            "checked_rejections": sum(a["rejects"] for a in actions if a["checks"]),
            "by_use": dict(
                Counter(
                    f"{tl.j['actions'][r['action']]['kind']}:{'wait' if r['check'] else 'first'}"
                    if r["check"] is not None
                    else "other"
                    for r in actual
                )
            ),
        },
    }


def request_groups(rows, actions, windows):
    """Descriptive denominators only. Never use actual treatment or route for pairing."""
    table = defaultdict(Counter)
    for row in rows:
        group = [actions[k] for k in row["actions"]]
        route = "".join(
            {"page": "p", "open": "o", "save": "s"}[a["kind"]] for a in group
        )
        labels = (
            "all",
            "actions:" + (route or "empty"),
            "wait" if any(a["waits"] for a in group) else "no_wait",
            "eligible" if row["eligible"] else "ineligible",
            "forced" if row["forced"] else "unforced",
            "prefix" if row["prefix_complete"] else "incomplete_prefix",
        )
        for label in labels:
            c = table[label]
            c["assigned"] += 1
            c["with_call"] += int(bool(row["calls"]))
            c["with_read"] += int(
                any(windows[k]["use"] != "aborted" for k in row["calls"])
            )
            c["valid_initial"] += int("read" in row["times"])
            c["dispatched"] += int(bool(row["actions"]))
            c["rejected"] += int(any(a["rejects"] for a in group))
            c["committed"] += int(row.get("committed", False))
            c["in_flight"] += int(row.get("in_flight", False))
            for name in (
                "Y",
                "T_a",
                "T_d",
                "first30_a",
                "first30_d",
                "eligible",
                "forced",
            ):
                c[name] += row[name]
    return {k: dict(v) for k, v in table.items()}


def describe(tl, vision, observations):
    actions, waits = action_clocks(tl, vision, observations)
    return {
        "actions": actions,
        "waits": waits,
        "revisions": revision_clocks(tl),
        "requests": request_groups(tl.rows, actions, observations["windows"]),
        **stratify(tl, observations, actions),
    }


def includes(values, fields, *, nested=False):
    return {
        key: distribution([r["durations"][key] if nested else r[key] for r in values])
        for key in fields
    }


def combined(sessions):
    """Pair only preallocated requests and time segments. Action counts can legitimately differ."""
    summary = {}
    for arm in "CF":
        available = [
            v for k, v in sessions.items() if k.endswith(arm) and v["verified"]
        ]
        sums = defaultdict(Counter)
        requests = defaultdict(Counter)
        rates, counts = Counter(), Counter()
        merged = defaultdict(list)
        for s in available:
            details = s["detail"]
            for key, group in details["frames"].items():
                sums[key].update(group)
            for key, group in details["requests"].items():
                requests[key].update(group)
            for key, number in details["rejection_rates"].items():
                if key == "by_use":
                    counts.update(number)
                else:
                    rates[key] += number
            for name in ("actions", "waits", "revisions"):
                merged[name].extend(details[name])
            merged["rejects"].extend(s["observations"]["rejections"])
        by_action = {}
        for kind in ("open", "page", "save", "all"):
            group = [a for a in merged["actions"] if kind in ("all", a["kind"])]
            keys = [
                f"{start}_{end}" for start in ("issue", "sent") for end in ACTION_ENDS
            ]
            by_action[kind] = includes(group, keys, nested=True)
        revisions = {}
        for code, gap, planned in (
            ("U", None, 24),
            ("V", None, 12),
            ("U", 180, 12),
            ("U", 220, 12),
            ("all", None, 120),
        ):
            group = [
                r
                for r in merged["revisions"]
                if code in ("all", r["code"])
                and (gap is None or r["gap"] == gap * 1_000_000)
            ]
            if gap is not None:
                code = f"{code}:{gap}"
            missing = planned - len(group)
            require(missing >= 0, "too many revision rows")
            absent = [None] * missing
            revisions[code] = {
                "planned": planned,
                "observed": len(group),
                "missing": missing,
                "stages": dict(Counter(r["stage"] for r in group)),
                "interruption": dict(Counter(r["interruption"] for r in group)),
                "input_calls": dict(Counter(str(r["input_calls"]) for r in group)),
                "intercepted": sum(r["intercepted"] is True for r in group),
                "in_flight": sum(r["in_flight"] for r in group),
                "before_input": sum(r["before_input"] for r in group),
                "already_complete": sum(r["already_complete"] for r in group),
                "comparison_active": sum(r["comparison_active"] for r in group),
                "consumer_active": sum(r["consumer_active"] for r in group),
                "writer_wait": distribution([r["wait"] for r in group] + absent),
                "drain": distribution([r["drain"] for r in group] + absent),
                "intervals": {
                    f"{origin}_{end}": distribution(
                        [r["durations"][f"{origin}_{end}"] for r in group] + absent
                    )
                    for origin in ("arrival", "d", "registered")
                    for end in REVISION_ENDS
                },
            }
        observed = len(available) * 20
        require(
            requests["all"]["assigned"] == rates["requests"] == observed,
            "request coverage mismatch",
        )
        coverage = {"planned": 240, "observed": observed, "missing": 240 - observed}
        requests["all"]["assigned"] = 240
        requests["all"].update(coverage)
        for key in ("with_call", "with_read", "valid_initial"):
            requests["all"].setdefault(key, 0)
        rates["requests"] = 240
        missing_sessions = [None] * (12 - len(available))
        summary[arm] = {
            "sessions": len(available),
            "coverage": coverage,
            "frames": {k: dict(v) for k, v in sums.items()},
            "requests": {k: dict(v) for k, v in requests.items()},
            "rates": {**rates, "coverage": coverage, "by_use": dict(counts)},
            "actions": by_action,
            "revisions": revisions,
            "waits": includes(merged["waits"], ("wait_read", "enter_read")),
            "rejections": includes(
                merged["rejects"],
                (
                    "entry_to_reject",
                    "reject_to_return",
                    "reject_to_valid",
                    "next_start",
                    "next_return",
                ),
            ),
            "startup": distribution(
                [s["cost"]["startup"] for s in available] + missing_sessions
            ),
            "shutdown": distribution(
                [s["cost"]["shutdown"] for s in available] + missing_sessions
            ),
        }
    pairs = sorted({name[:-1] for name in sessions})
    result = {}
    for key in ("capture", "reader"):
        groups = {}
        for number in pairs:
            c, f = (sessions[number + arm] for arm in "CF")
            a, b = (
                s["observations"]["work"][key] if s["verified"] else None
                for s in (c, f)
            )
            delta = (
                [y - x for x, y in zip(a["segments"], b["segments"], strict=True)]
                if a and b
                else None
            )
            if delta is not None:
                require(
                    len(delta) == 21 and sum(delta) == b["count"] - a["count"],
                    "net segments",
                )
            groups[number] = {
                "C": a,
                "F": b,
                "delta": delta,
                "net": sum(delta) if delta is not None else None,
                "session_net": b["all"] - a["all"] if a and b else None,
            }
        result[key] = groups
    revised = {}
    for code in ("U", "V"):
        values = []
        for number in pairs:
            c, f = (sessions[number + arm] for arm in "CF")
            for index in (1, 6) if code == "U" else (8,):
                values.append(
                    tuple(
                        s["detail"]["revisions"][index]["durations"]["arrival_issue"]
                        if s["verified"]
                        else None
                        for s in (c, f)
                    )
                )
        revised[code] = paired_times(values)
    return {"arms": summary, "segments": result, "revision_to_issue": revised}
