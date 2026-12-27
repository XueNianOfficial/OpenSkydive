"""Action, check, revision and net work diagnostics. No membership changes to the pairs."""

from collections import Counter, defaultdict

from . import require
from .ledger import ns
from .paired import distribution, paired_times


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
        }
        terminal = (
            a["checks"][-1]["verdict"]
            if a["checks"] and not a.get("timed_out")
            else None
        )
        actions.append(
            {
                **parameters,
                **clocks,
                "verdict": terminal,
                "checks": len(a["checks"]),
                "timed_out": bool(a.get("timed_out")),
                "interrupted": bool(a.get("interrupted")),
                "rejects": sum(q["reject_end"] - q["reject_begin"] for q in calls),
                "durations": {
                    f"{origin}_{end}": elapsed(clocks[end], clocks[origin])
                    for origin in ("issue", "sent")
                    for end in ("observe", "raw_read", "signal", "last_check")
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
            "old_consumer": old["times"].get("consumer_end"),
            "work": t.get("work"),
            "issue": t.get("issue"),
            "open": t.get("open_issue"),
            "finish": t.get("completion"),
        }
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


def describe(tl, vision, observations):
    actions, waits = action_clocks(tl, vision, observations)
    return {
        "actions": actions,
        "waits": waits,
        "revisions": revision_clocks(tl),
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
        rates, counts = Counter(), Counter()
        merged = defaultdict(list)
        for s in available:
            details = s["detail"]
            for key, group in details["frames"].items():
                sums[key].update(group)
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
                f"{start}_{end}"
                for start in ("issue", "sent")
                for end in ("observe", "raw_read", "signal", "last_check")
            ]
            by_action[kind] = includes(group, keys, nested=True)
        revisions = {}
        for code in ("U", "V", "all"):
            group = [r for r in merged["revisions"] if code in ("all", r["code"])]
            revisions[code] = {
                "n": len(group),
                "stages": dict(Counter(r["stage"] for r in group)),
                "in_flight": sum(r["in_flight"] for r in group),
                "before_input": sum(r["before_input"] for r in group),
                "already_complete": sum(r["already_complete"] for r in group),
                "writer_wait": distribution([r["wait"] for r in group]),
                "drain": distribution([r["drain"] for r in group]),
                "intervals": (
                    includes(group, group[0]["durations"], nested=True) if group else {}
                ),
            }
        summary[arm] = {
            "sessions": len(available),
            "frames": {k: dict(v) for k, v in sums.items()},
            "rates": {**rates, "by_use": dict(counts)},
            "actions": by_action,
            "revisions": revisions,
            "waits": includes(merged["waits"], ("wait_read", "enter_read")),
            "rejections": includes(
                merged["rejects"],
                (
                    "entry_to_reject",
                    "reject_to_return",
                    "next_start",
                    "next_return",
                ),
            ),
            "startup": distribution([s["cost"]["startup"] for s in available]),
            "shutdown": distribution([s["cost"]["shutdown"] for s in available]),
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
