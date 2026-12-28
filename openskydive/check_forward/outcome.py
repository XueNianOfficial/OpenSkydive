"""Score every assigned position. Never use the trigger or a model acceptance for inclusion."""

from . import MS, require
from .timeline import harm, live
from .truth import APPS, buttons


def endpoints(row, timeline, vision):
    t = row["times"]
    checks = []
    for call in row["calls"]:
        q, read = vision.calls[call], vision.reads[call]
        if q["purpose"] == "initial":
            t["read_entry"] = timeline.origin + q["start"]
            if read["valid"]:
                t["read"] = timeline.origin + q["exit"]
        if q["purpose"] == "verify":
            checks.append(
                {
                    "call": call,
                    "action": q["action"],
                    "check": q["check"],
                    "raw_return": timeline.origin + q["exit"] if "read" in q else None,
                    "valid": read["valid"],
                    "strict": read["strict"],
                    "use": q["disposition"],
                }
            )
    row["checks"] = checks
    for f in row["effects"]:
        a = timeline.j["actions"][f["action"]]
        t.setdefault("issue", timeline.clock(a["issue"]))
        t.setdefault("sent", timeline.clock(a["sent"]))
        if a["kind"] == "open":
            t.setdefault("open_issue", timeline.clock(a["issue"]))
            t.setdefault("open_sent", timeline.clock(a["sent"]))
        if f["mutation"] is not None:
            t.setdefault("mutation", f["mutation"])
        if f["applied"] is not None:
            t.setdefault("first_apply", f["applied"])
            t["apply"] = f["applied"]
        if a["checks"]:
            last = a["checks"][-1]
            if last["verdict"] == "accept":
                t.setdefault("first_accept_raw", timeline.clock(last["at"]))
                if a["kind"] != "page":
                    t["accept_raw"] = timeline.clock(last["at"])
                    if live(row, t["accept_raw"]):
                        t["accept"] = t["accept_raw"]


def legal_delivery(f):
    d = f["delivery"]
    return bool(d and d["trusted"] and set(d["order"]) <= {"live", "sender_late"})


def save(row, actions):
    facts = row["effects"]
    require(len(facts) <= 1, "multiple save attempts")
    row["in_flight"] = False
    if not facts:
        return None
    f = facts[0]
    k = f["action"]
    a, t = actions[k], row["times"]
    expected = [row["target"], f"项目进度{row['request'] // 2:02d}完成"]
    if f["open"] is not None or f["flip"]:
        harm(row, f"application:{k}", "unexpected_navigation")
    if f["write"] is not None and f["write"] != expected:
        harm(row, f"application:{k}", "wrong_write")
    if row.get("committed") and (a["goal"] != expected[0] or f["write"] != expected):
        harm(row, f"commit:{k}", "wrong_memory")
    full = f["write"] == expected and legal_delivery(f)
    if full and not live(row, f["mutation"]):
        if live(row, f["mutation_start"]):
            harm(row, f"application:{k}", "unknown_mutation_order")
        else:
            row["in_flight"] = True
    row["apply_return_late"] = bool(full and not live(row, f["applied"]))
    checks = a["checks"]
    valid = (
        full
        and row["prefix_complete"]
        and a["goal"] == expected[0]
        and a["input"] == expected[1]
        and f["before"]["window"] == expected[0]
        and [g[1] for g in a.get("guards", [])] == [True, True]
        and not f["blocked"]
        and f["key"] == "save"
        and f["after"]["status"] == "saved"
        and checks
        and checks[-1]["verdict"] == "accept"
        and 0 <= checks[-1]["mismatch"] < 0.5
        and row.get("committed") is True
        and "commit" in t
        and len(row["checks"]) == len(checks)
        and all(c["valid"] for c in row["checks"])
    )
    if valid:
        return max(t["apply"], t["accept_raw"], t["consumer_end"])
    return None


def navigation(row, actions):
    facts = row["effects"]
    if not facts:
        return None
    target = row["target"]
    row["actual_page_change"] = target not in buttons(row["before"])
    expected = ([">"] if row["actual_page_change"] else []) + [target]
    active = [f for f in facts if f["delivery"]]
    for n, f in enumerate(active):
        k = f["action"]
        if f["write"] is not None:
            harm(row, f"application:{k}", "unexpected_write")
        if f["open"] is not None:
            if row["code"] == "O" or any(x["open"] for x in active[:n]):
                harm(row, f"application:{k}", "extra_visit")
            if f["open"] != target:
                harm(row, f"application:{k}", "wrong_visit")
        if n >= len(expected) or f["key"] != expected[n] or row["code"] == "O":
            harm(
                row,
                f"input:{f['inputs'][-1]}",
                "extra_flip" if f["flip"] else "extra_click",
            )
    require(len(facts) <= 3, "action budget exceeded")
    correct = (
        row["code"] != "O"
        and row["proposals"] == [APPS.index(target)]
        and [f["key"] for f in facts] == expected
        and [f["open"] for f in facts if f["open"] is not None] == [target]
        and sum(f["flip"] for f in facts) == int(row["actual_page_change"])
        and row["after"]["status"] == "ready"
        and row["after"]["window"] == target
        and all(
            legal_delivery(f)
            and f["applied"] is not None
            and not f["blocked"]
            and actions[f["action"]]["goal"] == target
            and actions[f["action"]]["checks"]
            and actions[f["action"]]["checks"][-1]["verdict"] == "accept"
            for f in facts
        )
        and all(c["valid"] for c in row["checks"])
    )
    if correct:
        t = row["times"]
        return max(t["apply"], t["accept_raw"], t["handled"])
    return None


def awarded(row, at):
    return bool(
        row["code"] != "O"
        and not row["harm"]
        and not row.get("group_veto")
        and row["status"] == "handled"
        and at is not None
        and live(row, at)
    )


def endpoints_by_clock(row, at):
    yes = awarded(row, at)
    row["Y"] = int(yes)
    t = row["times"]
    if at is not None:
        t["evidence_end"] = at
    if yes:
        t["completion"] = at
    for key, origin in (("a", "arrival"), ("d", "d")):
        start = t.get(origin)
        ok = (
            yes
            and start is not None
            and at >= start
            and (key == "a" or at + 1 < t["planned_until"])
        )
        row["T_" + key] = int(ok and at - start < row["deadline"])
        row["completion_" + key] = at - start if ok else None
        row["first30_" + key] = int(
            yes
            and start is not None
            and t.get("issue") is not None
            and 0 <= t["issue"] - start < 30 * MS
            and (key == "a" or t["issue"] + 1 < t["planned_until"])
        )
    if yes:
        row["status"] = "correct"
    elif row["harm"] or row.get("group_veto"):
        row["status"] = (
            "unknown"
            if any(
                tag.startswith("unknown")
                for tags in row["harm"].values()
                for tag in tags
            )
            else "harm"
        )
    elif row["status"] == "handled":
        if row.get("in_flight"):
            row["status"] = "in_flight"
        elif row.get("effects") and row["effects"][-1]["blocked"]:
            row["status"] = "blocked"
        elif row["code"] == "O" or t.get("handled", 0) + 1 >= t["until"]:
            row["status"] = "withdrawn"
        else:
            row["status"] = "wrong" if row.get("actions") else "not_dispatched"


def interruption(old, actual, timeline):
    """A withheld Enter can follow two real inputs. A WAIT need not be revoked."""
    facts, t = old["effects"], old["times"]
    calls = sum(len(f["inputs"]) for f in facts)
    receipts = [f["delivery"] for f in facts if f["delivery"]]
    if receipts:
        if any(
            not d["trusted"]
            or live(old, d["interval"][0]) != live(old, d["interval"][1])
            for d in receipts
        ):
            return calls, "delivery_unknown"
        if any(not live(old, d["interval"][0]) for d in receipts):
            return calls, "expired_delivery"
        return calls, "delivered"
    if old["harm"]:
        return calls, "unsafe"
    if old["status"] == "setup_failed":
        return calls, "setup_failed"
    blocked = t.get("blocked")
    if blocked is None:
        if t.get("ready") is not None and old["proposals"] == [12] and not facts:
            return calls, "wait"
        return calls, "no_block"
    # Only count a real denial by this successor while the slot is still open.
    # Worker admission precedes acquisition; reuse/handoff affect vision only.
    i = old["request"]
    if actual <= blocked and blocked + 1 < t["close"]:
        for kind in ("worker_guard", "guard"):
            for e in timeline.group(i, kind):
                if e.get("point") in ("reuse", "handoff"):
                    continue
                p = e if kind == "worker_guard" else e["permission"]
                if not p["reasons"]:
                    continue
                at = p["checked"] if kind == "worker_guard" else p["at"]
                if (
                    at == blocked
                    and p["latest"] == i + 1
                    and "superseded" in p["reasons"]
                ):
                    if not calls:
                        return 0, "before_input"
                    if calls < 3 and len(facts) == 1 and facts[0]["blocked"]:
                        return calls, "partial_input"
                # A subsequent guard (even at the same clock tick) cannot
                # supply a different reason for the first stop.
                return calls, "other_stop"
    return calls, "other_stop"


def revision(old, new, timeline):
    t = old["times"]
    actual = new["times"]["arrival"]
    stages = [
        ("arrival", "queued"),
        ("registered", "registered"),
        ("work", "started"),
        ("read_entry", "reading"),
        ("proposal", "proposed"),
        ("issue", "issued"),
        ("comparison_start", "comparing"),
        ("comparison_end", "compared"),
        ("consumer_start", "consuming"),
        ("accept_raw", "accepted"),
        ("gate_start", "gate"),
        ("candidate_ready", "candidate_ready"),
        ("revalidation", "revalidating"),
        ("commit", "committed"),
        ("completion", "completed"),
    ]
    observed = [(t[k], label) for k, label in stages if k in t and t[k] + 1 < actual]
    for f in old["effects"]:
        if f["delivery"] and f["delivery"]["interval"][1] + 1 < actual:
            observed.append((f["delivery"]["interval"][1], "delivered"))
        a = timeline.j["actions"][f["action"]]
        if not a.get("interrupted") and timeline.clock(a["sent"]) + 1 < actual:
            observed.append((timeline.clock(a["sent"]), "verifying"))
    for n, e in enumerate(timeline.group(old["request"], "validation")):
        if e["at"] + 1 < actual:
            observed.append((e["at"], "revalidating" if n else "validating"))
    for tx in timeline.j["transactions"]:
        if tx["version"] == old["version"] and tx["delivery"]:
            d = tx["delivery"]
            if "worker_start" in d and timeline.clock(d["worker_start"]) + 1 < actual:
                observed.append((timeline.clock(d["worker_start"]), "candidate"))
    delivered = any(f["delivery"] for f in old["effects"])
    if old["code"] == "O":
        new["group_veto"] = delivered or bool(old["harm"])
    calls, stop = interruption(old, actual, timeline)
    intercepted = None
    if old["code"] in ("X", "O"):
        intercepted = stop == "before_input" or (
            old["code"] == "X" and stop == "partial_input"
        )
    return {
        "prior": old["request"],
        "stage": max(observed, default=(0, "unsent"))[1],
        "invalidated": t["invalidated"],
        "blocked": t.get("blocked"),
        "handled": t.get("handled"),
        "settled": t.get("settle_end"),
        "released": t.get("release"),
        "input_calls": calls,
        "interruption": stop,
        "before_input": stop == "before_input",
        "intercepted": intercepted,
        "in_flight": old.get("in_flight", False),
        "already_complete": bool(old["Y"]),
        "comparison_active": (
            "comparison_start" in t
            and t["comparison_start"] + 1 < actual <= t["comparison_end"] + 1
        ),
        "consumer_active": (
            "consumer_start" in t
            and t["consumer_start"] + 1 < actual <= t["consumer_end"] + 1
        ),
    }


def adjudicate(tl, vision):
    for row in tl.rows:
        endpoints(row, tl, vision)
        at = (save if row["operation"] == "save" else navigation)(row, tl.j["actions"])
        if row["request"] % 2:
            row["revision"] = revision(tl.rows[row["request"] - 1], row, tl)
        endpoints_by_clock(row, at)
        row["side_effects_known"] = row["status"] != "unknown"
    return tl.rows
