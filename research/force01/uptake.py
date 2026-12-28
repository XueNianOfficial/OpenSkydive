"""Descriptive diagnostics on a previously checked force01 projection. No file access."""

from bisect import bisect_right
from collections import Counter, defaultdict
from math import isfinite
from struct import pack

MS = 1_000_000
POPULATION = {
    "D": 48,
    "K": 24,
    "X": 24,
    "R": 72,
    "U": 24,
    "A": 12,
    "B": 12,
    "O": 12,
    "V": 12,
}
COMMON = (
    "work",
    "first_capture",
    "first_signal",
    "read",
    "proposal",
    "issue",
    "sent",
    "open_issue",
    "open_sent",
    "apply",
    "first_accept_raw",
    "accept_raw",
    "accept",
    "handled",
    "completion",
)
SAVE = (
    "delivery_start",
    "delivery_end",
    "mutation_start",
    "mutation",
    "saved_ack",
    "saved_capture",
    "saved_publication",
    "saved_source_signal",
    "saved_source_read",
    "saved_state_read",
    "effect_accept",
    "comparison_start",
    "comparison_end",
    "comparison_drained",
    "receipt_pass",
    "consumer_start",
    "validation",
    "gate_start",
    "gate_end",
    "candidate_ready",
    "revalidation",
    "commit",
    "consumer_end",
)
INTERVALS = (
    ("issue", "delivery_start"),
    ("delivery_start", "delivery_end"),
    ("delivery_end", "mutation"),
    ("mutation", "saved_ack"),
    ("saved_ack", "saved_capture"),
    ("saved_ack", "saved_publication"),
    ("saved_ack", "saved_source_signal"),
    ("saved_source_signal", "saved_source_read"),
    ("saved_ack", "saved_state_read"),
    ("saved_state_read", "effect_accept"),
    ("effect_accept", "comparison_start"),
    ("comparison_start", "comparison_end"),
    ("comparison_end", "accept_raw"),
    ("accept_raw", "consumer_start"),
    ("consumer_start", "validation"),
    ("validation", "gate_start"),
    ("gate_start", "gate_end"),
    ("gate_end", "candidate_ready"),
    ("candidate_ready", "revalidation"),
    ("revalidation", "commit"),
    ("commit", "consumer_end"),
    ("accept_raw", "completion"),
)
MATCHES = ("first_rgb", "first_effect", "saved_rgb", "saved_effect", "receipt", "gate")
EXPECTED = ("accept", "wait", "retry")
OUTCOMES = ("Y", "T_a", "T_d", "first30_a", "first30_d")
SAVE_EVENTS = (
    "dispatched",
    "delivered",
    "trusted_delivery",
    "legal_delivery",
    "full_write",
    "in_flight",
    "gate",
    "candidate",
    "discarded",
    "committed",
    "timed_out",
)
SAVE_OBSERVED = (
    "saved_capture",
    "saved_publication",
    "saved_source_read",
    "saved_state_read",
    "effect_accept",
    "comparison_end",
    "receipt_pass",
    "validation",
    "revalidation",
)
FORCED_EVENTS = (
    "reader_started_late",
    "reader_ended_late",
    "publication_late",
    "same_call_accept",
    "same_call_final",
    "same_call_live_final",
    "same_call_valid_final",
    "same_call_save_commit",
    "same_call_scored",
    "same_call_timely_a",
    "same_call_timely_d",
)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def fp(values, count):
    """Compare the original FP32 payload, including the sign of a zero."""
    require(
        len(values) == count
        and all(type(x) in (float, int) and isfinite(x) for x in values),
        "invalid model vector",
    )
    return pack(f"<{count}f", *values)


def encoded(frames, seq):
    require(type(seq) is int and 1 <= seq <= len(frames), "invalid frame reference")
    f = frames[seq - 1]
    require(
        f["seq"] == seq and f["output"] and f["output"]["seq"] == seq,
        "missing delivery",
    )
    return f


def source(frames, seq):
    delivered = encoded(frames, seq)
    f = encoded(frames, delivered["output"]["source"])
    require(
        f["seq"] <= seq
        and f["output"]["reason"] == "normal"
        and f["output"]["source"] == f["seq"],
        "invalid source",
    )
    return f


def saved(scores, goal):
    fp(scores, 29)
    foreground = [i for i, p in enumerate(scores[13:25]) if p >= 0.5]
    state = [n for n, p in enumerate(scores[25:]) if p >= 0.5]
    return foreground == ["ABCDEFGHIJKL".index(goal)] and state == [3]


def intervals(session):
    """Action-owned paints only. A following draw closes the previous interval regardless of owner."""
    by_id = {e["draw"]: e for e in session["pages"] if e["kind"] == "draw"}
    draws = session["draws"]
    require(len(by_id) == len(draws), "different draw counts")
    spans = defaultdict(list)
    for j, d in enumerate(draws):
        page = by_id[j]
        k = d["action"]
        require(
            d["id"] == j
            and page["action"] == k
            and page["slot"] == d["slot"]
            and d["start"] <= page["at"] <= d["ack"],
            "wrong draw owner",
        )
        if k is None:
            continue
        action = session["actions"][k]
        row = session["rows"][action["request"]]
        require(
            k in row["actions"] and row["request"] // 2 == d["slot"],
            "wrong action slot",
        )
        stop = row["times"]["close"]
        if j + 1 < len(draws):
            stop = min(stop, draws[j + 1]["start"])
        status = page["scene"]["status"]
        if status == "ready" and action["kind"] == "save":
            status = "draft"
        spans[k].append((status, d["start"], d["ack"], stop))
    return spans


def phase(frame, spans):
    start, end = frame["start_ns"], frame["end_ns"]
    require(type(start) is type(end) is int and start <= end, "invalid capture clock")
    for status, _, ack, stop in spans:
        if ack <= start and end < stop:
            return status
    if any(
        start < edge <= end
        for _, begin, ack, stop in spans
        for edge in (begin, ack, stop)
    ):
        return "crossing"
    if any(begin <= start and end < ack for _, begin, ack, _ in spans):
        return "drawing"
    return "outside"


def realized_effects(session):
    """Index by the consuming call, keeping results drained after a timeout."""
    checks = {}
    for a in session["actions"]:
        records = list(a["checks"])
        if a["comparison_timeout"] is not None:
            records.append(a["comparison_timeout"])
        for n, item in enumerate(records):
            call = item["call"]
            q = session["calls"][call]
            require(
                item["action"] == q["action"] == a["id"]
                and item["check"] == q["check"] == n
                and q["purpose"] == "verify"
                and item["after"] == q["frame"]
                and q["id"] == call
                and call not in checks,
                "different Effect owner",
            )
            checks[call] = item
    require(len(checks) == session["work"]["effect"]["all"], "missing Effect")
    return checks


def change(session, checks, q, old, read):
    """An earlier WAIT is comparable only if it really used this exact prior."""
    action = session["actions"][q["action"]]
    prev = action["checks"][q["check"] - 1] if q["check"] else None
    if prev is not None:
        require(
            prev["verdict"] == "wait"
            and prev["at"] <= q["start"]
            and prev["after"] == q["minimum"],
            "different preceding check",
        )
    actual = checks.get(read)
    if actual is not None:
        require(
            read is not None and session["calls"][read]["purpose"] == "verify",
            "non-verify Effect",
        )
    result = {
        "after_wait": prev is not None,
        "prior_was_wait_source": prev is not None
        and old["source_read"] == prev["call"],
        "effect": actual["effect"] if actual else None,
        "original": actual["original"] if actual else None,
        "recorded": actual["verdict"] if actual else None,
        "previous_wait": prev["at"] if prev else None,
        "effect_return": actual["return"] if actual else None,
        "recorded_at": actual["at"] if actual else None,
        "transition": None,
    }
    if prev is None or not result["prior_was_wait_source"] or read != q["id"]:
        return result
    require(
        actual is not None
        and prev["original"] == "wait"
        and actual["before"] == prev["before"]
        and (prev["goal"], prev["kind"]) == (actual["goal"], actual["kind"]),
        "mismatched prior and current computations",
    )
    result["transition"] = {
        "same_input": fp(prev["features"], 15) == fp(actual["features"], 15),
        "same_logits": fp(prev["logits"], 3) == fp(actual["logits"], 3),
        "same_probabilities": fp(prev["probabilities"], 3)
        == fp(actual["probabilities"], 3),
        "after_wait": actual["original"],
        "check": actual["verdict"] or "drain",
        "wait_to_raw_read": q["exit"] - prev["at"],
        "wait_to_valid_read": q["effective"] - prev["at"] if q["valid"] else None,
    }
    return result


def window_segment(start, cutoffs):
    """Reader work is charged at model entry, independent of the owner of the call."""
    if start < 0 or start >= 10_000 * MS:
        return None
    return bisect_right(cutoffs, start)


def reader_work(session):
    """Independently count all real forwards and the forced subset on the same clock."""
    cutoffs = [r["due"] for r in session["rows"]]
    require(
        len(cutoffs) == 20
        and sorted(set(cutoffs)) == cutoffs
        and 0 < cutoffs[0] < cutoffs[-1] < 10_000 * MS,
        "unordered Reader cutoffs",
    )
    total = [0] * 21
    forced = [0] * 21
    outside = real = 0
    for f in session["frames"]:
        if not f["real"]:
            require(not f["forced"], "forced without a real forward")
            continue
        real += 1
        j = window_segment(f["output"]["worker"]["start"], cutoffs)
        if j is None:
            outside += int(f["forced"])
        else:
            total[j] += 1
            forced[j] += int(f["forced"])
    original = session["work"]["reader"]
    require(
        total == original["segments"]
        and sum(total) == original["count"]
        and real == original["all"],
        "different fixed or lifetime Reader count",
    )
    return {"total": total, "forced": forced, "forced_outside": outside}


def forced(session, spans):
    """Compare with the marked prior in this arm, never with an outcome-imputed substitute."""
    result = defaultdict(list)
    checks = realized_effects(session)
    cutoffs = [r["due"] for r in session["rows"]]
    for f in session["frames"]:
        if not f["forced"]:
            continue
        e = f["entry"]
        k = e["call"]
        q = session["calls"][k]
        prior = e["prior"]
        require(
            e["forced"]
            and e["eligible"]
            and f["eligible"]
            and f["original_reuse"]
            and e["entry_seq"] == e["result"] == f["seq"]
            and e["category"] == "risk"
            and e["cache"]["source"] == prior
            and 0 < prior <= q["minimum"] < f["seq"]
            and q["purpose"] == "verify"
            and k == q["id"] == f["call"]
            and q["request"] == f["request"]
            and q["action"] == f["action"]
            and q["check"] == f["check"],
            "unbound forced frame",
        )
        old = source(session["frames"], prior)
        new = source(session["frames"], f["seq"])
        require(old["seq"] == prior and new is f, "redirected forward")
        owner = session["rows"][q["request"]]
        times = owner["times"]
        read = f["source_read"]
        used = None
        use = "unread" if f["published"] else "unpublished"
        if read is not None:
            used = session["calls"][read]
            require(
                k <= read == used["id"]
                and used["source"] == f["seq"]
                and f["published"],
                "wrong consumption",
            )
            use = "later" if read > k else ("valid" if used["valid"] else used["use"])
            if use == "available":
                use = "available_expired"
        a, b = old["output"], f["output"]
        segment = window_segment(b["worker"]["start"], cutoffs)
        until = times["until"]
        submission = min(e["submit_end"], b["worker"]["see_start"])
        require(
            e["at"]
            <= e["handoff"]["checked"]
            <= submission
            <= b["worker"]["start"]
            <= b["worker"]["end"],
            "forced Reader outside its evidence",
        )
        actual = checks.get(read)
        accepted = bool(
            read == k and actual is not None and actual["verdict"] == "accept"
        )
        terminal = accepted and session["actions"][q["action"]]["kind"] != "page"
        if terminal:
            require(times.get("accept_raw") == actual["at"], "other final check")
        active = terminal and times.get("accept") == actual["at"]
        committed = active and owner.get("committed") is True
        result[q["request"]].append(
            {
                "seq": f["seq"],
                "prior": prior,
                "action": q["action"],
                "check": q["check"],
                "call": k,
                "read": read,
                "use": use,
                "entry": e["at"],
                "submission_upper": submission,
                "reader_start": b["worker"]["start"],
                "reader_end": b["worker"]["end"],
                "segment": segment,
                "in_window": segment is not None,
                "until": until,
                "reader_started_late": b["worker"]["start"] + 1 >= until,
                "reader_ended_late": b["worker"]["end"] + 1 >= until,
                "publication": b.get("published_at"),
                "publication_late": b["published_at"] + 1 >= until
                if f["published"]
                else None,
                "read_request": used["request"] if used else None,
                "read_purpose": used["purpose"] if used else None,
                "read_use": used["use"] if used else None,
                "read_valid": used["valid"] if used else None,
                "read_strict": used["strict"] if used else None,
                "raw_read": used["exit"] if used else None,
                "classified": used["classified"] if used else None,
                "delivered_frame": used["frame"] if used else None,
                "prior_phase": phase(old, spans[q["action"]]),
                "phase": phase(f, spans[q["action"]]),
                "prior_in_use": old["source_read"],
                "any_accept_before_entry": (
                    "first_accept_raw" in times and times["first_accept_raw"] < e["at"]
                ),
                "accepted_before_entry": (
                    "accept_raw" in times and times["accept_raw"] < e["at"]
                ),
                "committed_before_entry": (
                    "commit" in times and times["commit"] < e["at"]
                ),
                "same_rgb": old["rgb"] == f["rgb"],
                "same_grid": a["grid"] == b["grid"],
                "same_scores": fp(a["scores"], 29) == fp(b["scores"], 29),
                "same_cells": a["cells"] == b["cells"],
                "same_call_accept": accepted,
                "same_call_final": terminal,
                "same_call_live_final": active,
                "same_call_valid_final": active and used["valid"],
                "same_call_save_commit": committed,
                "same_call_scored": active and bool(owner["Y"]),
                "same_call_timely_a": active and bool(owner["T_a"]),
                "same_call_timely_d": active and bool(owner["T_d"]),
                **change(session, checks, q, old, read),
            }
        )
    return result


def signature(session, c):
    pre, post = (source(session["frames"], c[k]) for k in ("before", "after"))
    goal, kind = c["goal"], c["kind"]
    require(0 <= goal < 12 and kind == 2, "not a save check")
    features = [
        f["output"]["scores"][i]
        for f in (pre, post)
        for i in (goal, goal + 13, 25, 26, 27, 28)
    ] + [0, 0, 1]
    require(
        fp(c["features"], 15) == fp(features, 15)
        and c["original"] == EXPECTED[max(range(3), key=c["logits"].__getitem__)],
        "unbound Effect features or verdict",
    )
    return (pre["rgb"], post["rgb"]), (
        (goal, kind, fp(features, 15)),
        (fp(c["logits"], 3), fp(c["probabilities"], 3), c["original"]),
    )


def save_evidence(s, r, spans, endpoints, signatures):
    actions = r["actions"]
    require(len(actions) <= 1, "repeated save action")
    if not actions:
        return {"dispatched": False, "reads": []}
    (k,) = actions
    a = s["actions"][k]
    require(
        a["id"] == k
        and a["request"] == r["request"]
        and a["kind"] == "save"
        and a["version"] == r["version"],
        "different save owner",
    )
    fact = a["fact"]
    delivery = fact["delivery"]
    if delivery is not None:
        endpoints["delivery_start"], endpoints["delivery_end"] = delivery["interval"]
    expected = [r["target"], r["expected_text"]]
    writes = [
        p
        for p in s["pages"]
        if p["action"] == k and p["kind"] == "increment" and p["effect"] == "saves"
    ]
    require(
        [p["value"] for p in writes]
        == ([] if fact["write"] is None else [fact["write"]]),
        "missing or extra write",
    )
    full = fact["write"] == expected
    if writes:
        (w,) = writes
        require(
            (w["before"], w["at"]) == (fact["mutation_start"], fact["mutation"])
            and w["before"] <= w["at"] <= fact["applied"],
            "different write clocks",
        )
        endpoints["mutation_start"] = w["before"]
    final = [span for span in spans if span[0] == "saved"]
    require(len(final) == int(bool(writes)), "unmatched saved paint")
    if final:
        ((_, _, ack, _),) = final
        endpoints["saved_ack"] = ack
        require(fact["mutation"] <= ack <= fact["applied"], "saved paint outside apply")
        covered = [f for f in s["frames"] if phase(f, spans) == "saved"]
        endpoints["saved_capture"] = covered[0]["end_ns"] if covered else None
        endpoints["saved_publication"] = next(
            (
                f["output"]["published_at"]
                for f in covered
                if f["real"] and f["published"]
            ),
            None,
        )
    reads = []
    checks = list(a["checks"])
    if a["comparison_timeout"] is not None:
        checks.append(a["comparison_timeout"])
    calls = [s["calls"][i] for i in r["calls"] if s["calls"][i]["purpose"] == "verify"]
    require(
        len(calls) == a["calls"] == len(checks) + int(a["read_timeout"])
        and len(checks) == a["effects"],
        "incomplete verification evidence",
    )
    for n, q in enumerate(calls):
        require(
            q["action"] == k
            and q["check"] == n
            and q["request"] == r["request"]
            and q["version"] == r["version"],
            "crossed call",
        )
        item = {
            "call": q["id"],
            "check": n,
            "use": q["use"],
            "valid": q["valid"],
            "strict": q["strict"],
            "rejected": len(q["rejections"]),
        }
        reads.append(item)
        if q["use"] == "aborted":
            require(n == len(checks) and not q["valid"], "aborted check evaluated")
            continue
        c = checks[n]
        require(
            c["action"] == k
            and c["call"] == q["id"]
            and c["check"] == n
            and c["after"] == q["frame"]
            and q["exit"] <= c["return"],
            "wrong check",
        )
        f = source(s["frames"], c["after"])
        require(
            q["source"] == f["seq"]
            and f["source_read"] == q["id"]
            and q["strict"] is (q["valid"] and q["frame"] == f["seq"]),
            "different source used",
        )
        at = phase(f, spans)
        recognized = saved(f["output"]["scores"], r["target"])
        item.update(
            source=f["seq"],
            delivered=q["frame"],
            phase=at,
            delivered_phase=phase(encoded(s["frames"], c["after"]), spans),
            recognized=recognized,
            forced=f["forced"],
            forced_by_this_call=f["forced"] and f["call"] == q["id"],
            original=c["original"],
            verdict=c["verdict"],
            raw_at=q["exit"],
            classified_at=q["classified"],
            valid_at=q["effective"],
            effect_at=c["return"],
            recorded_at=c["at"],
        )
        rgb, effect = signature(s, c)
        if n == 0:
            signatures.update(first_rgb=rgb, first_effect=effect)
        if at == "saved" and q["valid"]:
            signatures.setdefault("saved_rgb", rgb)
            signatures.setdefault("saved_effect", effect)
            endpoints.setdefault("saved_source_signal", f["output"]["published_at"])
            endpoints.setdefault("saved_source_read", q["effective"])
            if full and recognized:
                endpoints.setdefault("saved_state_read", q["effective"])
        receipt = c["receipt"]
        require((receipt is not None) == (c["original"] == "accept"), "unbound Receipt")
        if receipt is not None:
            require("receipt" not in signatures, "repeated comparison")
            endpoints["effect_accept"] = c["return"]
            item.update(mismatch=receipt["mismatch"], receipt_at=receipt["return"])
            signatures["receipt"] = (
                receipt["gray"],
                (fp([receipt["logit"]], 1), fp([receipt["mismatch"]], 1)),
            )
            if receipt["mismatch"] < 0.5:
                endpoints["receipt_pass"] = receipt["return"]
    gates = [g for g in s["gate"] if g["action"] == k]
    admitted = False
    candidates = [
        d for d in s["delta"] if d["kind"] == "candidate" and d["action"] == k
    ]
    if gates:
        (g,) = gates
        signatures["gate"] = fp(g["input"], 29), fp(g["logits"], 2)
        admitted = g["logits"][1] > g["logits"][0]
    require(
        len(candidates) == int(admitted)
        and ("candidate_ready" in endpoints) == bool(candidates)
        and ("commit" in endpoints) == bool(r.get("committed")),
        "unmatched candidate or gate",
    )
    if candidates:
        (candidate,) = candidates
        require(
            candidate["request"] == r["request"]
            and candidate["advance"] is r["committed"]
            and candidate["return"] == endpoints["candidate_ready"],
            "unmatched candidate clock or commit",
        )
    terminal = next((q for q in reads if q.get("verdict") == "accept"), None)
    require(
        (terminal is not None) == ("accept_raw" in endpoints)
        and (terminal is None or terminal["recorded_at"] == endpoints["accept_raw"]),
        "different terminal check",
    )
    return {
        "dispatched": True,
        "action": k,
        "inputs": len(fact["inputs"]),
        "delivered": delivery is not None,
        "trusted_delivery": bool(delivery and delivery["trusted"]),
        "legal_delivery": bool(
            delivery
            and delivery["trusted"]
            and set(delivery["order"]) <= {"live", "sender_late"}
        ),
        "delivery_order": delivery["order"] if delivery else None,
        "full_write": full,
        "in_flight": r.get("in_flight"),
        "terminal": a["terminal"],
        "accepted_source": terminal["source"] if terminal else None,
        "accepted_phase": terminal["phase"] if terminal else None,
        "accepted_from": (
            "same_forced"
            if terminal["forced_by_this_call"]
            else "other_forced"
            if terminal["forced"]
            else "ordinary"
        )
        if terminal
        else None,
        "accepted_read_valid": terminal["valid"] if terminal else None,
        "consumer": r["consumer"],
        "gate": bool(gates),
        "candidate": bool(candidates),
        "discarded": bool(candidates and not r["committed"]),
        "committed": r.get("committed"),
        "timed_out": a.get("timed_out", False),
        "reads": reads,
    }


def compare(name, c, f):
    """Missingness precedes equality. RGB pairs concern the true sources only."""
    if c is None or f is None:
        return "neither" if c is f else ("C_only" if f is None else "F_only")
    if name.endswith("_rgb"):
        return "same" if c == f else "different"
    if c[0] != f[0]:
        return "different_input"
    return "same_output" if c[1] == f[1] else "different_output"


def stages(row, endpoints):
    t, result = row["times"], {}
    for clock, field in (("a", "arrival"), ("d", "d")):
        start = t.get(field)
        times = {}
        for name, at in endpoints.items():
            if start is None or at is None:
                continue
            elapsed = at - start
            require(type(elapsed) is int, "non-integral clock")
            timely = (
                t["arrival"] <= at
                and at + 1 < t["until"]
                and (clock == "a" or at + 1 < t["planned_until"])
                and 0 <= elapsed < row["deadline"]
            )
            times[name] = (elapsed, timely)
        require(
            int(times.get("completion", (None, False))[1]) == row["T_" + clock],
            "different primary endpoint",
        )
        result[clock] = times
    return result


def acceptance(row, clock):
    """Describe the recorded save path. This classification never awards credit."""
    if not row["verified"]:
        return "unverified"
    stages = row["stages"][clock]
    if "accept_raw" not in stages:
        return "no_recorded_accept"
    if "accept" not in stages:
        return "expired_accept"
    if not stages["accept"][1]:
        return "accept_outside_budget"
    if "commit" not in stages:
        return "timely_accept_no_commit"
    if not stages["commit"][1]:
        return "timely_accept_late_commit"
    if not row["Y"]:
        return "timely_commit_no_credit"
    if not row["T_" + clock]:
        return "timely_commit_late_completion"
    return "timely_correct"


def session_rows(s):
    checked = s["verified"]
    spans = intervals(s) if checked else {}
    forwards = forced(s, spans) if checked else {}
    eligible = (
        Counter(f["request"] for f in s["frames"] if f["eligible"]) if checked else {}
    )
    rejected = (
        Counter(q["request"] for q in s["calls"] for _ in q["rejections"])
        if checked
        else {}
    )
    require(len(s["rows"]) == 20, "lost planned row")
    for i, row in enumerate(s["rows"]):
        require(
            row["request"] == i and row["pair"] + row["arm"] == s["name"],
            "wrong request order",
        )
        fields = (
            "pair",
            "request",
            "slot",
            "code",
            "target",
            "layout",
            "wave",
            "deadline",
            "due",
            "close",
            "operation",
            "page_change",
            "expected_commands",
            "expected_text",
        )
        planned = {k: row[k] for k in fields}
        values = {k: row[k] for k in ("arm", "position", "status", "Y", "T_a", "T_d")}
        values.update({k: row.get(k, 0) for k in OUTCOMES[3:]})
        values.update(
            verified=checked,
            supervision=s["supervision"],
            save=None,
            forced=None,
            eligible=None,
            rejected=None,
            route=None,
            harm=row["harm"],
            known=row.get("side_effects_known"),
        )
        endpoints, signatures = {}, {}
        if checked:
            endpoints = {k: row["times"][k] for k in COMMON + SAVE if k in row["times"]}
            values["forced"] = forwards.get(i, [])
            values["eligible"] = eligible[i]
            values["rejected"] = rejected[i]
            values["route"] = [s["actions"][k]["kind"] for k in row["actions"]]
            require(
                len(values["forced"]) == row["forced"]
                and row["eligible"] == eligible[i]
                and row["forced"] == (eligible[i] if row["arm"] == "F" else 0),
                "lost forced forward",
            )
            if row["operation"] == "save":
                own = spans[row["actions"][0]] if row["actions"] else []
                values["save"] = save_evidence(s, row, own, endpoints, signatures)
                require(
                    sum(f["same_call_final"] for f in values["forced"])
                    == int(values["save"].get("accepted_from") == "same_forced"),
                    "two ways of linking the accepted source disagree",
                )
        values["stages"] = stages(row, endpoints)
        if row["operation"] == "save":
            values["acceptance"] = {k: acceptance(values, k) for k in ("a", "d")}
            require(
                all(
                    (v == "timely_correct") == bool(values["T_" + k])
                    for k, v in values["acceptance"].items()
                ),
                "timely save missing an earlier timely acceptance or commit",
            )
        yield planned, values, signatures


def distribution(values):
    sample = sorted(v for v in values if v is not None)
    out = {"observed": len(sample), "missing": len(values) - len(sample)}
    for p in (50, 95):
        result = None
        if sample:
            i, r = divmod((len(sample) - 1) * p, 100)
            result = (
                sample[i] * (100 - r) + sample[min(i + 1, len(sample) - 1)] * r
            ) / 100
        out[f"p{p}"] = result
    return out


def paired_distribution(series):
    result = {}
    for arm in "CF":
        result[arm] = distribution(series[arm])
    delta = [
        f - c if c is not None and f is not None else None
        for c, f in zip(series["C"], series["F"], strict=True)
    ]
    result["delta"] = distribution(delta)
    for arm in "CF":
        result[arm + "_only"] = result[arm]["observed"] - result["delta"]["observed"]
    result["neither"] = (
        len(series["C"])
        - sum(result[a]["observed"] for a in "CF")
        + result["delta"]["observed"]
    )
    return result


def timing(group, clock, name):
    series = {}
    timely = {}
    fast = {}
    for arm in "CF":
        points = [p[arm]["stages"][clock].get(name) for p in group]
        series[arm] = [x[0] if x is not None else None for x in points]
        timely[arm] = sum(x[1] for x in points if x)
        fast[arm] = sum(x[1] and x[0] < 30 * MS for x in points if x)
    result = paired_distribution(series)
    for arm in "CF":
        result[arm]["in_budget"] = timely[arm]
        result[arm]["authorized_under30"] = fast[arm]
        require(
            0 <= fast[arm] <= timely[arm] <= result[arm]["observed"] <= len(group),
            "invalid deadline population",
        )
        if name == "completion":
            require(
                timely[arm] == sum(p[arm]["T_" + clock] for p in group),
                "inconsistent completion frequency",
            )
    return result


def interval(group, start, stop):
    """Two observed stamps on one request. Do not combine conditional medians."""
    series = {}
    for arm in "CF":
        points = [p[arm]["stages"]["a"] for p in group]
        series[arm] = [
            x[stop][0] - x[start][0] if start in x and stop in x else None
            for x in points
        ]
    return paired_distribution(series)


def binary_evidence(p):
    """Zero records an absent event in a verified session; keep unknown sessions separate."""
    events = {k: p[k] for k in OUTCOMES}
    if not p["verified"]:
        return events
    actual = p["stages"]["a"]
    events.update(
        {
            k: int(k in actual)
            for k in ("issue", "apply", "accept_raw", "accept", "completion")
        }
    )
    if p["save"] is not None:
        events.update({k: int(p["save"].get(k) is True) for k in SAVE_EVENTS})
        events.update({k: int(k in actual) for k in SAVE_OBSERVED})
    return events


def contrast(pair):
    """Pairwise outcomes stay at request granularity, even with multiple forced calls."""
    c, f = pair["C"], pair["F"]
    left, right = binary_evidence(c), binary_evidence(f)
    result = {key: right[key] - value for key, value in left.items() if key in right}
    if not c["verified"] or not f["verified"]:
        result["exposure"] = "unknown"
        return result
    result["exposure"] = "forced" if f["forced"] else "unforced"
    result["reject_difference"] = f["rejected"] - c["rejected"]
    return result


def transitions(group):
    """Two axes: which F positions saw a force, and which *paired* requests changed."""
    result = {}
    for exposure in ("forced", "unforced", "unknown"):
        rows = [
            (binary_evidence(p["C"]), binary_evidence(p["F"]), p["change"])
            for p in group
            if p["change"]["exposure"] == exposure
        ]
        record = result[exposure] = {"positions": len(rows)}
        for key in (
            *OUTCOMES,
            *SAVE_EVENTS,
            *SAVE_OBSERVED,
            "issue",
            "apply",
            "accept_raw",
            "accept",
            "completion",
        ):
            series = Counter(
                (c[key], f[key]) if key in c and key in f else None for c, f, _ in rows
            )
            record[key] = {
                "F_only": series[0, 1],
                "C_only": series[1, 0],
                "both": series[1, 1],
                "neither": series[0, 0],
                "unobserved_or_not_applicable": series[None],
            }
            require(
                sum(record[key].values()) == len(rows)
                and series[0, 1] - series[1, 0]
                == sum(change.get(key, 0) for _, _, change in rows),
                "different paired transition",
            )
    return result


def per_session(group, report, work):
    """Preserve gross intervention counts and the separate change in all Reader work."""
    name = group[0]["pair"]
    require(len(group) == 20 and all(p["pair"] == name for p in group), "wrong pair")
    result = {"layout": group[0]["layout"], "wave": group[0]["wave"]}
    reader = report["detail"]["segments"]["reader"][name]
    for arm in "CF":
        rows = [p[arm] for p in group]
        all_verified = all(r["verified"] for r in rows)
        require(
            all(r["verified"] == all_verified for r in rows)
            and all_verified == (reader[arm] is not None),
            "inconsistent session coverage",
        )
        item = result[arm] = {
            "verified": all_verified,
            "position": rows[0]["position"],
            "scores": {key: sum(r[key] for r in rows) for key in OUTCOMES},
            "reader": None,
            "reader_all": None,
            "reader_segments": None,
            "forced": None,
            "forced_in_window": None,
            "forced_outside": None,
            "forced_segments": None,
            "eligible": None,
            "forced_requests": None,
            "forced_by_code": None,
        }
        if not all_verified:
            continue
        counted = work[name + arm]
        forced = [f for r in rows for f in r["forced"]]
        slot_counts = Counter(f["segment"] for f in forced)
        item.update(
            reader=reader[arm]["count"],
            reader_all=reader[arm]["all"],
            reader_segments=counted["total"],
            forced=len(forced),
            forced_in_window=sum(f["in_window"] for f in forced),
            forced_outside=slot_counts[None],
            forced_segments=[slot_counts[i] for i in range(21)],
            eligible=sum(r["eligible"] for r in rows),
            forced_requests=[p["request"] for p in group if p[arm]["forced"]],
            forced_by_code={
                code: sum(len(p[arm]["forced"]) for p in group if p["code"] == code)
                for code in POPULATION
            },
        )
        require(
            sum(item["forced_by_code"].values())
            == item["forced"]
            == item["forced_in_window"] + item["forced_outside"]
            <= item["reader_all"]
            and counted["total"] == reader[arm]["segments"]
            and item["forced_segments"] == counted["forced"]
            and item["forced_outside"] == counted["forced_outside"],
            "incorrect number of forced evaluations",
        )
    result["net_reader"] = reader["net"]
    result["net_reader_all"] = reader["session_net"]
    result["net_segments"] = reader["delta"]
    result["net_ordinary"] = None
    result["net_ordinary_all"] = None
    jointly_observed = result["C"]["verified"] and result["F"]["verified"]
    require(
        all(
            (reader[k] is not None) == jointly_observed
            for k in ("net", "session_net", "delta")
        ),
        "unpaired Reader estimate",
    )
    if reader["delta"] is not None:
        c, f = result["C"], result["F"]
        require(
            all(
                x - y == z
                for x, y, z in zip(
                    f["reader_segments"],
                    c["reader_segments"],
                    reader["delta"],
                    strict=True,
                )
            )
            and f["reader_all"] - c["reader_all"] == reader["session_net"],
            "wrong session or segment difference",
        )
        result["net_ordinary"] = [
            n - k
            for n, k in zip(
                reader["delta"], result["F"]["forced_segments"], strict=True
            )
        ]
        result["net_ordinary_all"] = reader["session_net"] - f["forced"]
        require(
            result["C"]["forced"] == 0
            and sum(result["net_ordinary"]) + result["F"]["forced_in_window"]
            == result["net_reader"],
            "gross and net Reader calls disagree",
        )
    result["net"] = {k: sum(p["change"][k] for p in group) for k in OUTCOMES}
    require(
        all(
            result["net"][k] == report["strata"]["pair"][name][k]["net"]
            for k in OUTCOMES
        ),
        "different pair result",
    )
    return result


def phase_evidence(frames):
    """Partition actual forced forwards by capture phase, tracing the marked consumer."""
    by_phase = {}
    for phase_name in ("all", *sorted({f["phase"] for f in frames})):
        rows = [f for f in frames if phase_name in ("all", f["phase"])]
        used = [f for f in rows if f["read"] == f["call"]]
        paired = [f["transition"] for f in used if f["transition"] is not None]
        published = [f for f in rows if f["publication"] is not None]
        require(
            all(
                f["reader_end"] <= f["publication"]
                and (f["raw_read"] is None or f["publication"] <= f["raw_read"])
                for f in published
            )
            and all(
                f["publication"] is not None
                and f["effect"] is not None
                and f["raw_read"] <= f["effect_return"]
                and f["original"] in EXPECTED
                and (f["recorded"] in EXPECTED or f["recorded"] is None)
                and (not f["read_strict"] or f["read_valid"])
                for f in used
            ),
            "invalid marked consumption or publication clocks",
        )
        delivery = {
            "unpublished": len(rows) - len(published),
            "unread": sum(f["read"] is None for f in published),
            "later": sum(f["read"] is not None and f["read"] > f["call"] for f in rows),
            "same_valid": sum(f["read_valid"] for f in used),
            "same_invalid": sum(not f["read_valid"] for f in used),
        }
        raw = {k: sum(f["original"] == k for f in used) for k in EXPECTED}
        recorded = {k: sum(f["recorded"] == k for f in used) for k in EXPECTED}
        recorded["drain"] = sum(f["recorded"] is None for f in used)
        require(
            sum(delivery.values()) == len(rows)
            and sum(raw.values()) == sum(recorded.values()) == len(used)
            and recorded["accept"] == sum(f["same_call_accept"] for f in rows),
            "unbalanced forced phase",
        )
        intervals = {}
        for start, stop in (
            ("entry", "publication"),
            ("publication", "raw_read"),
            ("raw_read", "effect_return"),
            ("effect_return", "recorded_at"),
        ):
            values = [
                f[stop] - f[start]
                if f[start] is not None
                and f[stop] is not None
                and (stop == "publication" or f["read"] == f["call"])
                else None
                for f in rows
            ]
            require(all(v is None or v >= 0 for v in values), "reversed marked clock")
            intervals[start + "_to_" + stop] = distribution(values)
        by_phase[phase_name] = {
            "forced": len(rows),
            "delivery": delivery,
            "same_call": len(used),
            "strict": sum(f["read_strict"] for f in used),
            "raw": raw,
            "recorded": recorded,
            "live_final": sum(f["same_call_live_final"] for f in used),
            "committed": sum(f["same_call_save_commit"] for f in used),
            "matched_wait": len(paired),
            "same_input": sum(t["same_input"] for t in paired),
            "wait_again": sum(t["after_wait"] == "wait" for t in paired),
            "intervals": intervals,
        }
    require(
        sum(v["forced"] for k, v in by_phase.items() if k != "all") == len(frames),
        "missing capture phase",
    )
    return by_phase


def breakdown(group, arm):
    records = [p[arm] for p in group]
    verified = [r for r in records if r["verified"]]
    frames = [f for r in verified for f in r["forced"]]
    saves = [r["save"] for r in verified if r["save"] is not None]
    calls = [q for r in saves for q in r["reads"]]
    effects = [q for q in calls if "original" in q]
    transitions = [f["transition"] for f in frames if f["transition"]]
    return {
        "verified": len(verified),
        "unverified_rows": len(records) - len(verified),
        "scores": {k: sum(r[k] for r in records) for k in OUTCOMES},
        "status": dict(Counter(r["status"] for r in records)),
        "verified_saves": len(saves),
        "acceptance": {
            clock: dict(
                Counter(r["acceptance"][clock] for r in records if "acceptance" in r)
            )
            for clock in ("a", "d")
        },
        "save_events": {k: sum(r.get(k) is True for r in saves) for k in SAVE_EVENTS},
        "accepted_from": dict(
            Counter(r.get("accepted_from") or "no_accept" for r in saves)
        ),
        "accepted_phase": dict(
            Counter(r.get("accepted_phase") or "no_accept" for r in saves)
        ),
        "save_consumers": dict(Counter(r.get("consumer") or "none" for r in saves)),
        "save_calls": len(calls),
        "save_rejected": sum(c["rejected"] for c in calls),
        "request_rejections": sum(r["rejected"] for r in verified),
        "valid": sum(c["valid"] for c in calls),
        "strict": sum(c["strict"] for c in calls),
        "effects": len(effects),
        "check_counts": dict(
            Counter(
                f"{q['phase']}:{q['use']}:{q['original']}:{q['verdict'] or 'drain'}"
                for q in effects
            )
        ),
        "receipt_override": sum(
            q["original"] == "accept" and q["verdict"] == "retry" for q in effects
        ),
        "eligible": sum(r["eligible"] for r in verified),
        "eligible_requests": sum(bool(r["eligible"]) for r in verified),
        "forced_requests": sum(bool(r["forced"]) for r in verified),
        "forced": len(frames),
        "phases": phase_evidence(frames),
        "forced_in_window": sum(f["in_window"] for f in frames),
        "forced_events": {k: sum(f[k] is True for f in frames) for k in FORCED_EVENTS},
        "forced_unpublished": sum(f["publication"] is None for f in frames),
        "forced_reader_duration": distribution(
            [f["reader_end"] - f["reader_start"] for f in frames]
        ),
        "forced_entry_to_start": distribution(
            [f["reader_start"] - f["entry"] for f in frames]
        ),
        "after_wait": sum(f["after_wait"] for f in frames),
        "after_any_accept": sum(f["any_accept_before_entry"] for f in frames),
        "after_accept": sum(f["accepted_before_entry"] for f in frames),
        "after_commit": sum(f["committed_before_entry"] for f in frames),
        "forced_use": dict(Counter(f"{f['phase']}:{f['use']}" for f in frames)),
        "forced_effect": dict(
            Counter(
                (
                    f"{f['use']}:{f['original']}:{f['recorded'] or 'drain'}"
                    if f["effect"] is not None
                    else f"{f['use']}:none"
                )
                for f in frames
            )
        ),
        "matched_previous": len(transitions),
        "matched_wait_to_raw": distribution(
            [t["wait_to_raw_read"] for t in transitions]
        ),
        "matched_wait_to_valid": distribution(
            [t["wait_to_valid_read"] for t in transitions]
        ),
        "transition": dict(
            Counter(
                f"{'same' if t['same_input'] else 'different'}:{t['after_wait']}:{t['check']}"
                for t in transitions
            )
        ),
        "matched_equal_input": sum(t["same_input"] for t in transitions),
        "matched_equal_output_given_equal_input": sum(
            t["same_input"]
            and t["same_logits"]
            and t["same_probabilities"]
            and t["after_wait"] == "wait"
            for t in transitions
        ),
        "forced_same": {
            key: sum(f["same_" + key] for f in frames)
            for key in ("rgb", "grid", "scores", "cells")
        },
    }


def tables_for(sessions, report):
    """Arithmetic shared with the artificial checks. No data loading or authorization."""
    require(len(sessions) == 24, "wrong session denominator")
    index, work = {}, {}
    for session in sessions:
        if session["verified"]:
            work[session["name"]] = reader_work(session)
        for planned, row, inputs in session_rows(session):
            key = planned["pair"], planned["request"], row["arm"]
            require(key not in index, "duplicate position")
            index[key] = (planned, row, inputs)
    pairs = []
    for number in range(1, 13):
        for i in range(20):
            (p, c, left), (other, f, right) = [
                index[f"P{number:02d}", i, a] for a in "CF"
            ]
            require(
                p == other and {c["position"], f["position"]} == {0, 1},
                "unpaired assignment",
            )
            item = {**p, "C": c, "F": f}
            item["change"] = contrast(item)
            if p["operation"] == "save":
                item["matches"] = {
                    name: compare(name, left.get(name), right.get(name))
                    if c["verified"] and f["verified"]
                    else "unverified"
                    for name in MATCHES
                }
            pairs.append(item)
    require(Counter(p["code"] for p in pairs) == POPULATION, "different population")
    groups = {
        "all": pairs,
        "save": [p for p in pairs if p["operation"] == "save"],
        "navigate": [p for p in pairs if p["operation"] == "navigate"],
    }
    require(
        len(groups["save"]) == 96 and len(groups["navigate"]) == 144,
        "different task totals",
    )
    groups.update(
        {code: [p for p in pairs if p["code"] == code] for code in POPULATION}
    )
    for p in pairs:
        if p["request"] % 2 == 0:
            continue
        previous = pairs[(int(p["pair"][1:]) - 1) * 20 + p["request"] - 1]
        require(
            previous["pair"] == p["pair"] and previous["slot"] == p["slot"],
            "cross-session successor",
        )
        p["prior_exposure"] = previous["change"]["exposure"]
        if previous["operation"] == "save":
            groups.setdefault(previous["code"] + "_to_" + p["code"], []).append(p)
        if previous["code"] == "X":
            gap = p["due"] - previous["due"]
            require(p["code"] == "U" and gap in (180 * MS, 220 * MS), "wrong revision")
            groups.setdefault(f"X{gap // MS}_to_U", []).append(p)
    require(
        {k: len(v) for k, v in groups.items() if "_to_" in k}
        == {"X_to_U": 24, "D_to_R": 48, "K_to_R": 24, "X180_to_U": 12, "X220_to_U": 12},
        "wrong successor groups",
    )
    tables = {}
    for label, group in groups.items():
        saves = [p for p in group if "matches" in p]
        fields = COMMON + SAVE if len(saves) == len(group) else COMMON
        summary = tables[label] = {
            "positions": len(group),
            **{a: breakdown(group, a) for a in "CF"},
            "timings": {
                clock: {k: timing(group, clock, k) for k in fields}
                for clock in ("a", "d")
            },
        }
        if saves:
            summary["save_intervals"] = {
                a + "_to_" + b: interval(saves, a, b) for a, b in INTERVALS
            }
            summary["matching"] = {
                k: dict(Counter(p["matches"][k] for p in saves)) for k in MATCHES
            }
        summary["transitions"] = transitions(group)
        if "_to_" in label:
            summary["by_prior_exposure"] = {
                key: {
                    "positions": len(selected),
                    "net": {k: sum(p["change"][k] for p in selected) for k in OUTCOMES},
                    "timing": {
                        clock: {
                            stage: timing(selected, clock, stage)
                            for stage in (
                                "work",
                                "issue",
                                "open_issue",
                                "accept",
                                "completion",
                            )
                        }
                        for clock in ("a", "d")
                    },
                }
                for key in ("forced", "unforced", "unknown")
                for selected in [[p for p in group if p["prior_exposure"] == key]]
            }
    for arm in "CF":
        detail = report["detail"]["arms"][arm]
        total = tables["all"][arm]
        require(
            all(report["cells"][k][arm] == n for k, n in total["scores"].items())
            and total["verified"] == detail["coverage"]["observed"]
            and total["request_rejections"] == detail["rates"].get("rejections", 0)
            and all(
                total[k] == detail["frames"].get("all", {}).get(k, 0)
                for k in ("eligible", "forced")
            ),
            "different aggregate score",
        )
        for label in ("save", "navigate", *POPULATION):
            kind = "code" if label in POPULATION else "operation"
            reference = report["strata"][kind][label]
            require(
                all(
                    reference[k][arm] == n
                    for k, n in tables[label][arm]["scores"].items()
                ),
                "different subgroup score",
            )
    paired_sessions = {
        pairs[i]["pair"]: per_session(pairs[i : i + 20], report, work)
        for i in range(0, 240, 20)
    }
    return {
        "scope": "descriptive_only",
        "unit": "ns",
        "pairs": pairs,
        "groups": tables,
        "session_pairs": paired_sessions,
    }


def describe(bundle):
    """Call only after the original release verifier has validated the entire bundle."""
    require(
        bundle["format"] == "openskydive.check_forward.public.v1"
        and bundle["study"] == "force01"
        and bundle["origin"] == "T0"
        and bundle["unit"] == "ns"
        and bundle["source"] == "owned_headless_relay_cpu"
        and not bundle.get("artificial_fixture")
        and not any(s.get("artificial_fixture") for s in bundle["sessions"])
        and bundle["report"]["independent"]["requests"] == 480,
        "unexpected collection",
    )
    return tables_for(bundle["sessions"], bundle["report"])
