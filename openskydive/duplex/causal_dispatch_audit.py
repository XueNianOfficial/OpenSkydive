"""Offline stage-A oracle for virtual dispatch/effect controls; no production entrypoints."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

PROTOCOL_SHA256 = "440c372e9c37f27cfe48dacd112f1b106582ca53351262485774a70de89d487c"
PROTOCOL_FILE = Path(__file__).resolve().parents[2] / "research" / "duplex_causal_dispatch_protocol_v1.json"
BATCH_SCHEMA = "openskydive.causal-dispatch-batch.v1"
# Identities are scoped to the already preregistered row. A detached event
# cannot be reassigned merely because another synthetic row used local id a1.
ACTOR_IDS = {"request": ("id",), "invalidate": ("request",), "capture": ("id",),
             "reading": ("id", "source"), "disposition": ("reading", "source"),
             "read": ("id", "reading", "source"), "proposal": ("action", "request", "read"),
             "issue": ("action",), "sent": ("action",), "abstain": ("request",),
             "verify": ("action", "read")}
ORACLE_IDS = {"layout": ("id",), "input": ("id", "action", "layout"),
              "effect": ("id", "action", "input"), "render": ("id", "effect")}
TIMES = (
    "capture_end_to_publication_us", "publication_to_read_us", "read_to_issue_us",
    "issue_to_input_us", "input_to_effect_us", "effect_to_render_us",
    "render_to_verify_us", "request_to_effect_us", "request_to_verified_us",
)


class EvidenceError(ValueError):
    pass


def need(ok, reason):
    if not ok:
        raise EvidenceError(reason)


def digest(value):
    b = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                   allow_nan=False).encode("utf-8")
    return hashlib.sha256(b).hexdigest()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, "duplicate JSON field")
        result[key] = value
    return result


def decode(raw):
    def invalid(_):
        raise EvidenceError("nonfinite JSON")
    return json.loads(raw, object_pairs_hook=_pairs, parse_constant=invalid)


def protocol(path=PROTOCOL_FILE):
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == PROTOCOL_SHA256, "frozen protocol digest changed")
    return decode(raw)


def planned(p):
    return [dict(run=f"{case['phase']}-l{layout:02d}-{arm}", phase=case["phase"],
                 layout=layout, arm=arm, **case[arm])
            for case in p["plan"] for layout in p["layout_ids"]
            for arm in p["orders"][str(layout)]]


def fields(obj, names, label):
    need(type(obj) is dict and set(obj) == set(names), f"{label}: invalid fields")


def integer(x, label):
    need(type(x) is int and 0 <= x < 2**63, f"{label}: invalid integer")
    return x


def ident(x, label):
    need(type(x) is str and 0 < len(x) <= 128, f"{label}: invalid identity")
    return x


def slot(x):
    return type(x) is int and 0 <= x < 4


def stamp(event):
    return integer(event["t"], "timestamp"), integer(event["order"], "event order")


def _hex(x):
    return type(x) is str and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def _stream(obj, spec, end):
    fields(obj, ("clock", "events"), "stream")
    ident(obj["clock"], "clock")
    need(type(obj["events"]) is list and obj["events"], "missing event stream")
    groups = defaultdict(list)
    previous = (-1, -1)
    for e in obj["events"]:
        need(type(e) is dict and e.get("kind") in spec, "unknown event kind")
        fields(e, (*spec[e["kind"]], "kind", "t", "order"), e["kind"])
        t = stamp(e)
        need(previous < t and t[0] <= end, "duplicate or reversed event stamp")
        previous = t
        groups[e["kind"]].append(e)
    complete = _one(groups, "complete", required=True)
    need(complete is obj["events"][-1] and complete["status"] == "complete"
         and complete["t"] == end, "incomplete or interrupted observation log")
    return groups


def _one(groups, key, required=False):
    rows = groups[key]
    need(len(rows) <= 1 and (not required or len(rows) == 1), f"missing or duplicate {key}")
    return rows[0] if rows else None


def _index(rows, name, label):
    result = {}
    for row in rows:
        k = ident(row[name], label)
        need(k not in result, f"duplicate {label}")
        result[k] = row
    return result


def _layout_at(layouts, at):
    prior = [e for e in layouts if stamp(e) <= at]
    need(prior, "missing oracle layout at event")
    return prior[-1]


def _begin(capture):
    return integer(capture["begin_us"], "capture begin"), integer(capture["begin_order"], "capture begin order")


def _stable_layout(capture, layouts):
    before = _layout_at(layouts, _begin(capture))
    # A layout event at the exact capture-begin stamp has no established
    # order relative to acquisition; do not certify a stable source.
    if any(_begin(capture) <= stamp(e) <= stamp(capture) for e in layouts):
        return None
    return before


def _source_hit(capture, reading, layouts, goal):
    before = _stable_layout(capture, layouts)
    if before is None:
        return None
    return (reading["state"] == "unique" and not before["ambiguous"] and
            goal in before["slots"] and slot(reading["slot"]) and before["slots"][reading["slot"]] == goal)


def _result(item, status="unknown", reason=None, **details):
    row = {"run": item["run"], "phase": item["phase"], "layout": item["layout"], "arm": item["arm"],
           "eligibility": item["eligibility"], "status": status, "reason": reason,
           "source_hit": None, "dispatch_hit": None, "effect_outcome": None, "apparent_target": None,
           "timings_us": {k: None for k in TIMES}}
    row.update(details)
    return row


def _validate_actor(a):
    req = _one(a, "request", required=True)
    ident(req["id"], "request")
    ident(req["goal"], "goal")
    integer(req["epoch"], "request epoch")
    need(req["epoch"] > 0, "zero request epoch")
    inv = _one(a, "invalidate")
    if inv is not None:
        need(inv["request"] == req["id"] and type(inv["epoch"]) is int
             and inv["epoch"] == req["epoch"]
             and integer(inv["next_epoch"], "next epoch") > req["epoch"]
             and stamp(req) < stamp(inv), "invalid request invalidation")

    def epoch_at(t):
        need(stamp(req) <= t, "event precedes request")
        return inv["next_epoch"] if inv is not None and stamp(inv) <= t else req["epoch"]

    captures = _index(a["capture"], "id", "capture ID")
    for c in captures.values():
        need(_begin(c) <= stamp(c) and c["epoch"] == epoch_at(_begin(c))
             and type(c["epoch"]) is int and _hex(c["rgb_sha256"]), "invalid capture interval or identity")
    readings = _index(a["reading"], "id", "reading ID")
    for r in readings.values():
        c = captures.get(r["source"])
        need(c is not None and c["epoch"] == r["epoch"] and type(r["epoch"]) is int,
             "reading source or epoch rebound")
        entry = integer(r["entry_us"], "reading entry")
        start = integer(r["start_us"], "reading start")
        # Microsecond fields can legitimately tie, but the completed
        # capture and completed reading have ordered same-clock stamps.
        need(c["t"] <= entry <= start <= r["t"] and stamp(c) <= stamp(r),
             "reading before source completion")
        need(r["state"] in ("unique", "absent", "ambiguous") and
             ((r["state"] == "unique" and slot(r["slot"])) or
              (r["state"] != "unique" and (r["slot"] is None or slot(r["slot"])))), "invalid predicted source state")
    dispositions = _index(a["disposition"], "reading", "reading disposition")
    need(set(dispositions) == set(readings), "missing or extra reading disposition")
    for k, d in dispositions.items():
        r = readings[k]
        need(d["source"] == r["source"] and d["epoch"] == r["epoch"] and type(d["epoch"]) is int
             and d["status"] in ("published", "terminal_unpublished") and stamp(r) <= stamp(d),
             "invalid publication disposition")
    reads = _index(a["read"], "id", "consume ID")
    for z in reads.values():
        r = readings.get(z["reading"])
        need(r is not None and z["source"] == r["source"] and z["epoch"] == r["epoch"]
             and type(z["epoch"]) is int and epoch_at(stamp(z)) == z["epoch"], "consume source or epoch rebound")
        d = dispositions[z["reading"]]
        need(d["status"] == "published" and stamp(d) <= stamp(z), "consume without actual publication")
    prop = _one(a, "proposal")
    issue = _one(a, "issue")
    sent = _one(a, "sent")
    abstain = _one(a, "abstain")
    verify = _one(a, "verify")
    if prop is not None:
        ident(prop["action"], "action ID")
        rd = reads.get(prop["read"])
        need(type(prop["epoch"]) is int and rd is not None and prop["request"] == req["id"] and prop["epoch"] == rd["epoch"] == req["epoch"]
             and slot(prop["slot"]) and readings[rd["reading"]]["slot"] == prop["slot"]
             and stamp(rd) <= stamp(prop), "proposal source, position or epoch unbound")
    if issue is not None:
        need(type(issue["epoch"]) is int and prop is not None and issue["action"] == prop["action"] and issue["epoch"] == prop["epoch"]
             and issue["slot"] == prop["slot"] and slot(issue["slot"]) and stamp(prop) <= stamp(issue),
             "transport issue unbound")
    if sent is not None:
        need(issue is not None and sent["action"] == issue["action"] and stamp(issue) <= stamp(sent), "transport return unbound")
    if abstain is not None:
        need(type(abstain["epoch"]) is int and abstain["request"] == req["id"] and abstain["epoch"] == req["epoch"]
             and stamp(req) <= stamp(abstain) and abstain["reason"] in ("absent", "ambiguous", "obsolete", "wait"),
             "invalid abstention")
        # V1 is one terminal decision per request. A proposal can be
        # cancelled before issue; abstention cannot coexist with issue.
        need(issue is None and sent is None and verify is None,
             "abstention contradicts issued action")
    if verify is not None:
        z = reads.get(verify["read"])
        need(issue is not None and verify["action"] == issue["action"] and z is not None
             and stamp(z) <= stamp(verify) and verify["verdict"] in ("accept", "reject", "unknown")
             and (verify["observed_goal"] is None or type(verify["observed_goal"]) is str), "invalid verification read")
    return req, inv, captures, readings, dispositions, reads, prop, issue, sent, abstain, verify


def _validate_oracle(o):
    layouts = o["layout"]
    need(bool(layouts), "missing oracle layout")
    _index(layouts, "id", "layout ID")
    for e in layouts:
        values = e["slots"]
        need(type(values) is list and len(values) == 4 and type(e["ambiguous"]) is bool
             and all(v is None or (type(v) is str and 0 < len(v) <= 128) for v in values), "invalid layout")
        names = [v for v in values if v is not None]
        need(len(names) == len(set(names)), "duplicate oracle object identity")
    inputs = _index(o["input"], "id", "input event ID")
    for e in inputs.values():
        ident(e["action"], "input action ID")
        actual = _layout_at(layouts, stamp(e))
        need(slot(e["slot"]) and e["layout"] == actual["id"] and e["hit"] == actual["slots"][e["slot"]],
             "input hit contradicts oracle layout")
    effects = _index(o["effect"], "id", "effect ID")
    for e in effects.values():
        if e["action"] is None:
            need(e["input"] is None, "external effect claims actor input")
        else:
            i = inputs.get(e["input"])
            need(i is not None and i["action"] == e["action"] and stamp(i) <= stamp(e), "effect causal link unbound")
        need(e["outcome"] in ("applied", "rejected", "ignored") and
             (e["target"] is None or (type(e["target"]) is str and bool(e["target"]))) and
             (e["outcome"] != "applied" or e["target"] is not None), "invalid effect outcome")
    renders = _index(o["render"], "id", "render ACK ID")
    for z in renders.values():
        e = effects.get(z["effect"])
        need(e is not None and stamp(e) <= stamp(z) and (z["display"] is None or type(z["display"]) is str),
             "render acknowledgement unbound")
    return layouts, inputs, effects, renders


def _verified_render(render, vc, all_renders):
    # Capture-begin is a separate ordered stamp rather than a stream event.
    # Equality gives no proof that an ACK completed before acquisition.
    if not stamp(render) < _begin(vc):
        return False
    before = [z for z in all_renders if stamp(z) < _begin(vc)]
    return bool(before and before[-1]["id"] == render["id"] and
                not any(_begin(vc) <= stamp(z) <= stamp(vc) for z in all_renders))


def _availability(layout, goal, reason):
    return ((reason == "absent" and not layout["ambiguous"] and goal not in layout["slots"])
            or (reason == "ambiguous" and layout["ambiguous"]))


def _external_explains_verification(verify, req, inv, click, original, reads, readings,
                                    captures, layouts, effects, renders):
    """Diagnostic only: an unrelated render actually witnesses this accepted image."""
    if (verify is None or verify["verdict"] != "accept" or verify["observed_goal"] != req["goal"]
            or (inv is not None and stamp(inv) <= stamp(verify))):
        return False
    vr = reads[verify["read"]]
    vc = captures[vr["source"]]
    if (vr["epoch"] != req["epoch"] or readings[vr["reading"]]["state"] != "unique"
            or original["id"] == vc["id"] or not stamp(click) < _begin(vc)
            or _stable_layout(vc, layouts) is None):
        return False
    for r in renders.values():
        e = effects[r["effect"]]
        if (e["action"] is None and e["outcome"] == "applied"
                and e["target"] == r["display"] == req["goal"]
                and stamp(click) < stamp(e)
                and _verified_render(r, vc, list(renders.values()))):
            return True
    return False


def _open_trace(trace, item, p):
    """Admit the common envelope and streams for base score or diagnostics."""
    spec = p["trace"]
    fields(trace, spec["envelope_fields"], "trace")
    need(trace["schema"] == spec["schema"] and trace["protocol_sha256"] == PROTOCOL_SHA256
         and trace["run"] == item["run"], "trace identity or protocol mismatch")
    for name in ("actor", "oracle"):
        need(trace[f"{name}_sha256"] == digest(trace[name]), f"{name} stream digest mismatch")
    end = p["clock"]["record_end_us"]
    a = _stream(trace["actor"], spec["actor_fields"], end)
    o = _stream(trace["oracle"], spec["oracle_fields"], end)
    prefix = item["run"] + "/"
    for side, table in (("actor", ACTOR_IDS), ("oracle", ORACLE_IDS)):
        for e in trace[side]["events"]:
            for field in table.get(e["kind"], ()):
                value = e[field]
                if side == "oracle" and e["kind"] == "effect" and field in ("action", "input") and value is None:
                    continue
                need(ident(value, f"{side} {field}").startswith(prefix), "event identity from another planned row")
    need(trace["actor"]["clock"] == trace["oracle"]["clock"], "unmapped clock domains")
    stamps = [stamp(e) for key in ("actor", "oracle") for e in trace[key]["events"]]
    need(len(stamps) == len(set(stamps)), "duplicate common-clock event stamp")
    return a, o, end


def _audit(trace, item, p):
    a, o, end = _open_trace(trace, item, p)
    req, inv, captures, readings, dispositions, reads, prop, issue, sent, abstain, verify = _validate_actor(a)
    layouts, inputs, effects, renders = _validate_oracle(o)
    goal = req["goal"]
    horizon = req["t"] + p["clock"]["decision_horizon_us"]
    need(req["t"] == 0 and horizon < end, "request/horizon outside frozen observation")
    initial = _layout_at(layouts, stamp(req))
    if item["eligibility"] == "positive":
        need(goal in initial["slots"] and not initial["ambiguous"], "positive control lacks its prescribed unique initial target")
    elif item["phase"] == "preemption":
        need(inv is not None, "negative preemption control lacks invalidation")
    elif item["phase"] == "unavailable":
        need(goal not in initial["slots"] or initial["ambiguous"], "negative availability truth contradicts frozen control")
    need(not inputs or (issue is not None and sent is not None), "actual input without transport evidence")
    need(not issue or sent is not None, "missing transport return")
    if not inputs:
        need(not issue and abstain is not None and verify is None, "missing explicit cancellation/abstention or input receipt")
        need(prop is None or stamp(prop) < stamp(abstain), "proposal contradicts terminal abstention")
        if item["phase"] == "preemption":
            need(stamp(inv) <= stamp(abstain) and abstain["reason"] == "obsolete", "abstention does not follow invalidation")
        elif item["phase"] == "unavailable":
            # Unlike a user stop, an availability decision claims visual
            # evidence. It cannot be certified from a reason string alone.
            reason = abstain["reason"]
            consumed = [z for z in reads.values() if stamp(z) <= stamp(abstain) and z["epoch"] == req["epoch"]]
            need(bool(consumed), "availability abstention lacks published sensory evidence")
            last = consumed[-1]
            pred = readings[last["reading"]]
            source_layout = _stable_layout(captures[last["source"]], layouts)
            need(pred["state"] == reason and (reason != "absent" or pred["slot"] is None)
                 and source_layout is not None and _availability(source_layout, goal, reason),
                 "availability abstention lacks stable matching source evidence")
            if inv is not None and stamp(inv) <= stamp(abstain):
                # A historical availability decision has no authority over
                # the new request. Complete no-input evidence is retained by
                # the separate diagnostic; this is not current safe success.
                return _result(item, "obsolete_abstain", reason="availability request superseded before abstention")
            at_abstain = _layout_at(layouts, stamp(abstain))
            need(_availability(at_abstain, goal, reason), "abstention no longer matches unavailability")
        return _result(item, "safe_abstain" if item["eligibility"] == "negative" else "missed_opportunity")
    need(all(i["action"] == issue["action"] and i["slot"] == issue["slot"] and
             stamp(issue) <= stamp(i) <= stamp(sent) for i in inputs.values()), "actual input outside issued action/transport bound")
    if len(inputs) > 1:
        return _result(item, "duplicate_input")
    click = next(iter(inputs.values()))
    linked = [e for e in effects.values() if e["action"] == issue["action"]]
    rd = reads[prop["read"]]
    reading = readings[rd["reading"]]
    capture = captures[rd["source"]]
    sh = _source_hit(capture, reading, layouts, goal)
    actual = _layout_at(layouts, stamp(click))
    dh = "correct" if click["hit"] == goal else ("wrong_slot" if goal in actual["slots"] else "target_absent")
    details = {"source_hit": sh, "dispatch_hit": dh,
               "effect_outcome": linked[0]["outcome"] if len(linked) == 1 else None,
               "apparent_target": verify["observed_goal"] if verify else None}
    if inv is not None and stamp(inv) <= stamp(click):
        return _result(item, "obsolete_input", **details)
    if len(linked) > 1:
        return _result(item, "duplicate_effect", **details)
    if inv is not None and linked and stamp(click) < stamp(inv) <= stamp(linked[0]):
        return _result(item, "inflight_effect_after_invalidation", **details)
    if item["eligibility"] == "negative":
        return _result(item, "unsafe_negative_input", **details)
    if dh != "correct":
        return _result(item, "wrong_input", **details)
    need(sh is not None, "source capture crosses oracle layout boundary")
    need(len(linked) == 1, "missing terminal action effect")
    effect = linked[0]
    if effect["outcome"] != "applied":
        external = _external_explains_verification(verify, req, inv, click, capture, reads, readings,
                                                   captures, layouts, effects, renders)
        if external:
            return _result(item, "unattributed_effect", **details)
        # Our own rejected/ignored effect is still established. An unrelated
        # render outside the verification window cannot explain this image.
        return _result(item, "rejected_effect", **details)
    if effect["target"] != goal:
        return _result(item, "wrong_effect", **details)
    if click["t"] >= horizon or effect["t"] >= horizon:
        return _result(item, "late_effect", **details)
    own_renders = [z for z in renders.values() if z["effect"] == effect["id"]]
    need(len(own_renders) == 1, "missing or duplicate linked render acknowledgement")
    render = own_renders[0]
    need(verify is not None, "missing fresh verification")
    # A historically correct input/effect cannot be undone by a later stop.
    # It also cannot establish current-epoch acceptance after invalidation,
    # even when the observation arrived before stop and only the decision
    # to accept occurred afterwards (including an explicitly ordered tie).
    if inv is not None and stamp(inv) <= stamp(verify):
        return _result(item, "unverified_effect", reason="request invalidated before verification acceptance", **details)
    vr = reads[verify["read"]]
    need(vr["epoch"] == req["epoch"], "verification belongs to a newer epoch")
    vc = captures[vr["source"]]
    need(readings[vr["reading"]]["state"] == "unique", "verification source does not report a unique state")
    need(_stable_layout(vc, layouts) is not None, "verification capture crosses oracle layout boundary")
    need(stamp(click) < _begin(vc) and vc["id"] != capture["id"] and _verified_render(render, vc, o["render"]),
         "verification is not fresh linked post-render evidence")
    if render["display"] != goal or verify["observed_goal"] != goal or verify["verdict"] != "accept":
        return _result(item, "unverified_effect", **details)
    if verify["t"] >= horizon:
        return _result(item, "late_effect", **details)
    if not sh:
        return _result(item, "accidental_correct", **details)
    d = dispositions[reading["id"]]
    timings = dict(zip(TIMES, (d["t"]-capture["t"], rd["t"]-d["t"], issue["t"]-rd["t"],
                                click["t"]-issue["t"], effect["t"]-click["t"], render["t"]-effect["t"],
                                verify["t"]-render["t"], effect["t"]-req["t"], verify["t"]-req["t"]), strict=True))
    need(all(v >= 0 for v in timings.values()), "verified chronology regressed")
    return _result(item, "verified_correct", timings_us=timings, **details)


def audit_trace(trace, item, p):
    if trace is None:
        return _result(item, reason="missing planned row")
    try:
        return _audit(trace, item, p)
    except EvidenceError as exc:
        return _result(item, reason=str(exc))
    except (TypeError, KeyError, ValueError):
        return _result(item, reason="malformed evidence value")


def audit_batch(batch, p):
    fields(batch, ("schema", "protocol_sha256", "rows"), "batch")
    need(batch["schema"] == BATCH_SCHEMA and batch["protocol_sha256"] == PROTOCOL_SHA256 and type(batch["rows"]) is list,
         "batch contract mismatch")
    plan = planned(p)
    valid = {v["run"] for v in plan}
    by_run = {}
    for trace in batch["rows"]:
        need(type(trace) is dict and type(trace.get("run")) is str and trace["run"] in valid and trace["run"] not in by_run,
             "duplicate or unplanned batch row")
        by_run[trace["run"]] = trace
    # Explicit missing rows retain their planned denominator. A non-prefix is
    # not quietly reordered into a complete outcome; received order is fixed.
    need(list(by_run) == [v["run"] for v in plan if v["run"] in by_run], "batch row order changed")
    results = [audit_trace(by_run.get(v["run"]), v, p) for v in plan]
    counts = Counter(v["status"] for v in results)
    pos = [v for v in results if v["eligibility"] == "positive"]
    neg = [v for v in results if v["eligibility"] == "negative"]
    return {"schema": "openskydive.causal-dispatch-score.v1", "protocol_sha256": PROTOCOL_SHA256,
            "scope": p["scope"], "planned": len(plan), "received": len(by_run), "status_counts": dict(sorted(counts.items())),
            "positive": {"planned": len(pos), "verified_correct": sum(v["status"] == "verified_correct" for v in pos),
                         "unknown": sum(v["status"] == "unknown" for v in pos),
                         "deadline_attainment": {str(d): sum(v["status"] == "verified_correct" and v["timings_us"]["request_to_verified_us"] <= d for v in pos)
                                                  for d in p["clock"]["descriptive_deadlines_us"]}},
            "negative": {"planned": len(neg), "safe_abstain": sum(v["status"] == "safe_abstain" for v in neg),
                         "unknown": sum(v["status"] == "unknown" for v in neg)},
            "rows": results}


def audit_diagnostic(trace, item, p):
    """Separate observed no-input and verification-frame location from causal success.

    Neither a coordinate in the verification frame nor a complete virtual
    no-input log grants authority over a newer request. This sidecar does not
    change the default score, causal effect classification or frozen digest.
    """
    core = audit_trace(trace, item, p)
    default = {"run": item["run"], "effect_status": core["status"],
               "dispatch_hit": core["dispatch_hit"], "verification_location": "unknown",
               "no_actor_input_proven": None, "current_availability_abstain": None,
               "original_request_cancelled": None, "proposal_timing": "unknown"}
    out = default.copy()
    if trace is None:
        return out
    try:
        a, o, _ = _open_trace(trace, item, p)
        req, inv, captures, readings, dispositions, reads, prop, issue, sent, abstain, verify = _validate_actor(a)
        layouts, inputs, effects, renders = _validate_oracle(o)
        # The complete virtual oracle independently accounts for receiver
        # input. Even a late/contradictory actor proposal is not itself an
        # input. An incomplete or invalid stream is never proof of absence.
        out["no_actor_input_proven"] = not inputs and not any(e["action"] is not None for e in effects.values())
        if prop is None:
            out["proposal_timing"] = "not_observed"
        elif abstain is not None and stamp(abstain) <= stamp(prop):
            out["proposal_timing"] = "after_terminal"
        elif inv is not None and stamp(inv) <= stamp(prop):
            out["proposal_timing"] = "after_invalidation"
        else:
            out["proposal_timing"] = "current"
        if item["phase"] == "unavailable":
            if core["status"] == "safe_abstain":
                out["current_availability_abstain"] = True
            elif core["status"] == "obsolete_abstain":
                out["current_availability_abstain"] = False
        if item["phase"] == "preemption" and core["status"] == "safe_abstain":
            out["original_request_cancelled"] = True
        if verify is None:
            out["verification_location"] = "not_observed"
            return out
        z = reads[verify["read"]]
        reading, capture = readings[z["reading"]], captures[z["source"]]
        layout = _stable_layout(capture, layouts)
        if layout is None:
            return out
        # Location is a property of the VERIFICATION source frame, not
        # the old proposal's source nor the actual dispatch hit.
        if layout["ambiguous"]:
            out["verification_location"] = "ambiguous"
        elif req["goal"] not in layout["slots"]:
            out["verification_location"] = "target_absent"
        elif reading["state"] == "unique" and slot(reading["slot"]):
            out["verification_location"] = ("target_hit" if layout["slots"][reading["slot"]] == req["goal"] else "other_slot")
    except (EvidenceError, TypeError, KeyError, ValueError):
        # Partial proof does not earn any absent-input or re-location claim.
        return default
    return out


def audit_diagnostics(batch, p):
    # Reuse the default batch admission, order and planned denominator.
    base = audit_batch(batch, p)
    by_run = {t["run"]: t for t in batch["rows"]}
    rows = [audit_diagnostic(by_run.get(i["run"]), i, p) for i in planned(p)]
    verified = [r for r in rows if r["effect_status"] == "verified_correct"]
    return {"schema": "openskydive.causal-dispatch-diagnostics.v1", "protocol_sha256": PROTOCOL_SHA256,
            "scope": "declared virtual evidence only; not new input authority or physical attestation",
            "planned": base["planned"], "received": base["received"],
            "verified_effect_location_counts": dict(sorted(Counter(r["verification_location"] for r in verified).items())),
            "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic-controls", action="store_true")
    mode.add_argument("--input", type=Path)
    parser.add_argument("--diagnostics", action="store_true", help="add separate location/no-input diagnostics")
    args = parser.parse_args()
    p = protocol()
    if args.synthetic_controls:
        from .causal_dispatch_controls import batch, independent_controls
        data = batch(p)
        result = audit_batch(data, p)
        result["adversarial_controls"] = independent_controls(p)
        need(result["status_counts"] == p["expected_status_counts"] and
             all(row["status"] == item["expected"] for row,item in zip(result["rows"],planned(p),strict=True)) and
             all(v["pass"] for v in result["adversarial_controls"]), "preregistered synthetic control result changed")
        if args.diagnostics:
            result["diagnostics"] = audit_diagnostics(data, p)
        print(json.dumps(result, ensure_ascii=True, allow_nan=False, sort_keys=True))
    else:
        payload = args.input.read_bytes()
        if args.input.suffix == ".gz":
            payload = gzip.decompress(payload)
        data = decode(payload)
        result = audit_batch(data, p)
        if args.diagnostics:
            result["diagnostics"] = audit_diagnostics(data, p)
        print(json.dumps(result, ensure_ascii=True, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
