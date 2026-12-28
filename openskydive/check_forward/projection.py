"""Link each synthetic request to raw vectors and relative clocks, with explicit field lists."""

from . import require
from .disclosure import (
    BLOCKERS,
    CONSUMERS,
    DISPOSITIONS,
    OPS,
    PURPOSES,
    RESULTS,
    ROUTES,
    STAGES,
    Clock,
    app,
    bit,
    delivery,
    duration,
    event,
    ids,
    index,
    integer,
    label,
    number,
    page,
    partial_page,
    pick,
    request,
    sha,
    trusted,
    value_or_xy,
    vector,
)
from .plan import schedule


def cache_entry(e, clock):
    cache = e["cache"]
    row = {
        "category": label(e["category"], ROUTES),
        "at": clock.relative(e["entry"]),
        "capture_start": clock.relative(e["capture_start"]),
        **pick(e, ("entry_seq", "prior", "call", "source", "result")),
        **pick(e, ("eligible", "forced"), bit),
        **pick(
            e,
            ("decided", "dispatched", "submit_start", "submit_end", "returned"),
            clock.host,
        ),
        "cache": {
            "priority": label(cache["priority"], frozenset()),
            **pick(
                cache,
                ("allow", "delta", "force_fresh", "view", "image", "changed"),
                bit,
            ),
            **pick(cache, ("source", "encoded", "fresh")),
            **pick(cache, ("start", "boundary"), clock.relative),
            "delta_l1": number(cache["delta_l1"])
            if cache["delta_l1"] is not None
            else None,
        },
    }
    for point in ("reuse", "handoff"):
        if point not in e:
            continue
        s = e[point]
        row[point] = {
            **pick(s, ("newest", "waiting")),
            **pick(s, ("current", "closing"), bit),
            "checked": clock.host(s["checked"]),
            "blocked": [label(v, BLOCKERS) for v in s["blocked"]],
        }
    return row


def output(o, reader, clock):
    result = {
        "reason": label(o["reason"], {"normal", "cache"}),
        "delta_l1": number(o["delta_l1"]),
        "goal_at_entry": app(o["goal_at_entry"]),
        **pick(
            o,
            (
                "entry_seq",
                "seq",
                "source",
                "generation",
                "signal_generation",
                "version_at_entry",
            ),
        ),
        **pick(
            o, ("entry", "source_start", "start", "end", "published_at"), clock.journal
        ),
        **pick(o, ("signal_closing", "busy_at_entry"), bit),
    }
    if o["reason"] == "normal":
        require(reader["seq"] == o["seq"], "different model owner")
        (scope,) = reader["affinity"]
        result.update(
            scores=vector(o["scores"], 29),
            cells=vector(o["cells"], 29, index),
            grid=sha(reader["grid"]),
            worker={
                **pick(
                    reader,
                    ("see_start", "worker", "start", "end", "returned"),
                    clock.host,
                ),
                **pick(reader, ("before_class", "after_class")),
                "cycles": integer(reader["cycles"]),
                "same_processor": bit(reader["same_processor"]),
                "scope": {
                    **pick(
                        scope, ("start", "end", "bound_at", "returned_at"), clock.host
                    ),
                    **pick(scope, ("threads",)),
                    **{
                        k: vector(scope[k], 2, index)
                        for k in ("original", "active", "on_return", "restored")
                    },
                },
            },
        )
    else:
        require(reader is None, "unreported model")
    return result


def frames(data, evidence, obs, clock):
    entries = {e["entry_seq"]: e for e in data["entries"]}
    results = {o["seq"]: o for o in data["journal"]["readings"]}
    readers = {m["seq"]: m for m in evidence["models"]["reader"]}
    rows = []
    for capture, f in zip(evidence["captures"], obs["frames"], strict=True):
        seq = index(f["seq"])
        require(seq == capture["seq"] == len(rows) + 1, "missing capture position")
        rows.append(
            {
                "seq": seq,
                "rgb": sha(capture["rgb"]),
                "jpeg": sha(capture["jpeg"]),
                **pick(
                    capture,
                    (
                        "start_ns",
                        "start",
                        "cdp_end",
                        "decode_start",
                        "decode_end",
                        "returned",
                        "end_ns",
                    ),
                    clock.host,
                ),
                **pick(capture, ("frame_start", "frame_end"), clock.journal),
                **pick(f, ("source_read", "rejected", "request", "action", "check")),
                **pick(f, ("call",)),
                "category": label(f["category"], ROUTES),
                **(
                    {"purpose": label(f["purpose"], PURPOSES)} if "purpose" in f else {}
                ),
                **pick(
                    f,
                    (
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
                    ),
                    bit,
                ),
                "entry": cache_entry(entries[seq], clock) if seq in entries else None,
                "output": output(results[seq], readers.get(seq), clock)
                if seq in results
                else None,
            }
        )
    return rows


def returned(r, clock):
    return {
        **pick(r, ("seq", "source", "generation", "min_seq")),
        **pick(r, ("start", "end", "after", "boundary"), clock.journal),
    }


def calls(data, obs, clock):
    j = data["journal"]
    result = []
    rejects = obs["rejections"]
    require(len(rejects) == len(j["rejects"]), "missing rejected read")
    for q, w in zip(data["calls"], obs["windows"], strict=True):
        require(q["id"] == w["call"] == len(result), "call linkage")
        rejected = []
        for i in range(q["reject_begin"], q["reject_end"]):
            r = rejects[i]
            rejected.append(
                {
                    **returned(j["rejects"][i], clock),
                    "id": index(i),
                    **pick(r, ("marked_call", "result")),
                    **pick(
                        r,
                        (
                            "entry_to_reject",
                            "reject_to_return",
                            "reject_to_valid",
                            "next_start",
                            "next_return",
                        ),
                        duration,
                    ),
                    "category": label(r["category"], ROUTES),
                }
            )
        result.append(
            {
                **pick(
                    q,
                    (
                        "id",
                        "version",
                        "request",
                        "action",
                        "check",
                        "minimum",
                        "frame",
                        "source",
                        "read",
                    ),
                ),
                **pick(q, ("after", "start", "exit"), clock.relative),
                **pick(q, ("returned", "classified"), clock.host),
                "purpose": label(q["purpose"], PURPOSES),
                "use": label(q["disposition"], DISPOSITIONS),
                "error": label(q.get("error"), {"TimeoutError", "CancelledError"}),
                **pick(
                    w,
                    ("first", "first_after", "first_real", "used", "effective_source"),
                ),
                **pick(w, ("changes", "published_changes"), ids),
                **pick(w, ("strict", "valid", "gap", "published_not_used"), bit),
                "effective": clock.relative(w["effective"]),
                "rejections": rejected,
                "raw": returned(j["reads"][q["read"]], clock) if "read" in q else None,
            }
        )
    return result


def checks(data, models, summary, clock):
    journal = data["journal"]
    result = {}
    for c in summary["checks"]:
        k, n, idx, rid = (c[key] for key in ("action", "check", "effect", "receipt"))
        action = journal["actions"][k]
        raw = action["checks"][n] if c["recorded"] else None
        r, model = journal["effects"][idx], models["effect"][idx]
        entry = {
            **pick(c, ("action", "check", "call", "before", "after", "effect")),
            "at": clock.journal(raw["at"]) if raw is not None else None,
            "verdict": label(raw["verdict"], RESULTS) if raw is not None else None,
            "original": label(r["verdict"], RESULTS),
            "begin": clock.journal(r["start"]),
            "return": clock.journal(r["end"]),
            **pick(model, ("start", "end"), clock.host),
            **pick(model, ("goal", "kind")),
            "features": vector(model["features"], 15),
            "logits": vector(model["logits"], 3),
            "probabilities": vector(r["raw"], 3),
            "receipt": None,
        }
        if rid is not None:
            m, original = models["receipt"][rid], journal["receipts"][rid]
            entry["receipt"] = {
                "id": index(rid),
                "gray": sha(m["gray"]),
                "logit": vector(m["logits"], 1)[0],
                **pick(m, ("start", "end"), clock.host),
                "mismatch": number(original["mismatch"]),
                "begin": clock.journal(original["start"]),
                "return": clock.journal(original["end"]),
            }
        if raw is None:
            require(
                n == len(action["checks"])
                and rid is not None
                and action.get("timed_out") is True
                and "comparison_timeout" in action,
                "incomplete comparison without timeout",
            )
            entry["drained"] = clock.journal(action["comparison_timeout"]["drained"])
        require((k, n) not in result, "duplicate check")
        result[k, n] = entry
    return result


def actions(data, models, summary, clock):
    by_check = checks(data, models, summary, clock)
    details = summary["detail"]["actions"]
    facts = {f["action"]: f for r in summary["rows"] for f in r["effects"]}
    result = []
    for a, d in zip(data["journal"]["actions"], details, strict=True):
        k = index(d["action"])
        require(k == len(result), "action order")
        result.append(
            {
                "id": k,
                "request": index(d["request"]),
                "kind": label(a["kind"], OPS),
                "input": value_or_xy(a["input"]),
                "goal": app(a["goal"]),
                **pick(a, ("seq", "version", "draft_seq")),
                **pick(
                    a,
                    (
                        "issue",
                        "sent",
                        "draft_at",
                        "expect_start",
                        "expected_at",
                        "blocked_at",
                    ),
                    clock.journal,
                ),
                **pick(a, ("input_blocked", "interrupted", "timed_out"), bit),
                "guards": [
                    [clock.journal(t), bit(ok)] for t, ok in a.get("guards", [])
                ],
                "checks": [by_check[k, n] for n in range(len(a["checks"]))],
                "comparison_timeout": by_check.get((k, len(a["checks"]))),
                **pick(
                    d,
                    (
                        "observe",
                        "raw_read",
                        "signal",
                        "last_check",
                        "terminal_at",
                        "comparison_start",
                        "comparison_end",
                        "comparison_drained",
                    ),
                    clock.relative,
                ),
                **pick(d, ("rejects", "waits", "calls", "effects")),
                "terminal": label(d["verdict"], RESULTS),
                "read_timeout": bit(d["read_timeout"]),
                "fact": delivery(facts[k], clock),
            }
        )
    return result


def transactions(data, clock):
    result = []
    for tx in data["journal"]["transactions"]:
        d = tx["delivery"]
        entry = {
            **pick(tx, ("ordinal", "role", "version", "seq")),
            "goal": app(tx["goal"]),
            "receipt_at": clock.journal(tx.get("receipt_at")),
            "delivery": None,
        }
        if d is not None:
            current = entry["delivery"] = {
                **pick(
                    d,
                    (
                        "queued",
                        "start",
                        "end",
                        "duplicate_end",
                        "worker_start",
                        "computed",
                        "worker_end",
                    ),
                    clock.journal,
                ),
                **pick(d, ("ordinal", "version")),
                "receipt_publication_schema": label(
                    d["receipt_publication_schema"], {"openskydive.online.v1"}
                ),
                "live_producer_end": bit(d["live_producer_end"]),
                "result": label(d["result"], CONSUMERS),
                "duplicate": label(d["duplicate"], CONSUMERS),
                "gate_logits": vector(d["gate_logits"], 2)
                if "gate_logits" in d
                else None,
                "candidate_logits": vector(d["candidate_logits"], 13)
                if "candidate_logits" in d
                else None,
            }
            if "redelivery" in d:
                prev = d["redelivery"]
                current["redelivery"] = {
                    **pick(prev, ("ordinal", "version")),
                    **pick(prev, ("at", "end"), clock.journal),
                    "result": label(prev["result"], CONSUMERS),
                }
        result.append(entry)
    return result


def policy(data, models, summary, clock):
    journal = data["journal"]
    return {
        "demands": [
            {"at": clock.journal(at), "version": index(version), "goal": app(goal)}
            for at, version, goal in journal["demands"]
        ],
        "queries": [
            {
                **pick(
                    q,
                    (
                        "version",
                        "initial_seq",
                        "reread_seq",
                        "command",
                        "proposal",
                        "first_action",
                        "action_end",
                    ),
                ),
                **pick(q, ("ready", "end"), clock.journal),
            }
            for q in journal["queries"]
        ],
        "delta": [
            {
                "kind": label(s["kind"], {"init", "command", "candidate"}),
                **pick(s, ("request", "seq", "event", "proposal", "call", "action")),
                "advance": bit(s["advance"]),
                "begin": clock.host(s["start"]),
                "return": clock.host(s["end"]),
                **pick(m, ("start", "end"), clock.host),
                "input": vector(m["input"], 19),
                "logits": vector(m["logits"], 13),
            }
            for s, m in zip(summary["steps"], models["delta"], strict=True)
        ],
        "gate": [
            {
                **pick(g, ("action", "seq")),
                **pick(m, ("start", "end"), clock.host),
                "input": vector(m["input"], 29),
                "logits": vector(m["logits"], 2),
            }
            for g, m in zip(summary["gates"], models["gate"], strict=True)
        ],
        "commands": [
            {
                **pick(c, ("version", "seq", "event", "proposal", "ordinal")),
                **pick(c, ("start", "end", "at"), clock.journal),
                **pick(c, ("committed",), bit),
                **({"logits": vector(c["logits"], 13)} if "logits" in c else {}),
                "purpose": label(
                    c["purpose"],
                    {"init", "pause", "select", "receipt", "resume", "other_role"},
                ),
            }
            for c in journal["commands"]
        ],
        "attempts": [
            {
                **pick(
                    a,
                    ("owner", "current", "seq", "generation", "observation_generation"),
                ),
                "at": clock.journal(a["at"]),
                "kind": label(a["kind"], {"navigate", "save"}),
                "reason": label(a["reason"], {"ready", "changed_view", "obsolete"}),
            }
            for a in journal["attempts"]
        ],
        "transactions": transactions(data, clock),
        "versions": [
            {
                "version": index(v["version"]),
                "purpose": label(v["purpose"], {"init", "external", "slot_close"}),
                **pick(
                    v,
                    ("submitted_at", "registered_at", "invalidated_at", "end"),
                    clock.journal,
                ),
            }
            for v in journal["requests"]
        ],
        "generations": [
            {
                **pick(v, ("start", "end", "after", "boundary"), clock.journal),
                **pick(v, ("call", "number", "reject_count", "marks")),
            }
            for v in journal["generations"]
        ],
        "boundaries": [
            {
                **pick(b, ("version", "generation")),
                "phase": label(b["phase"], {"issue", "sent"}),
                "at": clock.journal(b["at"]),
            }
            for b in journal["boundaries"]
        ],
    }


def costs(summary):
    work, cost = summary["observations"]["work"], summary["cost"]
    numeric = summary["numeric"]
    return {
        "cost": {
            **pick(cost, ("cpu", "lifetime_cpu"), integer),
            **pick(cost, ("lifetime", "startup", "shutdown"), duration),
            **{k: vector(cost[k], 2, integer) for k in ("cpu_parts", "lifetime_parts")},
            **pick(
                cost,
                (
                    "reader",
                    "capture",
                    "paint_changes",
                    "uncovered",
                    "checks",
                    "changed_checks",
                    "unpublished",
                    "distinct_changes",
                    "distinct_published",
                    "gap_frames",
                    "published_not_used",
                    "cleanup",
                    "strict",
                    "effective",
                    "job_processes",
                ),
            ),
            "endpoints_ok": bit(cost["endpoints_ok"]),
            "endpoint_errors": vector(
                cost["endpoint_errors"], 2, lambda p: vector(p, 2, duration)
            ),
        },
        "work": {
            **{
                k: {
                    **pick(
                        work[k],
                        (
                            "count",
                            "all",
                            "pre",
                            "post",
                            "cross_in",
                            "cross_out",
                            "unreturned",
                        ),
                    ),
                    **pick(work[k], ("sum", "union"), integer),
                    "segments": vector(work[k]["segments"], 21, index),
                }
                for k in ("capture", "reader", "delta", "gate", "effect", "receipt")
            },
            "cycles": integer(work["cycles"]),
            "all_model_intervals": pick(
                work["all_model_intervals"], ("sum", "union"), integer
            ),
        },
        "offline": {
            "counts": pick(
                numeric["counts"],
                (
                    "reader",
                    "captures",
                    "paints",
                    "gates",
                    "receipt",
                    "effect",
                    "delta",
                    "gate",
                ),
            ),
            "errors": pick(
                numeric["errors"],
                ("pooled", "effect_logits", "effect_probability", "mismatch"),
                number,
            ),
        },
    }


def projected(spec, session, summary, data=None, evidence=None):
    """An unverified trace only supplies assigned rows, status, known harms and safe indices."""
    name = session[0] + session[3]
    require(name == summary["name"], "different session name")
    releases, tasks = schedule(spec, session)
    instructions = [m.value for m in releases if m.kind == "request"]
    checked = bit(summary["verified"])
    require(checked is not None, "absent audit status")
    clock = Clock(data["t0"], data["journal"]["origin_ns"]) if checked else None
    if not checked and summary.get("t0") is not None:
        clock = Clock(summary["t0"], summary["t0"])
    result = {
        "name": name,
        "verified": checked,
        "stage": label(summary.get("stage", "verified"), STAGES),
        "supervision": bit(summary.get("supervision", False)),
        "rows": [
            {
                **request(r, t, clock),
                "expected_commands": list(m.commands),
                "expected_text": m.text,
            }
            for r, t, m in zip(summary["rows"], tasks, instructions, strict=True)
        ],
    }
    if not checked:
        # Keep the existence of the host origin independent of prefix survival.
        # A damaged sender can still leave separately attributable page facts.
        result["has_origin"] = clock is not None
        sender = summary.get("sender")
        if sender:
            require(
                sender["anchored"] is result["has_origin"],
                "different sender and session clock origins",
            )
            result["sender"] = {
                "anchored": bit(sender["anchored"]),
                "releases": [
                    {
                        **pick(d, ("serial", "slot")),
                        "kind": label(d["kind"], {"request", "setup", "close", "end"}),
                        **pick(
                            d,
                            ("due", "wake", "inserted", "notified", "notify_end"),
                            duration,
                        ),
                    }
                    for d in sender["releases"]
                ],
            }
        result["unclaimed"] = [
            partial_page(e, clock, unbound=True) for e in summary.get("unclaimed", [])
        ]
        return result
    require(
        data["name"] == name
        and tuple(data["session"]) == session
        and data["t0"] == summary["t0"]
        and data["journal"]["origin_ns"] == summary["journal_origin"],
        "session binding or anchor mismatch",
    )
    obs = summary["observations"]
    models = evidence["models"]
    end = data["journal"]["producer_end"]
    init = summary["initialization"]
    result.update(
        journal_offset=clock.offset,
        journal_bounds=vector(data["journal"]["origin_bounds"], 2, clock.host),
        journal_end=clock.journal(data["journal"]["end"]),
        publication={
            "format": label(data["journal"]["format"], {"openskydive.online.v1"}),
            **pick(data["journal"], ("publication", "publication_lifecycle"), bit),
        },
        phases=[
            {
                "phase": label(
                    kind,
                    {
                        "loading",
                        "loaded",
                        "launch",
                        "page",
                        "continuous",
                        "reader_drained",
                        "capture_drained",
                        "sealed_page",
                        "browser_closed",
                    },
                ),
                "at": clock.host(at),
            }
            for kind, at in data["stages"]
        ],
        releases=[
            {
                "serial": index(d["serial"]),
                "slot": index(d["item"]["slot"]),
                "kind": label(d["item"]["kind"], {"request", "setup", "close", "end"}),
                "due": clock.host(d["item"]["due"]),
                **pick(d, ("wake", "inserted", "notified", "notify_end"), clock.host),
            }
            for d in data["deliveries"]
        ],
        initialization={
            "expected": vector(init["expected"], 3, app),
            "observed": [[app(a) for a in group] for group in init["observed"]],
            "proposals": vector(init["proposals"], 3, index),
            "correct": bit(init["correct"]),
        },
        producer_end={
            **pick(end, ("generation", "latest")),
            **pick(end, ("closing_at", "drained_at"), clock.journal),
            "unpublished": ids(end["unpublished"]),
        },
        events=[event(e, clock) for e in data["events"]],
        pages=[page(e, clock) for e in data["page"]],
        trusted=[trusted(e) for e in data["trusted"]],
        frames=frames(data, evidence, obs, clock),
        calls=calls(data, obs, clock),
        actions=actions(data, models, summary, clock),
        draws=[
            {
                **pick(d, ("id", "slot", "action")),
                "png": sha(d["png"]),
                "rgb": sha(rgb),
                **pick(d, ("start", "show", "ack", "end"), clock.host),
            }
            for d, rgb in zip(
                evidence["draws"], summary["numeric"]["draw_rgb"], strict=True
            )
        ],
        changed_draws=[
            {
                **pick(d, ("draw", "action")),
                **pick(d, ("ack", "stop"), clock.host),
                **pick(d, ("nonpositive", "cross_slot"), bit),
                "frames": ids(d["frames"]),
            }
            for d in obs["draws"]
        ],
        waits=[
            {
                **pick(
                    w,
                    (
                        "action",
                        "request",
                        "check",
                        "next_call",
                        "source",
                        "first",
                        "first_after",
                        "first_real",
                    ),
                ),
                **pick(w, ("at", "start", "effective"), clock.relative),
                **pick(w, ("wait_read", "enter_read"), duration),
                "usage": label(w["usage"], DISPOSITIONS),
                "strict": bit(w["strict"]),
            }
            for w in summary["detail"]["waits"]
        ],
        **policy(data, models, summary, clock),
        **costs(summary),
    )
    return result
