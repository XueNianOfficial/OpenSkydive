"""Second event walk. Start from physical rows, version lifetimes and Decimal journal stamps."""

from collections import Counter, defaultdict
from decimal import Decimal
from itertools import pairwise

from . import require
from .findings import Findings

SCALE = 1_000_000


def tick(value):
    value = Decimal(str(value)).scaleb(6)
    require(value.is_finite() and value == value.to_integral_value(), "fractional ns")
    return int(value)


def uniquely(items):
    (value,) = items
    return value


def routes(data, evidence, observed):
    """Merge transitions into a time-ordered sweep; compare with the interval lookup."""
    j = data["journal"]
    events = defaultdict(list)
    for q in data["calls"]:
        events[q["start"]].append(("open", q))
        events[q["exit"]].append(("exit", q))
    for item in j["readings"]:
        if item["reason"] != "cache" and "published_at" in item:
            events[tick(item["published_at"])].append(("real", item))
    closed = tick(j["producer_end"]["closing_at"])
    for item in data["entries"]:
        events[item["entry"]].append(("probe", item))
    current = latest = None
    n = 0
    assigned = {item["entry_seq"]: item for item in j["readings"]}
    for at, batch in sorted(events.items()):
        tie = any(label != "probe" for label, _ in batch)
        for label, e in batch:
            if label != "probe":
                continue
            n += 1
            k = e["entry_seq"]
            start = tick(evidence["captures"][k - 1]["frame_start"])
            category = "idle"
            if at >= closed:
                category = "closed"
            elif tie:
                category = "tie"
            elif current is not None:
                lower = current["minimum"]
                category = "check" if lower else "read"
                if k <= lower or start < current["after"]:
                    category = "early"
                elif (
                    latest
                    and latest["seq"] <= lower
                    and tick(latest["source_start"]) >= current["after"]
                ):
                    category = "risk"
            line = observed["frames"][k - 1]
            require(
                line["category"] == category
                and line["call"] == (current["id"] if current else None)
                and e["prior"] == (latest["seq"] if latest else None)
                and e["result"] == assigned[k]["seq"]
                and e["entry"] == tick(assigned[k]["entry"])
                and e["forced"] is (data["name"][-1] == "F" and e["eligible"]),
                "independent causal marker mismatch",
            )
        for label, e in batch:
            if label == "open":
                require(current is None, "overlapping outer calls")
                current = e
            elif label == "exit":
                require(e is current, "exited a different call")
                current = None
            elif label == "real":
                latest = e
    require(current is None and n == len(j["readings"]), "incomplete sweep")
    return n


def exposures(data, evidence, observed, receipt, numeric):
    """Separate summation for changed captures, signal opportunities and job endpoints."""
    cost = observed["cost"]
    a, b = data["t0"], data["t0"] + 10**10
    captures, draws = evidence["captures"], evidence["draws"]
    models = evidence["models"]
    require(
        cost["capture"] == len([f for f in captures if a <= f["start_ns"] < b])
        and cost["reader"] == len([m for m in models["reader"] if a <= m["start"] < b]),
        "different fixed interval",
    )
    if receipt is not None:
        start, stop = receipt["samples"]
        used = sum(100 * (stop[k] - start[k]) for k in ("kernel", "user"))
        life = sum(100 * receipt["final"][k] for k in ("kernel", "user"))
        offsets = [
            abs(s[k] - t)
            for s, t in ((start, a), (stop, b))
            for k in ("before", "after")
        ]
        require(
            used == cost["cpu"]
            and life == cost["lifetime_cpu"]
            and cost["endpoints_ok"] is (max(offsets) <= 5_000_000),
            "different job CPU",
        )
    boundaries = [
        a,
        *(
            d["item"]["due"]
            for d in data["deliveries"]
            if d["item"]["kind"] == "request"
        ),
        b,
    ]
    for key, events in {"capture": captures, **models}.items():
        field = "start_ns" if key == "capture" else "start"
        segments = [
            sum(left <= m[field] < right for m in events)
            for left, right in pairwise(boundaries)
        ]
        work = observed["work"][key]
        require(
            len(segments) == 21
            and work["segments"] == segments
            and work["count"] == sum(segments)
            and work["all"] == len(events),
            "different model or acquisition segment",
        )
    changes = []
    for k in numeric["draw_changes"]:
        current = draws[k]
        if current["action"] is None:
            continue
        end = a + current["slot"] * 10**9 + 960_000_000
        if k + 1 < len(draws):
            end = min(end, draws[k + 1]["start"])
        changes.append(
            (
                k,
                [
                    f["seq"]
                    for f in captures
                    if current["ack"] <= f["start_ns"] < end and f["end_ns"] < end
                ],
            )
        )
    require(
        changes == [(r["draw"], r["frames"]) for r in observed["draws"]]
        and sum(len(v) == 0 for _, v in changes) == cost["uncovered"],
        "different coverage intervals",
    )
    j = data["journal"]
    signals = {
        o["seq"]: o
        for o in j["readings"]
        if "published_at" in o and o["reason"] != "cache" and o["seq"] == o["source"]
    }
    changed = {
        k
        for k in range(2, len(captures) + 1)
        if captures[k - 2]["rgb"] != captures[k - 1]["rgb"]
    }
    require(sorted(changed) == numeric["changed"], "different bytewise changes")
    gaps = 0
    for q, w in zip(data["calls"], observed["windows"], strict=True):
        candidates, eligible = [], []
        for f in captures[q["minimum"] :]:
            if tick(f["frame_end"]) > q["exit"]:
                break
            if tick(f["frame_start"]) < q["after"]:
                continue
            seq = f["seq"]
            candidates.append(seq)
            if seq not in signals:
                continue
            o = signals[seq]
            at = tick(o["published_at"])
            generations = [
                g for g in j["generations"] if tick(g["end"]) <= max(at, q["start"])
            ]
            floor = tick(generations[-1]["boundary"]) if generations else 0
            if (
                at <= q["exit"]
                and at < tick(j["producer_end"]["closing_at"])
                and len(generations) == o["generation"] == o["signal_generation"]
                and tick(f["frame_start"]) >= floor
            ):
                eligible.append(seq)
        different, visible = (
            changed.intersection(candidates),
            changed.intersection(eligible),
        )
        gaps += int(q["purpose"] == "verify" and bool(different) and not visible)
        first_after = next(
            (s for s in candidates if tick(captures[s - 1]["frame_end"]) >= q["start"]),
            None,
        )
        require(
            w["call"] == q["id"]
            and w["changes"] == sorted(different)
            and w["published_changes"] == sorted(visible)
            and w["first"] == min(candidates, default=None)
            and w["first_real"] == min(eligible, default=None)
            and w["first_after"] == first_after
            and w["gap"] is (bool(different) and not visible),
            "different qualified changes or first endpoints",
        )
    require(gaps == cost["unpublished"], "different check gap count")


def page_events(data):
    """Use the final event log and list increments as a second index into the dispatch record."""
    groups = defaultdict(list)
    state = data["page"][-1]["state"]
    appends = []
    edits = Counter()
    for event in data["page"]:
        k, name = event["action"], event["kind"]
        if k is None:
            continue
        groups[k].append(event)
        if name == "append":
            appends.append(k)
            pos = event["ordinal"]
            require(
                pos == len(appends) - 1
                and all(
                    state["log"][pos][field] == val
                    for field, val in event["record"].items()
                ),
                "wrong final event",
            )
        if name == "increment":
            item = event["effect"]
            require(
                event["index"] == edits[item]
                and event["value"] == state[item][edits[item]],
                "different physical effect assignment",
            )
            edits[item] += 1
    require(
        len(appends) == len(state["log"]) == len(set(appends)) == len(data["trusted"])
        and edits["saves"] == len(state["saves"])
        and edits["opens"] == len(state["opens"]),
        "incomplete physical assignment",
    )
    return groups, state["log"]


def returned_calls(findings, calls, guards, journal, windows):
    """Attribute each returned observation by the original use permission and raw source."""
    t = findings.clocks
    checks = []
    for q in calls:
        k = q["id"]
        permissions = [
            g["permission"] for g in guards if g["point"] == "return" and g["call"] == k
        ]
        use, effective, strict, stamp = "aborted", False, False, None
        if "read" in q:
            raw = journal["reads"][q["read"]]
            require(
                (raw["seq"], raw["source"], tick(raw["end"]))
                == (q["frame"], q["source"], q["exit"]),
                "different raw observation",
            )
            stamp = journal["origin_ns"] + tick(raw["end"])
            if uniquely(permissions)["reasons"]:
                use = "discard" if q["purpose"] in ("initial", "reread") else "cleanup"
            else:
                use = "available"
                effective = findings.valid(q["classified"])
                strict = effective and raw["source"] == raw["seq"]
        else:
            require(
                not permissions and q["error"] in ("CancelledError", "TimeoutError"),
                "permission for missing observation",
            )
        window = windows[k]
        require(
            q["disposition"] == window["use"] == use
            and window["valid"] is effective
            and window["strict"] is strict
            and window["effective"] == (q["exit"] if effective else None)
            and window["effective_source"] == (q["source"] if effective else None),
            "different observation use",
        )
        if q["purpose"] == "initial" and effective:
            t["read"] = stamp
        if q["purpose"] == "verify":
            checks.append(
                {
                    "call": k,
                    "action": q["action"],
                    "check": q["check"],
                    "raw_return": stamp,
                    "valid": effective,
                    "strict": strict,
                    "use": use,
                }
            )
    return checks


def physical_checks(k, action, calls, effects, receipts, events, clock, times):
    """Join physical evaluations to the recorded suffix, allowing exactly one drain or abort."""
    checks = action["checks"]
    pending = action.get("comparison_timeout")
    timed = action.get("timed_out", False)
    interrupted = action.get("interrupted", False)
    cursor = 0
    ended = False
    previous = action.get("draft_seq", action["seq"])
    ordered = [q for q in calls if q["action"] == k and q["purpose"] == "verify"]
    require(
        type(timed) is type(interrupted) is bool
        and (not ordered) == interrupted
        and len(ordered) == len(checks) + int(timed)
        and (not timed or len(events["timeout"]) == 1)
        and (pending is None or timed and action["kind"] == "save"),
        "different verification suffix",
    )
    after = tick(action["sent"])
    earliest = after
    for n, q in enumerate(ordered):
        require(
            not ended
            and n == q["check"]
            and previous == q["minimum"]
            and q["after"] == after
            and earliest <= q["start"] <= q["exit"],
            "different check order or boundary",
        )
        if "read" not in q:
            require(
                timed
                and pending is None
                and n == len(checks)
                and q["disposition"] == "aborted"
                and q["error"] in ("TimeoutError", "CancelledError")
                and clock(0) + q["exit"]
                <= uniquely(events["timeout"])["at"]
                <= times["handled"],
                "missing check without timeout",
            )
            ended = True
            continue
        effect_id, effect = next(effects)
        require(
            q["disposition"] in ("available", "cleanup")
            and previous < q["source"] <= q["frame"]
            and clock(0) + q["exit"]
            <= q["classified"]
            <= clock(effect["start"])
            <= clock(effect["end"])
            <= times["handled"]
            and effect["verdict"] in ("accept", "wait", "retry"),
            "unbound physical check",
        )
        previous, end = q["frame"], clock(effect["end"])
        result = effect["verdict"]
        receipt = None
        if action["kind"] == "save" and result == "accept":
            receipt_id, receipt = next(receipts)
            times["comparison_start"] = clock(receipt["start"])
            times["comparison_end"] = clock(receipt["end"])
            require(
                end
                <= times["comparison_start"]
                <= times["comparison_end"]
                <= times["handled"]
                and type(receipt["mismatch"]) is float
                and 0 <= receipt["mismatch"] <= 1,
                "different comparison owner",
            )
            end = times["comparison_end"]
            if receipt["mismatch"] >= 0.5:
                result = "retry"
        if n == len(checks):
            require(
                timed
                and receipt is not None
                and pending is not None
                and set(pending) == {"call", "check", "effect", "receipt", "drained"}
                and (q["id"], n, effect_id, receipt_id)
                == tuple(
                    pending[field] for field in ("call", "check", "effect", "receipt")
                )
                and end
                <= clock(pending["drained"])
                <= uniquely(events["timeout"])["at"]
                <= times["handled"],
                "unexplained evaluation without verdict",
            )
            times["comparison_drained"] = clock(pending["drained"])
            ended = True
        else:
            check = checks[n]
            require(
                (check["seq"], check["raw"], check["verdict"])
                == (previous, effect["raw"], result)
                and end <= clock(check["at"]) <= times["handled"]
                and ("mismatch" in check) == (receipt is not None)
                and check.get("mismatch") == (receipt["mismatch"] if receipt else None),
                "different action verdict or comparison",
            )
            cursor += 1
            earliest = tick(check["at"])
            ended = result != "wait"
    require(
        cursor == len(checks)
        and (pending is not None) == ("comparison_drained" in times)
        and (ended if ordered else action.get("interrupted") is True),
        "missing action termination",
    )


def ownership(i, events, times, intervals, row):
    """Writer acquisition and blocking are independent of when the sender is notified."""
    start, end = (
        uniquely(e for e in events[None][phase] if e["slot"] == i // 2)
        for phase in ("setup_start", "setup_end")
    )
    times.update(setup_start=start["at"], setup_end=end["at"], setup_ack=end["ack"])
    since = times["register_end"]
    if "work" in times:
        stop = times["work"]
    else:
        no_start = uniquely(events[i]["setup_failed"] + events[i]["unstarted"])
        times["blocked"] = no_start.get("checked")
        stop = max(since, min(times["until"], no_start["at"]))
    times["wait_end"] = stop
    blocks = [
        [j, max(0, min(right, stop) - max(left, since))]
        for j, left, right in intervals
        if left < stop and right > since
    ]
    require(
        row["setup"] == end["failure"]
        and row["writer_wait"] == stop - since
        and row["settle_blocks"] == blocks,
        "different writer wait or settle attribution",
    )
    if "work" in times:
        intervals.append((i, times["settle_start"], times["settle_end"]))


def verify_rows(data, evidence, rows, observations):
    j = data["journal"]
    origin = j["origin_ns"]

    def clock(ms):
        return origin + tick(ms)

    events = defaultdict(lambda: defaultdict(list))
    for item in data["events"]:
        events[item["request"]][item["kind"]].append(item)
    actual = [d for d in data["deliveries"] if d["item"]["kind"] == "request"]
    groups, log = page_events(data)
    entries = {e["entry_seq"]: e for e in data["entries"]}
    workers = {m["seq"]: m for m in evidence["models"]["reader"]}
    delta = iter(evidence["models"]["delta"])
    for n in range(3):
        command, model = j["commands"][n], next(delta)
        require(
            command["purpose"] == "init"
            and command["event"] == n + 1
            and command["logits"] == model["logits"]
            and clock(command["start"])
            <= model["start"]
            <= model["end"]
            <= clock(command["end"]),
            "unmatched initialization",
        )
    receipts = enumerate(j["receipts"])
    effects = enumerate(j["effects"])
    gate_calls = iter(evidence["models"]["gate"])
    intervals = []
    change = veto = None
    require(len(rows) == len(actual) == 20, "incomplete request table")
    for i, row in enumerate(rows):
        t = row["times"]
        version = 4 + i + i // 2
        request = j["requests"][version - 1]
        entry = actual[i]
        start = entry["inserted"]
        close = data["t0"] + (1000 * (i // 2) + 960) * SCALE
        expiry = origin + tick(request["invalidated_at"])
        last = min(expiry, close, actual[i + 1]["inserted"] if not i % 2 else close)
        expected = {
            "arrival": start,
            "d": entry["item"]["due"],
            "wake": entry["wake"],
            "notify": entry["notified"],
            "notify_end": entry["notify_end"],
            "register_start": uniquely(events[i]["registered"])["start"],
            "actual_until": actual[i + 1]["inserted"] if not i % 2 else close,
            "until": last,
            "invalidated": expiry,
            "close": close,
            "planned_until": actual[i + 1]["item"]["due"] if i % 2 == 0 else close,
            "submit": origin + tick(request["submitted_at"]),
            "registered": origin + tick(request["registered_at"]),
            "receive": uniquely(events[i]["received"])["at"],
            "register_end": uniquely(events[i]["registered"])["at"],
        }
        findings = Findings(expected)
        for name, phase in (
            ("work", "acquire"),
            ("release", "release"),
            ("handled", "handled"),
            ("settle_start", "settle_start"),
            ("settle_end", "settle_end"),
        ):
            if events[i][phase]:
                expected[name] = uniquely(events[i][phase])["at"]
        ownership(i, events, expected, intervals, row)
        calls = [c for c in data["calls"] if c["version"] == version]
        guards = events[i]["guard"]
        checks = returned_calls(findings, calls, guards, j, observations["windows"])
        if calls:
            initial = calls[0]
            expected["read_entry"] = origin + initial["start"]
            w = observations["windows"][initial["id"]]
            if w["first"] is not None:
                expected["first_capture"] = evidence["captures"][w["first"] - 1][
                    "end_ns"
                ]
            if w["first_real"] is not None:
                source = uniquely(
                    o for o in j["readings"] if o["seq"] == w["first_real"]
                )
                expected["first_signal"] = origin + tick(source["published_at"])
        commands = [
            c
            for c in j["commands"]
            if c["version"] == version and c["purpose"] != "receipt"
        ]
        if commands:
            expected["proposal"] = origin + tick(commands[0]["end"])
        queries = [q for q in j["queries"] if q["version"] == version]
        if queries:
            query = uniquely(queries)
            if "ready" in query:
                expected["ready"] = origin + tick(query["ready"])
            expected["query_end"] = origin + tick(query["end"])
        for e in events[i]["worker_guard"] + guards:
            permit = e.get("permission", e)
            if not permit["reasons"]:
                continue
            when = permit.get("at") if e["kind"] == "guard" else e["checked"]
            expected.setdefault("first_denial", when)
            if e.get("point") not in {"reuse", "handoff"}:
                expected.setdefault("blocked", when)
        if events[i]["setup_failed"]:
            require(not calls and not commands, "use after failed setup")
        actions = [
            (k, a) for k, a in enumerate(j["actions"]) if a["version"] == version
        ]
        raw = findings.uses(guards, j["actions"], clock, entries, workers, delta)
        kept = [p for p in raw if p["retained"]]
        prefix = [p["event"] for p in kept]
        proposals = [p["proposal"] for p in kept]
        complete = prefix == list(entry["item"]["value"]["commands"])
        goal = 12 if row["operation"] == "save" else ord(row["target"]) - 65
        triggers = [
            entries[g["entry_seq"]]
            for g in guards
            if g["point"] == "handoff"
            and not g["permission"]["reasons"]
            and not entries[g["entry_seq"]]["handoff"]["blocked"]
        ]
        require(
            row["request"] == i == entry["item"]["value"]["request"]
            and row["version"] == version
            and row["actions"] == [k for k, _ in actions]
            and row["calls"] == [q["id"] for q in calls]
            and row["checks"] == checks
            and row["command_prefix"] == prefix == [c["event"] for c in commands]
            and row["prefix_complete"] is complete
            and row["proposals"] == proposals == [c["proposal"] for c in commands]
            and row["raw_proposals"] == raw
            and row["wrong_proposals"] == sum(p["proposal"] != goal for p in raw)
            and row["eligible"] == len(triggers)
            and row["forced"] == sum(e["forced"] for e in triggers),
            "different version owner, proposal, observation or treatment",
        )
        facts = []
        for k, a in actions:
            f = findings.effect(k, a, groups[k], log, data["trusted"], row["target"])
            facts.append(f)
            for phase in ("issue", "sent"):
                expected.setdefault(phase, clock(a[phase]))
                if a["kind"] == "open":
                    expected.setdefault("open_" + phase, clock(a[phase]))
            if f["applied"] is not None:
                expected.setdefault("first_apply", f["applied"])
                expected["apply"] = f["applied"]
            if f["mutation"] is not None:
                expected.setdefault("mutation", f["mutation"])
            physical_checks(k, a, calls, effects, receipts, events[i], clock, expected)
            if a["checks"] and a["checks"][-1]["verdict"] == "accept":
                at = clock(a["checks"][-1]["at"])
                expected.setdefault("first_accept_raw", at)
                if a["kind"] != "page":
                    expected["accept_raw"] = at
                    if findings.valid(at):
                        expected["accept"] = at
        require(
            facts == row["effects"],
            "different input, trusted delivery or application facts",
        )
        delivery = None
        txs = [
            tx
            for tx in j["transactions"]
            if tx["version"] == version and tx["delivery"]
        ]
        if txs:
            require(
                "comparison_drained" not in expected,
                "unrecorded check reached consumption",
            )
            delivery = uniquely(txs)["delivery"]
            expected["consumer_start"] = origin + tick(delivery["start"])
            expected["consumer_end"] = origin + tick(delivery["end"])
            for n, event in enumerate(events[i]["validation"]):
                expected[("validation", "revalidation")[n]] = origin + tick(
                    event["journal_at"]
                )
            if "gate_logits" in delivery:
                gate = next(gate_calls)
                expected["gate_start"], expected["gate_end"] = (
                    gate["start"],
                    gate["end"],
                )
            if "candidate_logits" in delivery:
                candidate = next(delta)
                expected["candidate_ready"] = origin + tick(delivery["computed"])
                expected["candidate_end"] = origin + tick(delivery["worker_end"])
                require(
                    candidate["logits"] == delivery["candidate_logits"]
                    and candidate["input"][12:] == [0, 1, 0, 0, 0, 0, 0]
                    and expected["gate_end"]
                    <= candidate["start"]
                    <= candidate["end"]
                    <= expected["candidate_ready"],
                    "different candidate admission",
                )
            if delivery["result"] == "committed":
                expected["commit"] = uniquely(
                    e for e in events[i]["guard"] if e["point"] == "commit"
                )["permission"]["finished"]
        code, target = row["code"], row["target"]
        if row["operation"] == "save":
            endpoint, flags = findings.save(i, target, actions, facts, complete, checks)
        else:
            endpoint, flags = findings.navigate(
                code, target, actions, facts, proposals, checks
            )
        status = findings.conclude(code, events[i], facts, flags, endpoint, veto)
        findings.compare(row["harm"])
        require(
            row.get("revision") == change
            and row.get("group_veto") is veto
            and row.get("consumer") == (delivery["result"] if delivery else None)
            and row.get("committed") is (("commit" in expected) if delivery else None)
            and all(
                row.get(k) is flags.get(k)
                for k in ("apply_return_late", "actual_page_change", "in_flight")
            )
            and status == row["status"]
            and int(status == "correct") == row["Y"]
            and row["side_effects_known"] is (status != "unknown"),
            "different cancellation, harm, replacement or completion",
        )
        if i % 2:
            change = veto = None
        else:
            change, veto = findings.replacement(
                i,
                code,
                actual[i + 1]["inserted"],
                actions,
                facts,
                flags,
                proposals,
                events[i],
                delivery,
                clock,
            )
        require(t.keys() == expected.keys(), "different raw clock membership")
        for field, stamp in expected.items():
            require(
                type(t[field]) is type(stamp) and t[field] == stamp,
                "different raw clock: " + field,
            )
    require(
        all(
            next(stream, None) is None
            for stream in (receipts, gate_calls, effects, delta)
        ),
        "unused model invocation",
    )
    return len(rows)


def check(data, evidence, receipt, rows, observations, numeric):
    exposures(data, evidence, observations, receipt, numeric)
    return {
        "probes": routes(data, evidence, observations),
        "requests": verify_rows(data, evidence, rows, observations),
        "checks": observations["cost"]["checks"],
        "method": "decimal_event_sweep",
    }
