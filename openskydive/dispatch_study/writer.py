"""Separate loop receipt, exclusive waiting and earlier owners' observed intervals."""

from .clocks import number, one, ordered, phase, require


def authority(session):
    """Walk event order for registration and locked latest position for insertion ties."""
    rows, versions = session["rows"], session["versions"]
    arrivals = [number(row["times"]["arrival"]) for row in rows]
    ordered(*arrivals)
    owned = [[] for _ in rows]
    current, last = 3, session["journal_offset"]
    for n, e in enumerate(session["events"]):
        ordered(last, e["at"])
        last = e["at"]
        require(number(e["id"]) == n, "event sequence")
        i = e["request"]
        if e["kind"] == "registered":
            current += 1
            require(number(e["version"]) == current, "registration order")
        if i is None:
            require(e["kind"] not in ("guard", "worker_guard"), "orphan guard")
            continue
        require(0 <= number(i) < len(rows), "event owner")
        owned[i].append(e)
        row = rows[i]
        t = row["times"]
        if e["kind"] == "worker_guard":
            p = e
            start = end = e["checked"]
            version = e["current"]
            require(e["version"] == row["version"], "worker identity")
        elif e["kind"] == "guard":
            p = e["permission"]
            start, end, version = p["at"], p["finished"], p["version"]
            ordered(t["work"], start, end, e["at"], t["handled"])
            require(
                p["request"] == i
                and p["owner"] == row["version"]
                and p["close"] == t["close"]
                and p["stopped"] is False,
                "unbound permission",
            )
        else:
            continue
        latest = number(p["latest"])
        ordered(start, end, e["at"])
        require(
            number(version) == current
            and i <= latest < len(rows)
            and arrivals[latest] <= start
            and (latest + 1 == len(rows) or end <= arrivals[latest + 1]),
            "unobserved insertion or version",
        )
        reasons = []
        if latest != i:
            reasons.append("superseded")
        if current != row["version"]:
            reasons.append("obsolete")
        if start + 1 >= t["close"]:
            reasons.append("closed")
        require(p["reasons"] == reasons, "guard result")
    require(current == len(versions), "incomplete registration stream")
    for i, row in enumerate(rows):
        t = row["times"]
        v = number(row["version"])
        require(3 < v < len(versions), "external version")
        record, subsequent = versions[v - 1], versions[v]
        next_time = rows[i + 1]["times"] if i % 2 == 0 else None
        actual = next_time["arrival"] if next_time else t["close"]
        planned = next_time["d"] if next_time else t["close"]
        require(
            record["version"] == v
            and record["purpose"] == "external"
            and record["submitted_at"] == t["submit"]
            and record["registered_at"] == t["registered"]
            and record["invalidated_at"]
            == subsequent["submitted_at"]
            == t["invalidated"]
            and (next_time is None or t["invalidated"] == next_time["submit"])
            and t["close"] == row["close"]
            and t["actual_until"] == actual
            and t["planned_until"] == planned
            and t["until"] == min(actual, t["invalidated"], t["close"]),
            "different authority limits",
        )
        receipt, registration = owned[i][:2]
        serial = number(receipt["serial"])
        require(0 <= serial < len(session["releases"]), "sender serial")
        sender = session["releases"][serial]
        require(
            sender["kind"] == "request"
            and sender["serial"] == registration["serial"] == serial
            and sender["slot"] == receipt["slot"] == registration["slot"] == i // 2
            and sender["due"] == t["d"] == row["due"]
            and sender["inserted"] == t["arrival"]
            and sender["notified"] == t["notify"]
            and sender["notify_end"] == t["notify_end"]
            and sender["wake"] == t["wake"]
            and receipt["kind"] == "received"
            and receipt["at"] == t["receive"]
            and registration["kind"] == "registered"
            and registration["version"] == v
            and registration["start"] == t["register_start"]
            and registration["at"] == t["register_end"],
            "sender or receipt identity",
        )
        gates = [e for e in owned[i] if e["kind"] == "worker_guard"]
        outcome = one(
            (
                e
                for e in owned[i]
                if e["kind"] in ("acquire", "unstarted", "setup_failed")
            ),
            "ambiguous writer outcome",
        )
        if outcome["kind"] == "setup_failed":
            require(not gates, "worker gate after failed setup")
        else:
            gate = one(gates, "missing worker guard")
            ordered(t["register_end"], gate["checked"], gate["at"], outcome["at"])
            require(
                registration["id"] < gate["id"] < outcome["id"]
                and bool(gate["reasons"]) == (outcome["kind"] == "unstarted")
                and (
                    not gate["reasons"]
                    or gate["reasons"] == outcome["reasons"]
                    and gate["checked"] == outcome["checked"]
                ),
                "writer gate result",
            )
    return owned


def grants(t, events):
    """A vision-only denial cannot establish the first blocked policy use."""
    denials, exchanges = [], []
    for e in events:
        if e["kind"] not in ("guard", "worker_guard"):
            continue
        p = e.get("permission", e)
        point = e.get("point", "worker_guard")
        if p["reasons"]:
            denials.append(
                {
                    "id": e["id"],
                    "point": point,
                    "at": p["at"] if "permission" in e else e["checked"],
                    "latest": p["latest"],
                    "reasons": p["reasons"],
                }
            )
        elif point in ("command_state", "commit"):
            exchanges.append(
                {
                    "id": e["id"],
                    "point": point,
                    "action": e.get("action"),
                    "call": e.get("call"),
                    "command": e.get("command"),
                    "start": p["at"],
                    "end": p["finished"],
                    "phases": [phase(t, p[k]) for k in ("at", "finished")],
                }
            )
    stops = [e for e in denials if e["point"] not in ("reuse", "handoff")]
    commits = [e["end"] for e in exchanges if e["point"] == "commit"]
    require(
        t.get("first_denial") == (denials[0]["at"] if denials else None)
        and t.get("blocked") == (stops[0]["at"] if stops else None)
        and commits == ([t["commit"]] if "commit" in t else []),
        "denial or exchange timing",
    )
    return {"denials": denials, "exchanges": exchanges}


def partition(left, right, previous):
    """Partition once even if several writers finish while this request waits."""
    ordered(left, right)
    pieces = []
    totals = dict.fromkeys(("processing", "drain", "handoff", "other"), 0)
    cursor = left

    def add(owner, phase_name, end):
        nonlocal cursor
        if cursor < end:
            pieces.append([owner, phase_name, cursor, end])
            totals[phase_name] += end - cursor
            cursor = end

    last = None
    blocks = []
    for row in previous:
        t = row["times"]
        if "work" not in t:
            require("release" not in t, "release without acquisition")
            continue
        begin, end = t["work"], t["release"]
        a, b = t["settle_start"], t["settle_end"]
        ordered(begin, t["handled"], a, b, end)
        if last is not None:
            ordered(last, begin)
        last = end
        i = row["request"]
        if a < right and b > left:
            # Preserve zero-length entries exactly as the original ledger did.
            blocks.append([i, max(0, min(right, b) - max(left, a))])
        if begin >= right or end <= left:
            continue
        add(None, "other", begin)
        for kind, stop in (
            ("processing", t["handled"]),
            ("handoff", a),
            ("drain", b),
            ("handoff", end),
        ):
            add(i, kind, min(stop, right))
    add(None, "other", right)
    require(
        sum(totals.values()) == right - left
        and totals["drain"] == sum(length for _, length in blocks),
        "overlap partition",
    )
    return {"parts": totals, "pieces": pieces, "settle_blocks": blocks}


def writer(row, events, previous):
    t = row["times"]
    out = one(
        (e for e in events if e["kind"] in ("acquire", "unstarted", "setup_failed")),
        "writer outcome",
    )
    begin = t["register_end"]
    ordered(begin, out["at"])
    if out["kind"] == "acquire":
        stop = t["work"]
        require(stop == out["at"] and out["version"] == row["version"], "writer grant")
        for name in ("handled", "settle_start", "settle_end", "release"):
            stamps = [e["at"] for e in events if e["kind"] == name]
            require(stamps == [t[name]], "writer release trace")
        ordered(stop, t["handled"], t["settle_start"], t["settle_end"], t["release"])
    else:
        require("work" not in t and "release" not in t, "writer without permission")
        stop = max(begin, min(t["until"], out["at"]))
    require(
        all(r["times"].get("release", out["at"]) <= out["at"] for r in previous),
        "overlapping writer",
    )
    wait = partition(begin, stop, previous)
    require(
        stop == t["wait_end"]
        and stop - begin == number(row["writer_wait"])
        and wait["settle_blocks"] == row["settle_blocks"],
        "writer wait or drain disagreement",
    )
    return {
        "outcome": out["kind"],
        "out_at": out["at"],
        "wait_end": stop,
        "wait": stop - begin,
        "after_wait": out["at"] - stop,
        "before": partition(t["arrival"], begin, previous),
        **wait,
    }


def at_cutoff(segments, cutoff):
    """Use the same (left, right] threshold convention as the latency partition."""
    match = [p for p in segments["pieces"] if p[2] < cutoff <= p[3]]
    require(len(match) <= 1, "ambiguous owner")
    return match[0][:2] if match else None
