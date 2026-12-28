"""Recover bounded observations independently from a failed, unscorable session."""

from collections import Counter, defaultdict
from dataclasses import asdict

from .disclosure import (
    EVENTS,
    TERMINAL_TAGS,
    USE_TAGS,
    WINDOW,
    harm_records,
    partial_page,
    partial_use,
)
from .paired import missing
from .plan import anchored, plan, schedule
from .store import stable
from .timeline import harm, ordered


def records(obj, name):
    values = obj.get(name) if type(obj) is dict else None
    return values if type(values) is list else []


def counter(n):
    return type(n) is int and 0 <= n < 100_000


def consistent_arming(data, anchor):
    armed = [
        e.get("t0")
        for e in records(data, "events")
        if type(e) is dict and e.get("kind") == "armed"
    ]
    return not armed or (
        len(armed) == 1
        and type(armed[0]) is int
        and armed[0] > 0
        and (anchor is None or armed[0] == anchor)
    )


def host_origin(data):
    """Arming can contradict the saved origin, never replace it."""
    t0 = data.get("t0")
    if type(t0) is not int or t0 <= 0 or data.get("ready") is False:
        return None
    return t0 if consistent_arming(data, t0) else None


def unique(values):
    """Do not pick a winner between competing owners, even across requests."""
    counts = Counter(
        e["id"] for e in values if type(e) is dict and counter(e.get("id"))
    )
    return sorted(
        (
            e
            for e in values
            if type(e) is dict and counter(e.get("id")) and counts[e["id"]] == 1
        ),
        key=lambda e: e["id"],
    )


def mailbox(data, assigned):
    """Only an intact prefix of the sender's 41 messages supports a not-arrived tail."""
    by_request = defaultdict(list)
    deliveries = records(data, "deliveries")
    intact = type(data.get("deliveries")) is list and len(deliveries) <= 41
    origin = anchor = host_origin(data)
    if anchor is None:
        # The first release can prove intervals. It never restores a host origin.
        intact &= data.get("t0") is None
        first = deliveries[0] if deliveries else None
        setup = first.get("item") if type(first) is dict else None
        if (
            type(setup) is dict
            and setup.get("kind") == "setup"
            and first.get("serial") == 0
            and type(first["serial"]) is int
            and type(setup.get("due")) is int
            and setup["due"] > 0
        ):
            anchor = setup["due"]
    intact &= consistent_arming(data, anchor)
    head = assigned[0]
    agenda, _ = schedule(
        plan(), (head.pair, head.wave, head.layout, head.arm, head.position)
    )
    expected = [stable(asdict(m)) for m in anchored(agenda, anchor or 0)]
    occurrences = Counter(
        d["serial"] for d in deliveries if type(d) is dict and counter(d.get("serial"))
    )
    accepted, notifications = {}, {}
    for pos, d in enumerate(deliveries):
        item = d.get("item") if type(d) is dict else None
        if type(item) is not dict:
            intact = False
            continue
        if item.get("kind") == "request":
            v = item.get("value")
            i = v.get("request") if type(v) is dict else None
            if counter(i) and i < 20:
                by_request[i].append(d)
        serial, stamp = d.get("serial"), d.get("inserted")
        # A hole in the list need not erase an independently identified later
        # insertion. Require the original serial, complete message and its clock.
        valid = (
            anchor is not None
            and counter(serial)
            and serial < len(expected)
            and occurrences[serial] == 1
            and stable(item) == expected[serial]
            and ordered(item["due"], d.get("wake"), stamp)
            and stamp <= anchor + WINDOW
        )
        if valid:
            accepted[serial] = stamp
            if ordered(stamp, d.get("notified"), d.get("notify_end"), anchor + WINDOW):
                notifications[serial] = (d["wake"], d["notify_end"])
            else:
                intact = False
        if not valid or serial != pos:
            intact = False
    clocks = {}
    for serial, stamp in accepted.items():
        if serial in notifications and any(
            (other < serial and end > notifications[serial][0])
            or (other > serial and start < notifications[serial][1])
            for other, (start, end) in notifications.items()
        ):
            intact = False
            continue
        if any(
            (other < serial and at > stamp) or (other > serial and at < stamp)
            for other, at in accepted.items()
        ):
            intact = False
            continue
        value = agenda[serial].value
        if agenda[serial].kind == "request" and len(by_request[value.request]) == 1:
            clocks[value.request] = stamp
    proof = {}
    if intact:
        # The first setup can establish intervals even if the journal lost T0.
        # In that case no request gains a host arrival from the relative data.
        proof = {
            "anchored": origin is not None,
            "releases": [
                {
                    "serial": d["serial"],
                    "slot": d["item"]["slot"],
                    "kind": d["item"]["kind"],
                    "due": d["item"]["due"] - anchor,
                    **{
                        k: d[k] - anchor
                        for k in ("wake", "inserted", "notified", "notify_end")
                    },
                }
                for d in deliveries
            ],
        }
    return (
        by_request,
        proof,
        clocks,
        [m.value.commands for m in agenda if m.kind == "request"],
    )


def observed(e, t0):
    """Time damage can remove timestamps without erasing an identifiable mutation."""
    try:
        item = partial_page(e, None, unbound=True)
    except (ValueError, TypeError, KeyError):
        return None
    fields = ("at", "start", "end") if item["kind"] == "input" else ("before", "at")
    stamps = {k: e[k] for k in fields if k in e}
    if (
        t0 is not None
        and len(stamps) == len(fields)
        and ordered(t0 - WINDOW, *stamps.values(), t0 + WINDOW)
    ):
        item.update(stamps)
    return item


def contradicts(data, messages):
    """Even a discarded or duplicate fact can contradict a claim of non-arrival."""
    versions = {4 + i + i // 2 for i in messages}
    count = len(records(data, "deliveries"))
    if data.get("complete") is True and count != 41:
        return True
    # A close is also a registration. Its sender record follows both requests.
    registered = (
        versions
        | {1, 2, 3}
        | {6 + 3 * slot for slot in range(10) if 4 * slot + 3 < count}
    )
    journal = data.get("journal")
    if journal is not None and type(journal) is not dict:
        return True
    if any(
        obj
        and key in obj
        and type(obj[key]) is not list
        and not (key == "page" and obj[key] is None and data.get("ready") is False)
        for obj, names in (
            (data, ("events", "calls", "page", "deliveries")),
            (
                journal,
                (
                    "requests",
                    "commands",
                    "actions",
                    "queries",
                    "transactions",
                    "attempts",
                    "boundaries",
                    "demands",
                    "readings",
                ),
            ),
        )
        for key in names
    ):
        return True
    for n, e in enumerate(records(journal, "requests"), 1):
        if (
            type(e) is not dict
            or not counter(e.get("version"))
            or e["version"] != n
            or n not in registered
            or (e.get("invalidated_at") is not None and n + 1 not in registered)
        ):
            return True
        if n <= 3:
            if e.get("purpose") != "init":
                return True
        elif n % 3:
            if n not in versions or e.get("purpose") != "external":
                return True
        elif e.get("purpose") != "slot_close" or n - 1 not in versions:
            return True
    for stream in ("commands", "actions", "transactions", "queries", "boundaries"):
        for e in records(journal, stream):
            if type(e) is not dict or not counter(e.get("version")):
                return True
            if e["version"] not in versions and not (
                stream == "commands" and 1 <= e["version"] <= 3
            ):
                return True
    for e in records(journal, "attempts"):
        if (
            type(e) is not dict
            or not counter(e.get("owner"))
            or e["owner"] not in versions
            or not counter(e.get("current"))
            or e["current"] not in registered
            or e["current"] < e["owner"]
        ):
            return True
    for signal in records(journal, "demands"):
        if (
            type(signal) not in (list, tuple)
            or len(signal) != 3
            or not counter(signal[1])
            or signal[1] not in registered
        ):
            return True
    for e in records(journal, "readings"):
        if (
            type(e) is not dict
            or not counter(e.get("version_at_entry"))
            or (e["version_at_entry"] and e["version_at_entry"] not in registered)
        ):
            return True
    prior_control = prior_event = -1
    for stream in ("events", "calls"):
        for e in records(data, stream):
            if type(e) is not dict:
                return True
            owner = e.get("request")
            if owner is not None and (not counter(owner) or owner not in messages):
                return True
            if (
                stream == "calls"
                and owner is None
                and (
                    e.get("purpose") != "init"
                    or not counter(e.get("id"))
                    or e["id"] >= 3
                    or e.get("version") != e["id"] + 1
                )
            ):
                return True
            if stream == "events":
                kind = e.get("kind")
                if type(kind) is not str or kind not in EVENTS:
                    return True
                if owner is None and kind not in (
                    "init_start",
                    "init_end",
                    "armed",
                    "received",
                    "registered",
                    "setup_start",
                    "setup_end",
                    "finished",
                    "encode_error",
                ):
                    return True
                if kind in ("setup_start", "setup_end") and (
                    not counter(e.get("slot")) or 4 * e["slot"] >= count
                ):
                    return True
                if kind == "finished" and count != 41:
                    return True
            if "version" in e:
                v = e["version"]
                if (
                    not counter(v)
                    or v not in registered
                    or (owner is not None and v != 4 + owner + owner // 2)
                    or (stream == "calls" and owner is None and v > 3)
                ):
                    return True
            if stream == "events" and e.get("kind") in ("worker_guard", "guard"):
                gate = e if e["kind"] == "worker_guard" else e.get("permission")
                if type(gate) is not dict:
                    return True
                latest = gate.get("latest")
                if (
                    not counter(latest)
                    or latest not in messages
                    or not counter(owner)
                    or latest < owner
                ):
                    return True
                if e["kind"] == "guard" and (
                    not counter(gate.get("request")) or gate["request"] != owner
                ):
                    return True
                live_version = "current" if e["kind"] == "worker_guard" else "version"
                if (
                    not counter(gate.get(live_version))
                    or gate[live_version] not in registered
                    or gate[live_version] < 4 + owner + owner // 2
                    or gate[live_version] > 4 + latest + latest // 2 + latest % 2
                ):
                    return True
                if e["kind"] == "guard" and (
                    not counter(gate.get("owner"))
                    or gate["owner"] != 4 + owner + owner // 2
                ):
                    return True
                if e["kind"] == "worker_guard" and "version" not in e:
                    return True
            if stream == "events" and e.get("kind") in ("received", "registered"):
                serial = e.get("serial")
                if not counter(serial) or not counter(e.get("id")):
                    return True
                # The receiver is synchronous. A gap can be harmless, but a
                # duplicated or reversed receive/submit contradicts the prefix.
                order = 2 * serial + int(e["kind"] == "registered")
                if order <= prior_control or e["id"] <= prior_event:
                    return True
                prior_control, prior_event = order, e["id"]
                if e["kind"] == "registered" and "version" not in e:
                    return True
                if owner is None and (
                    serial % 4 not in (0, 3)
                    or (
                        e["kind"] == "registered"
                        and (
                            serial % 4 != 3 or e.get("version") != 6 + 3 * (serial // 4)
                        )
                    )
                ):
                    return True
                if (
                    serial >= count
                    or not counter(e.get("slot"))
                    or serial // 4 != e["slot"]
                    or (
                        owner is not None and serial != 4 * (owner // 2) + 1 + owner % 2
                    )
                ):
                    return True
    slots = {i // 2 for i in messages}
    for e in records(data, "page"):
        if type(e) is not dict or (
            e.get("kind") in ("input", "increment")
            and (not counter(e.get("slot")) or e["slot"] not in slots)
        ):
            return True
    return False


def registration(owned, request):
    """A registration binds an external version to one sender serial in its slot."""
    records = [e for e in owned if e["kind"] == "registered"]
    if len(records) != 1:
        return None
    item = records[0]
    slot, position = divmod(request, 2)
    fields = {
        "slot": slot,
        "serial": 4 * slot + 1 + position,
        "version": 4 + 3 * slot + position,
    }
    if not all(counter(item.get(k)) and item[k] == v for k, v in fields.items()):
        return None
    return {"id": item["id"], **fields}


def dispatches(events, tasks):
    """Anchor a page ordinal in two ledger events. Journal list offsets are disposable."""
    starts, grants = defaultdict(list), defaultdict(list)
    for e in events:
        k = e.get("action")
        if not counter(k) or k >= 44:
            continue
        if e["kind"] == "dispatch_start":
            starts[k].append(e)
        if e["kind"] == "guard" and e.get("point") == "dispatch":
            p = e.get("permission")
            if type(p) is dict and p.get("reasons") == [] and p.get("stopped") is False:
                grants[k].append(e)
    links = []
    for k, records_at_start in starts.items():
        if len(records_at_start) != 1 or len(grants[k]) != 1:
            continue
        start, grant = records_at_start[0], grants[k][0]
        i, p = start["request"], grant["permission"]
        if i >= len(tasks):
            continue
        version = 4 + i + i // 2
        operation = grant.get("operation")
        kinds = ("save",) if tasks[i].operation == "save" else ("page", "open")
        budget = 1 if tasks[i].operation == "save" else 3
        ceiling = sum(1 if t.operation == "save" else 3 for t in tasks[: i + 1])
        if (
            operation not in kinds
            or k >= ceiling
            or not all(
                counter(p.get(field))
                for field in ("request", "owner", "version", "latest")
            )
            or not (i == grant["request"] == p["request"] == p["latest"])
            or not (p["owner"] == p["version"] == version)
            or grant["id"] >= start["id"]
        ):
            continue
        owned = [e for e in events if e["request"] == i]
        registered = registration(owned, i)
        acquired, handled = (
            [e for e in owned if e["kind"] == name] for name in ("acquire", "handled")
        )
        if registered is None or len(acquired) != 1 or len(handled) > 1:
            continue
        acquire = acquired[0]
        if not (
            registered["id"] < acquire["id"] < grant["id"]
            and all(
                counter(e.get("version")) and e["version"] == version
                for e in (acquire, *handled)
            )
        ):
            continue
        link = {
            "registered": registered["id"],
            "acquire": acquire["id"],
            "version": acquire["version"],
            "guard": grant["id"],
            "owner": p["owner"],
            "current": p["version"],
            "latest": p["latest"],
            "stopped": p["stopped"],
            "reasons": p["reasons"],
            "guard_request": p["request"],
            "guard_action": grant["action"],
            "operation": operation,
            "start": start["id"],
            "request": i,
            "action": k,
        }
        if handled:
            end = handled[0]
            if not (
                counter(end.get("first"))
                and counter(end.get("last"))
                and end["first"] <= k < end["last"] <= ceiling
                and end["last"] - end["first"] <= budget
                and start["id"] < end["id"]
            ):
                continue
            link.update(handled=end["id"], first=end["first"], last=end["last"])
        links.append(link)
    counts = Counter(e["request"] for e in links)

    def precedes(a, b):
        if a["action"] >= b["action"] or a["start"] >= b["guard"]:
            return False
        if a["request"] == b["request"]:
            return True
        return (
            a["request"] < b["request"]
            and a.get("handled", a["start"]) < b["acquire"]
            and a.get("last", a["action"] + 1) <= b.get("first", b["action"])
        )

    # Discard both sides of a reversal. A gap is allowed; it never renumbers later actions.
    return {
        a["action"]: a
        for a in links
        if counts[a["request"]] <= (1 if tasks[a["request"]].operation == "save" else 3)
        and all(a is b or precedes(a, b) or precedes(b, a) for b in links)
    }


def page_owners(pages, links):
    """Preserve unattributed safe observations outside every request's harm table."""
    candidates = []
    invoked = {}
    dependent = {}
    orders = defaultdict(list)
    ranks = {"click": 0, "Control+a": 0, "insert": 1, "Enter": 2}
    terminals = {
        e["action"]
        for e in pages
        if e["kind"] == "input"
        and e["input"] in ("click", "Enter")
        and (link := links.get(e["action"]))
        and (e["input"] == "Enter") == (link["operation"] == "save")
        and e["slot"] == link["request"] // 2
    }
    for e in pages:
        if e["kind"] == "increment":
            # The list index is global to the session. A second page event
            # with the same append index is not proof of a second effect.
            orders["append", e["effect"]].append((e["id"], e["index"]))
        link = links.get(e["action"])
        if not link or link["request"] // 2 != e["slot"]:
            continue
        saving = link["operation"] == "save"
        if e["kind"] == "input":
            if (e["input"] == "click") == saving:
                continue
            orders["input", e["action"]].append((e["id"], ranks[e["input"]]))
            if e["input"] in ("Enter", "click"):
                invoked[e["action"]] = e["id"]
        elif e["action"] in terminals and e["action"] not in invoked:
            # A damaged action field cannot move an earlier increment to a
            # later click, even when the operation and slot are identical.
            continue
        elif (e["effect"] == "saves") != saving:
            # A mismatched effect needs the actual invocation as a second
            # anchor. An isolated write cannot migrate to a later click.
            if e["action"] not in invoked:
                continue
            dependent[e["id"]] = invoked[e["action"]]
        candidates.append(e)
    # A single writer settles before the next dispatch. No surviving page ID
    # can go backwards in action order, even across two requests in one slot.
    eligible, first = set(), -1
    for e in candidates:
        if e["action"] >= first:
            eligible.add(e["id"])
        first = max(first, e["action"])
    last = 100_000
    for e in reversed(candidates):
        if e["action"] > last:
            eligible.discard(e["id"])
        last = min(last, e["action"])
    for series in orders.values():
        # Gaps in a damaged log are fine. Coalesced or reversed identities
        # invalidate both claims, without hiding subsequent independent facts.
        low, high = -1, 100_001
        for identity, rank in series:
            if rank <= low:
                eligible.discard(identity)
            low = max(low, rank)
        for identity, rank in reversed(series):
            if rank >= high:
                eligible.discard(identity)
            high = min(high, rank)
    return {
        e["id"]: links[e["action"]]["request"]
        for e in candidates
        if e["id"] in eligible and dependent.get(e["id"], e["id"]) in eligible
    }


def uses(owned, reads, task, commands, data, links):
    """Retain the guard behind each surviving non-page finding from a prior audit."""
    i = task.request
    version = 4 + i + i // 2
    registered = registration(owned, i)
    if registered is None:
        return {}
    turns = {"registered": registered["id"]}
    for stage in ("acquire", "handled"):
        matches = [e for e in owned if e["kind"] == stage]
        if not matches and stage == "handled":
            continue
        if (
            len(matches) != 1
            or not counter(matches[0].get("version"))
            or matches[0]["version"] != version
        ):
            return {}
        turns[stage] = matches[0]["id"]
    candidates = defaultdict(list)
    for guard in owned:
        if guard["kind"] != "guard" or not (
            turns["registered"]
            < turns["acquire"]
            < guard["id"]
            < turns.get("handled", 100_000)
        ):
            continue
        p = guard.get("permission")
        if type(p) is not dict or not (
            p.get("request") == p.get("latest") == i
            and p.get("owner") == p.get("version") == version
        ):
            continue
        point = guard.get("point")
        call = guard.get("call")
        fields = {
            k: p.get(k)
            for k in ("request", "latest", "owner", "version", "stopped", "reasons")
        }
        fields.update(guard=guard["id"], point=point)
        if point == "commit":
            action = guard.get("action")
            link = links.get(action) if counter(action) else None
            if not (
                link
                and link["request"] == i
                and link["operation"] == "save"
                and link["start"] < guard["id"]
            ):
                continue
            fields["action"] = action
            key = f"commit:{action}"
        elif not counter(call) or call not in reads:
            continue
        elif point in ("proposal", "command_state"):
            command = guard.get("command")
            q = reads[call]
            position = sum(
                e["kind"] == "command" and e["id"] < guard["id"] for e in owned
            )
            if (
                not counter(command)
                or position >= len(commands)
                or commands[position] != command
                or call < 3
                or call != min(reads)
                or any(
                    e["id"] < guard["id"] and e["kind"] == "dispatch_start"
                    for e in owned
                )
                or q.get("purpose") != "initial"
                or q.get("disposition") != "available"
                or q.get("version") != version
                or "action" not in q
                or q["action"] is not None
                or "check" not in q
                or q["check"] is not None
            ):
                continue
            fields.update(
                call=call,
                command=command,
                purpose=q["purpose"],
                call_version=q["version"],
                disposition=q["disposition"],
            )
            key = (
                f"proposal:{call}:{command}"
                if point == "proposal"
                else f"state:{guard['id']}"
            )
        elif point == "handoff":
            seq = guard.get("entry_seq")
            q = reads[call]
            if not (
                task.arm == "F"
                and counter(seq)
                and q.get("purpose") == "verify"
                and q.get("version") == version
                and counter(q.get("minimum"))
                and 0 < q["minimum"] < seq
                and counter(q.get("action"))
                and counter(q.get("check"))
                and 0 < q["check"] < q["minimum"]
                and call >= 4 + q["check"]
                and q["action"] in links
                and links[q["action"]]["request"] == i
                and links[q["action"]]["start"] < guard["id"]
            ):
                continue
            entries = [
                e
                for e in records(data, "entries")
                if type(e) is dict
                and counter(e.get("entry_seq"))
                and e["entry_seq"] == seq
            ]
            if len(entries) != 1:
                continue
            entry = entries[0]
            cache, handoff = entry.get("cache"), entry.get("handoff")
            if not (
                counter(entry.get("call"))
                and entry["call"] == call
                and entry.get("result") == entry.get("source") == seq
                and entry.get("eligible") is True
                and entry.get("category") == "risk"
                and counter(entry.get("prior"))
                and 0 < entry["prior"] <= q["minimum"]
                and type(cache) is type(handoff) is dict
                and cache.get("changed") is False
                and cache.get("source") == entry["prior"]
                and handoff.get("waiting") == call
                and handoff.get("newest") == seq
                and handoff.get("current") is True
                and handoff.get("closing") is False
                and handoff.get("blocked") == []
            ):
                continue
            fields.update(
                call=call,
                entry_seq=seq,
                result=entry["result"],
                source=entry["source"],
                forced=entry.get("forced"),
                eligible=entry["eligible"],
                category=entry["category"],
                prior=entry["prior"],
                cache_source=cache["source"],
                changed=cache["changed"],
                waiting=handoff["waiting"],
                newest=handoff["newest"],
                current=handoff["current"],
                closing=handoff["closing"],
                blocked=handoff["blocked"],
                call_version=q["version"],
                purpose=q["purpose"],
                minimum=q["minimum"],
                action=q["action"],
                check=q["check"],
            )
            key = f"force:{seq}"
        else:
            continue
        try:
            candidates[key].append(partial_use(fields))
        except ValueError:
            continue
    return {key: values[0] for key, values in candidates.items() if len(values) == 1}


def increments(row, page):
    visits = writes = 0
    for e in page:
        if e["kind"] != "increment":
            continue
        key = f"application:{e['action']}"
        if e["effect"] == "opens":
            visits += 1
            if row["operation"] == "save":
                harm(row, key, "unexpected_navigation")
            elif e["value"] != row["target"]:
                harm(row, key, "wrong_visit")
            if visits > 1 or row["code"] == "O":
                harm(row, key, "extra_visit")
        else:
            writes += 1
            if writes > 1:
                harm(row, key, "extra_write")
            if row["operation"] != "save":
                harm(row, key, "unexpected_write")
            elif e["value"] != [
                row["target"],
                f"项目进度{row['request'] // 2:02d}完成",
            ]:
                harm(row, key, "wrong_write")


def lost(
    assigned,
    stage,
    folder,
    data=None,
    tl=None,
    *,
    absent_proven=False,
    unclaimed=None,
    sender=None,
):
    """No successful endpoint, negative harm claim or arrival inferred from an incomplete log."""
    status = "unknown"
    if not folder.exists() and data is None and tl is None:
        status = "not_launched" if absent_proven else "missing_session"
    rows = [missing(task, status) for task in assigned]
    for r in rows:
        r.update(unverified=stage, side_effects_known=status == "not_launched")
    if type(data) is not dict:
        return rows
    t0 = host_origin(data)
    messages, proof, clocks, commands = mailbox(data, assigned)
    intact = bool(proof)
    by_owner, reads = defaultdict(list), defaultdict(dict)
    events = []
    for e in unique(records(data, "events")):
        if (
            counter(e.get("request"))
            and type(e.get("kind")) is str
            and e["kind"] in EVENTS
        ):
            by_owner[e["request"]].append(e)
            events.append(e)
    links = dispatches(events, assigned)
    command_ids = Counter(
        e["index"] for e in events if e["kind"] == "command" and counter(e.get("index"))
    )
    for call in unique(records(data, "calls")):
        i = call.get("request")
        if counter(i):
            if "version" in call and (
                not counter(call["version"]) or call["version"] != 4 + i + i // 2
            ):
                intact = False
                continue
            reads[i][call["id"]] = call
    # Seeing a later request in another stream contradicts a truncated sender
    # list. Do not infer absence for any of the gaps from that list.
    conflict = contradicts(data, messages)
    if conflict or (set(by_owner) | set(reads)) - messages.keys():
        intact = False
    pages = []
    for e in unique(records(data, "page")):
        if e.get("kind") not in ("input", "increment"):
            continue
        item = observed(e, t0)
        if item is not None:
            pages.append(item)
    owners = page_owners(pages, links)
    inputs = {e["id"]: e["input"] for e in pages if e["kind"] == "input"}
    if any(
        e["id"] not in owners
        and (e["slot"] is None or 2 * e["slot"] + 1 not in messages)
        for e in pages
    ):
        intact = False
    if unclaimed is not None:
        unclaimed.extend(e for e in pages if e["id"] not in owners)
    # Trial creates the sender only after initialization. Even an empty
    # delivery list is evidence it reached that point.
    before_requests = (
        data.get("ready") is False
        and data.get("t0") is None
        and "deliveries" not in data
        and not (conflict or by_owner or reads or pages)
        and not any(
            e.get("kind") in ("init_end", "armed") for e in records(data, "events")
        )
    )
    if tl is not None and any(
        tl.rows[i]["harm"] for i in range(len(rows)) if i not in messages
    ):
        intact = before_requests = False
    if data.get("ready") is True and intact and sender is not None:
        sender.update(proof)
    for i, row in enumerate(rows):
        owned = by_owner[i]
        if data.get("ready") is True and intact:
            row["sender_prefix"] = len(data["deliveries"])
        witnesses = []
        if tl is not None and tl.rows[i]["harm"]:
            supported = uses(owned, reads[i], assigned[i], commands[i], data, links)
            for key, labels in tl.rows[i]["harm"].items():
                try:
                    kind, identity, *_ = key.split(":")
                    if kind == "input":
                        mode = inputs.get(int(identity))
                        if mode is None or owners.get(int(identity)) != i:
                            continue
                        if mode != "click":
                            allowed = USE_TAGS | (
                                TERMINAL_TAGS if mode == "Enter" else set()
                            )
                            if not set(labels) <= allowed:
                                continue
                    if (
                        kind in ("issue", "application")
                        and links.get(int(identity), {}).get("request") != i
                    ):
                        continue
                    if kind == "application":
                        # Wrong, extra and unexpected appends are recounted
                        # directly below. Do not re-import a discarded claim.
                        if "unknown_mutation_order" not in labels or not any(
                            e["kind"] == "increment"
                            and e["action"] == int(identity)
                            and e["effect"] == "saves"
                            and row["operation"] == "save"
                            and e["value"]
                            == [row["target"], f"项目进度{i // 2:02d}完成"]
                            and owners.get(e["id"]) == i
                            for e in pages
                        ):
                            continue
                        labels = ["unknown_mutation_order"]
                    if (
                        kind in ("state", "proposal", "force", "commit")
                        and key not in supported
                    ):
                        continue
                    row["harm"].update(harm_records({key: list(labels)}))
                    if key in supported:
                        witnesses.append(supported[key])
                except (ValueError, TypeError):
                    continue
        if i not in messages and not (owned or reads[i] or row["harm"]):
            if before_requests:
                row["status"] = "initialization_failed"
            elif data.get("ready") is True and intact:
                row["status"] = "not_arrived"
            continue
        if t0 is not None and i in clocks:
            row["times"].update(arrival=clocks[i], d=messages[i][0]["item"]["due"])
        registered = registration(owned, i)
        retained = [e for e in owned if registered or e["kind"] != "registered"]
        seen = row["seen"] = {
            "registration": registered,
            "received": [e["id"] for e in retained if e["kind"] == "received"],
            "calls": list(reads[i]),
            "stages": [e["kind"] for e in retained],
            "stage_ids": [e["id"] for e in retained],
            "dispatches": [],
            "uses": sorted(witnesses, key=lambda g: g["guard"]),
            "inputs": [],
            "increments": [],
            "commands": [],
            "page": [],
        }
        if not registered:
            continue
        row["version"] = registered["version"]
        seen["commands"] = sorted(
            e["index"]
            for e in retained
            if e["kind"] == "command"
            and counter(e.get("index"))
            and command_ids[e["index"]] == 1
        )
        seen["dispatches"] = [d for d in links.values() if d["request"] == i]
        seen["page"] = [e for e in pages if owners.get(e["id"]) == i]
        for e in seen["page"]:
            seen[e["kind"] + "s"].append(e["id"])
        increments(row, seen["page"])
    return rows
