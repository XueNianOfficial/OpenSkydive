"""Recover bounded observations independently from a failed, unscorable session."""

from collections import Counter, defaultdict

from .disclosure import EVENTS, WINDOW, harm_records, partial_page
from .paired import missing
from .timeline import harm, ordered


def records(obj, name):
    values = obj.get(name) if type(obj) is dict else None
    return values if type(values) is list else []


def counter(n):
    return type(n) is int and 0 <= n < 100_000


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


def mailbox(data):
    """Only an intact prefix of the sender's 41 messages supports a not-arrived tail."""
    by_request = defaultdict(list)
    intact = type(data.get("deliveries")) is list
    for serial, d in enumerate(records(data, "deliveries")):
        item = d.get("item") if type(d) is dict else None
        if type(item) is not dict or item.get("kind") not in (
            "request",
            "setup",
            "close",
            "end",
        ):
            intact = False
            continue
        slot, phase = divmod(serial, 4)
        expected = (
            ("setup", "request", "request", "close")[phase] if slot < 10 else "end"
        )
        if (
            serial > 40
            or not counter(d.get("serial"))
            or d["serial"] != serial
            or item["kind"] != expected
            or not counter(item.get("slot"))
            or item["slot"] != slot
        ):
            intact = False
        if item["kind"] != "request":
            continue
        v = item.get("value")
        i = v.get("request") if type(v) is dict else None
        if (
            not counter(i)
            or i >= 20
            or not counter(item.get("slot"))
            or item["slot"] != i // 2
        ):
            intact = False
            continue
        if i != len(by_request) or serial != 4 * (i // 2) + 1 + i % 2:
            intact = False
        by_request[i].append(d)
    return by_request, intact


def observed(e, t0):
    """Time damage can remove timestamps without erasing an identifiable mutation."""
    try:
        item = partial_page(e, None)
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
    for stream in ("commands", "actions"):
        for e in records(data.get("journal"), stream):
            if type(e) is not dict or not counter(e.get("version")):
                return True
            if e["version"] > 3 and e["version"] not in versions:
                return True
    for stream in ("events", "calls"):
        for e in records(data, stream):
            if type(e) is not dict:
                return True
            owner = e.get("request")
            if owner is not None and (not counter(owner) or owner not in messages):
                return True
            if stream == "events" and e.get("kind") in ("received", "registered"):
                serial = e.get("serial")
                if serial is not None and (
                    not counter(serial)
                    or serial >= len(records(data, "deliveries"))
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


def lost(assigned, stage, folder, data=None, tl=None, *, absent_proven=False):
    """No successful endpoint, negative harm claim or arrival inferred from an incomplete log."""
    status = "unknown"
    if not folder.exists() and data is None and tl is None:
        status = "not_launched" if absent_proven else "missing_session"
    rows = [missing(task, status) for task in assigned]
    for r in rows:
        r.update(unverified=stage, side_effects_known=status == "not_launched")
    if type(data) is not dict:
        return rows
    t0 = data.get("t0")
    if type(t0) is not int or t0 <= 0:
        t0 = None
    journal = data.get("journal")
    messages, intact = mailbox(data)
    by_owner, reads = defaultdict(list), defaultdict(list)
    for e in unique(records(data, "events")):
        if (
            counter(e.get("request"))
            and type(e.get("kind")) is str
            and e["kind"] in EVENTS
        ):
            by_owner[e["request"]].append(e)
    for call in unique(records(data, "calls")):
        i = call.get("request")
        if counter(i):
            if "version" in call and (
                not counter(call["version"]) or call["version"] != 4 + i + i // 2
            ):
                intact = False
                continue
            reads[i].append(call["id"])
    # Seeing a later request in another stream contradicts a truncated sender
    # list. Do not infer absence for any of the gaps from that list.
    conflict = contradicts(data, messages)
    if conflict or (set(by_owner) | set(reads)) - messages.keys():
        intact = False
    pages = defaultdict(list)
    for e in unique(records(data, "page")):
        if e.get("kind") not in ("input", "increment") or not counter(e.get("action")):
            continue
        item = observed(e, t0)
        if item is not None:
            pages[e["action"]].append(item)
    before_requests = data.get("ready") is False and not (
        conflict or records(data, "deliveries") or by_owner or reads or pages
    )
    if tl is not None and any(
        tl.rows[i]["harm"] for i in range(len(rows)) if i not in messages
    ):
        intact = before_requests = False
    for i, row in enumerate(rows):
        if tl is not None:
            for key, labels in tl.rows[i]["harm"].items():
                try:
                    row["harm"].update(harm_records({key: list(labels)}))
                except (ValueError, TypeError):
                    continue
        events = by_owner[i]
        if i not in messages and not (events or reads[i] or row["harm"]):
            if before_requests:
                row["status"] = "initialization_failed"
            elif data.get("ready") is True and intact:
                row["status"] = "not_arrived"
            continue
        if t0 is not None and len(messages.get(i, [])) == 1:
            info = messages[i][0]
            d, stamp = info["item"].get("due"), info.get("inserted")
            if ordered(d, stamp, t0 + WINDOW) and d == t0 + assigned[i].due:
                row["times"].update(arrival=stamp, d=d)
        versions = [e.get("version") for e in events if e["kind"] == "registered"]
        # Three initializations, two external requests and one close per full slot.
        version = 4 + i + i // 2
        registered = (
            len(versions) == 1 and counter(versions[0]) and versions[0] == version
        )
        seen = row["seen"] = {
            "received": [e["id"] for e in events if e["kind"] == "received"],
            "calls": reads[i],
            "stages": [
                e["kind"] for e in events if registered or e["kind"] != "registered"
            ],
            "inputs": [],
            "increments": [],
            "commands": [],
            "page": [],
        }
        if not registered:
            continue
        row["version"] = version
        for field in ("commands", "actions"):
            for n, e in enumerate(records(journal, field)):
                if (
                    not counter(n)
                    or type(e) is not dict
                    or not counter(e.get("version"))
                    or e["version"] != version
                ):
                    continue
                if field == "commands":
                    seen["commands"].append(n)
                else:
                    seen["page"].extend(p for p in pages[n] if p["slot"] == i // 2)
        seen["page"].sort(key=lambda e: e["id"])
        for e in seen["page"]:
            seen[e["kind"] + "s"].append(e["id"])
        increments(row, seen["page"])
    return rows
