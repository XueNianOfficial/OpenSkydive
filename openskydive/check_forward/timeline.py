"""Reconstruct registration and single-writer ownership from independent time series."""

from dataclasses import asdict
from itertools import pairwise

from . import MS, require
from .disclosure import GUARDS
from .ledger import ns, overlap
from .plan import anchored, schedule
from .store import stable


def one(items, detail):
    found = list(items)
    require(len(found) == 1, detail)
    return found[0]


def ordered(*times):
    return all(type(t) is int for t in times) and all(
        a <= b for a, b in pairwise(times)
    )


def live(row, at):
    t = row["times"]
    return (
        type(at) is int
        and type(t.get("arrival")) is int
        and type(t.get("until")) is int
        and t["arrival"] <= at
        and at + 1 < t["until"]
    )


def harm(row, identity, reason):
    """Several findings on the same physical event have one denominator."""
    tags = row["harm"].setdefault(identity, [])
    if reason not in tags:
        tags.append(reason)


def period(row, at):
    t = row["times"]
    if not live(row, at):
        if at < t["arrival"]:
            return "early"
        if at + 1 >= t["close"]:
            return "closed"
        if at + 1 >= t["invalidated"]:
            return "registered"
        return "queued"
    if at + 1 >= t["planned_until"]:
        return "sender_late"
    return "live"


def fence(row, identity, start, end, *, planned=False):
    """Keep delivery order unknown whenever either endpoint allows another ordering."""
    require(ordered(start, end), "reversed use interval")
    first, last = period(row, start), period(row, end)
    if first not in ("live", "sender_late"):
        harm(row, identity, "expired_" + first)
    elif last not in ("live", "sender_late"):
        harm(row, identity, "unknown_order")
    if planned and end + 1 >= row["times"]["planned_until"]:
        harm(row, identity, "past_plan")
    return [first, last]


def empty(assignment, reason):
    """Materialize even the entire unstarted tail; None never means an observed zero."""
    return {
        **asdict(assignment),
        "status": reason,
        "version": None,
        "times": {},
        "harm": {},
        "commands": None,
        "actions": None,
        "calls": None,
        "effects": None,
        "eligible": None,
        "forced": None,
        "Y": 0,
        "T_a": 0,
        "T_d": 0,
    }


def rows_by_id(events):
    previous = 0
    grouped = {i: [] for i in range(20)}
    grouped[None] = []
    common = {"received", "registered"}
    environment = {
        "init_start",
        "init_end",
        "armed",
        "finished",
        "setup_start",
        "setup_end",
    }
    writer = {
        "setup_failed",
        "worker_guard",
        "unstarted",
        "acquire",
        "release",
        "command",
        "guard",
        "proposal_aborted",
        "withdrawn",
        "unresolved",
        "handled",
        "timeout",
        "settle_start",
        "settle_end",
        "dispatch_start",
        "dispatch_return",
        "validation",
        "discard_command",
        "discard_candidate",
    }
    for i, event in enumerate(events):
        owner = event["request"]
        require(
            type(event["id"]) is int
            and event["id"] == i
            and (owner is None or type(owner) is int and 0 <= owner < 20)
            and event["kind"] in common | (environment if owner is None else writer)
            and (event["kind"] != "guard" or event["point"] in GUARDS)
            and ordered(previous, event["at"]),
            "broken event stream",
        )
        grouped[owner].append(event)
        previous = event["at"]
    return grouped


class Timeline:
    def __init__(self, data, spec):
        self.data = data
        self.j = data["journal"]
        self.origin = self.j["origin_ns"]
        low, high = self.j["origin_bounds"]
        require(ordered(0, low, self.origin, high), "wrong journal offset")
        self.t0 = data["t0"]
        self.events = data["events"]
        self.by_owner = rows_by_id(self.events)
        self.by_version = {}
        self.positions = []
        self.received = []
        agenda, assigned = schedule(spec, tuple(data["session"]))
        self.rows = [empty(task, "registered") for task in assigned]
        self.arrivals(tuple(anchored(agenda, self.t0)))
        self.writer()
        self.permissions()

    def clock(self, relative):
        return self.origin + ns(relative)

    def group(self, request, kind):
        return [event for event in self.by_owner[request] if event["kind"] == kind]

    def event(self, request, kind):
        return one(self.group(request, kind), "absent or repeated " + kind)

    def guards(self, request, point, **values):
        return [
            e
            for e in self.group(request, "guard")
            if e["point"] == point and all(e.get(k) == v for k, v in values.items())
        ]

    def guard(self, request, point, **values):
        return one(
            self.guards(request, point, **values), "missing or ambiguous " + point
        )["permission"]

    def arrivals(self, agenda):
        j = self.j
        armed = self.event(None, "armed")
        init = self.event(None, "init_start")
        done = self.event(None, "init_end")
        finish = self.event(None, "finished")
        require(
            init is self.events[0]
            and finish is self.events[-1]
            and init["at"] <= self.clock(j["requests"][0]["submitted_at"])
            and self.clock(j["requests"][2]["registered_at"])
            <= done["at"]
            <= armed["sender_ready"]
            <= armed["ready"]
            and self.t0 == armed["ready"] + 500 * MS == armed["t0"]
            and ordered(
                armed["ready"],
                armed["at"],
                self.t0,
                self.t0 + 10_000 * MS,
                finish["at"],
                self.clock(j["end"]),
            ),
            "different external origin",
        )
        versions = j["requests"]
        require(len(versions) == 33, "version count")
        last = 0
        for k, v in enumerate(versions):
            following = versions[k + 1] if k + 1 < len(versions) else None
            kind = "init" if k < 3 else ("slot_close" if k % 3 == 2 else "external")
            require(
                v["version"] == k + 1
                and v["purpose"] == kind
                and ordered(
                    last,
                    self.clock(v["submitted_at"]),
                    self.clock(v["registered_at"]),
                    self.clock(v["end"]),
                )
                and v["invalidated_at"]
                == (following["submitted_at"] if following else None)
                and v["end"] == (v["invalidated_at"] if following else j["end"]),
                "inconsistent version lifetime",
            )
            last = self.clock(v["end"])
        delivered = self.data["deliveries"]
        received = [e for e in self.events if e["kind"] == "received"]
        registered = iter(e for e in self.events if e["kind"] == "registered")
        notified, version = armed["at"], 3
        for serial, (item, d, e) in enumerate(
            zip(agenda, delivered, received, strict=True)
        ):
            request = item.value.request if item.kind == "request" else None
            require(
                stable(asdict(item)) == stable(d["item"])
                and type(d["serial"]) is type(e["serial"]) is int
                and d["serial"] == e["serial"] == serial
                and e["slot"] == item.slot
                and e["request"] == request
                and ordered(
                    max(item.due, notified),
                    d["wake"],
                    d["inserted"],
                    d["notified"],
                    d["notify_end"],
                )
                and d["inserted"] <= e["at"],
                "bad sender or loop delivery",
            )
            self.received.append(e)
            notified = d["notify_end"]
            if item.kind in ("setup", "end"):
                continue
            reg = next(registered, None)
            version += 1
            v = versions[version - 1]
            require(
                reg is not None
                and reg["id"] == e["id"] + 1
                and reg["version"] == version
                and reg["serial"] == serial
                and reg["slot"] == item.slot
                and reg["request"] == request
                and ordered(
                    e["at"],
                    reg["start"],
                    self.clock(v["submitted_at"]),
                    self.clock(v["registered_at"]),
                    reg["at"],
                ),
                "unowned, delayed or duplicate registration",
            )
            if request is not None:
                row = self.rows[request]
                self.by_version[version] = row
                row["version"] = version
                row["times"] = {
                    "d": item.due,
                    "wake": d["wake"],
                    "arrival": d["inserted"],
                    "notify": d["notified"],
                    "notify_end": notified,
                    "receive": e["at"],
                    "register_start": reg["start"],
                    "submit": self.clock(v["submitted_at"]),
                    "registered": self.clock(v["registered_at"]),
                    "register_end": reg["at"],
                    "close": item.value.close,
                    "invalidated": self.clock(v["invalidated_at"]),
                }
        require(
            next(registered, None) is None
            and version == 33
            and notified <= finish["at"],
            "orphan registration or sender still active",
        )
        for i, row in enumerate(self.rows):
            t = row["times"]
            following = self.rows[i + 1]["times"] if i % 2 == 0 else None
            t["planned_until"] = following["d"] if following else t["close"]
            t["actual_until"] = following["arrival"] if following else t["close"]
            t["until"] = min(t["close"], t["actual_until"], t["invalidated"])
            self.positions.append(t["arrival"])

    def writer(self):
        starts = self.group(None, "setup_start")
        ends = self.group(None, "setup_end")
        require(len(starts) == len(ends) == 10, "incomplete setups")
        cursor = self.t0
        last_event = self.event(None, "armed")["id"]
        n = 0
        intervals = []
        for k, (start, end) in enumerate(zip(starts, ends, strict=True)):
            due = self.t0 + k * 1000 * MS
            limit = due + 160 * MS
            first = self.data["deliveries"][k * 4]
            require(
                k == start["slot"] == end["slot"]
                and ordered(first["inserted"], start["at"], end["at"])
                and max(last_event, self.received[4 * k]["id"])
                < start["id"]
                < end["id"]
                and cursor <= start["at"],
                "setup before delivery or drain",
            )
            failure = end["failure"]
            if k and cursor >= due:
                require(
                    failure == "prior_not_drained" and end["ack"] is None,
                    "unsafe reset",
                )
            elif end["ack"] is None:
                require(
                    failure == "too_late" and end["at"] >= limit,
                    "unexplained setup skip",
                )
            else:
                require(
                    ordered(start["at"], end["ack"], end["at"])
                    and failure == ("late_ack" if end["ack"] >= limit else None),
                    "unconfirmed setup",
                )
                cursor = end["ack"]
            last_event = end["id"]
            for i in (2 * k, 2 * k + 1):
                row, t = self.rows[i], self.rows[i]["times"]
                row.update(
                    setup=failure,
                    commands=[],
                    actions=[],
                    effects=[],
                    calls=[],
                    eligible=0,
                    forced=0,
                )
                t.update(
                    setup_start=start["at"], setup_ack=end["ack"], setup_end=end["at"]
                )
                outcomes = [
                    e
                    for e in self.by_owner[i]
                    if e["kind"] in ("setup_failed", "unstarted", "acquire")
                ]
                out = one(outcomes, "missing work outcome")
                entry = self.event(i, "registered")
                require(
                    max(t["register_end"], end["at"], cursor) <= out["at"]
                    and max(entry["id"], last_event) < out["id"],
                    "early work",
                )
                if failure:
                    require(
                        out["kind"] == "setup_failed"
                        and not self.group(i, "worker_guard"),
                        "started after failed setup",
                    )
                else:
                    gate = self.event(i, "worker_guard")
                    require(
                        gate["version"] == row["version"]
                        and max(entry["id"], last_event) < gate["id"] < out["id"]
                        and ordered(
                            max(t["register_end"], end["at"], cursor),
                            gate["checked"],
                            gate["at"],
                            out["at"],
                        )
                        and out["kind"]
                        == ("unstarted" if gate["reasons"] else "acquire")
                        and (
                            not gate["reasons"]
                            or (
                                out["reasons"] == gate["reasons"]
                                and out["checked"] == gate["checked"]
                            )
                        ),
                        "wrong worker gate",
                    )
                if out["kind"] != "acquire":
                    require(
                        [e["kind"] for e in self.by_owner[i]]
                        == [
                            "received",
                            "registered",
                            *([] if failure else ["worker_guard"]),
                            out["kind"],
                        ],
                        "inactive writer used",
                    )
                    last_event = out["id"]
                    row["status"] = out["kind"]
                    t["blocked"] = out.get("checked")
                else:
                    parts = [
                        e
                        for e in self.by_owner[i]
                        if e["kind"]
                        in ("handled", "settle_start", "settle_end", "release")
                    ]
                    require(
                        [e["kind"] for e in parts]
                        == ["handled", "settle_start", "settle_end", "release"],
                        "unsettled operation",
                    )
                    done, a, b, release = parts
                    require(
                        out["version"]
                        == release["version"]
                        == done["version"]
                        == row["version"]
                        and done["first"] == n <= done["last"] <= len(self.j["actions"])
                        and out["id"] < done["id"]
                        and self.by_owner[i][-4:] == parts
                        and all(
                            out["id"] < e["id"] < done["id"]
                            for e in self.by_owner[i]
                            if e["kind"]
                            not in (
                                "received",
                                "registered",
                                "worker_guard",
                                "acquire",
                                "handled",
                                "settle_start",
                                "settle_end",
                                "release",
                            )
                        )
                        and sum(
                            len(self.group(i, kind))
                            for kind in ("withdrawn", "timeout", "unresolved")
                        )
                        <= 1,
                        "overlapping writer or action range",
                    )
                    row["actions"] = list(range(n, done["last"]))
                    n = done["last"]
                    t.update(
                        work=out["at"],
                        handled=done["at"],
                        settle_start=a["at"],
                        settle_end=b["at"],
                        release=release["at"],
                    )
                    cursor = release["at"]
                    last_event = release["id"]
                    for ordinal in row["actions"]:
                        action = self.j["actions"][ordinal]
                        require(
                            action["version"] == row["version"]
                            and ordered(
                                t["work"],
                                self.clock(action["issue"]),
                                self.clock(action["sent"]),
                                t["handled"],
                            ),
                            "wrong writer action",
                        )
                    row["status"] = "handled"
                    for kind in ("withdrawn", "timeout", "unresolved"):
                        if self.group(i, kind):
                            row["status"] = kind
                stop = t.get("work", max(t["register_end"], min(t["until"], out["at"])))
                row["writer_wait"] = stop - t["register_end"]
                t["wait_end"] = stop
                row["settle_blocks"] = [
                    [owner, overlap(t["register_end"], stop, a, b)]
                    for owner, a, b in intervals
                    if a < stop and b > t["register_end"]
                ]
                if "work" in t:
                    intervals.append((i, t["settle_start"], t["settle_end"]))
        require(
            n == len(self.j["actions"])
            and max(last_event, self.received[-1]["id"])
            < self.event(None, "finished")["id"]
            and cursor <= self.event(None, "finished")["at"],
            "unowned actions or missing termination",
        )

    def permissions(self):
        current = 3
        for e in self.events:
            if e["kind"] == "registered":
                current += 1
            if e["kind"] not in ("guard", "worker_guard"):
                continue
            i = e["request"]
            row = self.rows[i]
            t = row["times"]
            if e["kind"] == "worker_guard":
                start = end = e["checked"]
                latest, version, reasons = e["latest"], e["current"], e["reasons"]
            else:
                p = e["permission"]
                start, end = p["at"], p["finished"]
                latest, version, reasons = p["latest"], p["version"], p["reasons"]
                require(
                    p["owner"] == row["version"]
                    and p["request"] == i
                    and p["stopped"] is False
                    and p["close"] == t["close"]
                    and ordered(t["work"], start, end, e["at"], t["handled"]),
                    "wrong writer at use",
                )
            require(
                version == current
                and type(latest) is int
                and i <= latest < 20
                and self.positions[latest] <= start
                and (latest == 19 or self.positions[latest + 1] >= end),
                "guard ignored an actual insertion",
            )
            expected = []
            if latest != i:
                expected.append("superseded")
            if current != row["version"]:
                expected.append("obsolete")
            if start + 1 >= t["close"]:
                expected.append("closed")
            require(
                reasons == expected, "authority decision disagrees with actual time"
            )
            if reasons:
                t.setdefault("first_denial", start)
                if e.get("point") not in ("reuse", "handoff"):
                    t.setdefault("blocked", start)
            elif e.get("point") in ("command_state", "commit"):
                committing = e["point"] == "commit"
                key = f"commit:{e['action']}" if committing else f"state:{e['id']}"
                fence(row, key, start, end, planned=True)
