"""Offline reconstruction from closed intervals, without the online marker or gate."""

from bisect import bisect_right
from typing import NamedTuple

from . import require
from .ledger import ns
from .timeline import fence, live, ordered


def classify(calls, published, closing, at, seq, start):
    """Look up intervals, including abandoned gets. Same-time new state stays invisible."""
    prior = next((p for p in reversed(published) if p[0] < at), None)
    call = next((c for c in calls if c["start"] < at <= c["exit"]), None)
    if closing <= at:
        kind = "closed"
    elif any(at in (c["start"], c["exit"]) for c in calls) or any(
        p[0] == at for p in published
    ):
        kind = "tie"
    elif call is None:
        kind = "idle"
    elif seq <= call["minimum"] or start < call["after"]:
        kind = "early"
    elif call["minimum"] == 0:
        kind = "read"
    elif prior and prior[1] <= call["minimum"] and prior[2] >= call["after"]:
        kind = "risk"
    else:
        kind = "check"
    return kind, call["id"] if call else None, prior[1] if prior else None


def reasons(mark, cache, wait, current, newest, closed):
    return [
        key
        for key, allowed in (
            ("unmarked", mark["category"] == "risk"),
            ("original_forward", cache["changed"] is False),
            ("source", cache["source"] == mark["prior"] and mark["prior"] is not None),
            ("waiter", wait == mark["call"] and wait is not None),
            ("owner", current),
            ("replaced", newest == mark["entry_seq"]),
            ("closing", not closed),
            (
                "generation",
                cache["encoded"] == cache["fresh"]
                and mark["capture_start"] >= cache["boundary"],
            ),
        )
        if not allowed
    ]


def frames(tl, captures):
    previous = 0
    result = {}
    for k, f in enumerate(captures, 1):
        require(
            f["seq"] == k
            and "error" not in f
            and ordered(
                previous,
                f["start_ns"],
                f["start"],
                f["cdp_end"],
                f["decode_start"],
                f["decode_end"],
                f["returned"],
                f["end_ns"],
            )
            and all(
                abs(f[phase + "_ns"] - tl.clock(f["frame_" + phase])) <= 1
                for phase in ("start", "end")
            ),
            "incomplete, reordered or uncalibrated capture",
        )
        previous = f["end_ns"]
        result[k] = f
    return result


def check_generation(j, calls):
    stamps, floors = [], [0]
    boundary = 0
    changes = j["generations"]
    used, rejected = [], []
    for gen, step in enumerate(changes, 1):
        start, end = ns(step["start"]), ns(step["end"])
        require(
            type(step["number"])
            is type(step["marks"])
            is type(step["reject_count"])
            is int
            and gen == step["number"]
            and step["marks"] == len(used)
            and ordered(stamps[-1] if stamps else 0, start, end),
            "bad generation order",
        )
        if step["after"] is None:
            require(
                step["call"] is None
                and boundary <= start <= ns(step["boundary"]) <= end,
                "issue freshness",
            )
            boundary = ns(step["boundary"])
        else:
            boundary = max(boundary, ns(step["after"]))
        require(ns(step["boundary"]) == boundary, "wrong freshness floor")
        if step["call"] is None:
            k = step["marks"]
            require(
                k < len(j["boundaries"])
                and k // 2 < len(j["actions"])
                and step["reject_count"] == len(rejected),
                "action refresh counter",
            )
            b = j["boundaries"][k]
            a = j["actions"][k // 2]
            phase = ("issue", "sent")[k % 2]
            require(
                b["phase"] == phase
                and b["version"] == a["version"]
                and b["at"] == a[phase]
                and ns(b["at"]) <= start
                and step["after"] == (None if phase == "issue" else b["at"])
                and b["generation"] == gen,
                "lost action generation",
            )
            used.append(k)
        else:
            require(
                type(step["call"]) is int and 0 <= step["call"] < len(calls),
                "unknown refresh owner",
            )
            q = calls[step["call"]]
            count = step["reject_count"]
            require(
                q["id"] == step["call"]
                and q["start"] <= start <= end <= q["exit"]
                and ns(step["after"]) == q["after"]
                and q["reject_begin"] <= count <= q["reject_end"]
                and count == len(rejected) + int(count > q["reject_begin"]),
                "refresh outside read",
            )
            if count > q["reject_begin"]:
                r = j["rejects"][count - 1]
                require(
                    r["generation"] == gen - 1 and ns(r["end"]) <= start,
                    "missing rejected-cache refresh",
                )
                rejected.append(count - 1)
        stamps.append(end)
        floors.append(boundary)
    require(
        used == list(range(len(j["boundaries"])))
        and len(used) == 2 * len(j["actions"])
        and rejected == list(range(len(j["rejects"])))
        and j["producer_end"]["generation"] == len(stamps),
        "unmatched generation transitions",
    )
    return stamps, floors


class Clear(NamedTuple):
    required: bool
    possible: bool
    earliest: int | None
    version: int
    latest: int


def clearance(tl, k, action):
    """Return whether demand(None) must and may be visible, and its earliest stamp.

    The writer clears synchronously after the last check or interrupted save.
    An older version's demand is ignored. In a timestamp tie the demand sequence
    supplies the ordering; a new version can never clear an old target.
    """
    version = action["version"]
    row = tl.by_version[version]
    latest = row["times"]["handled"]
    expired = tl.j["requests"][version - 1]["invalidated_at"]
    if action.get("timed_out") or (
        action["kind"] != "save" and action.get("input_blocked")
    ):
        return Clear(False, False, None, version, latest)
    if not action["checks"]:
        require(
            action["kind"] == "save" and action.get("interrupted") is True,
            "missing check before clear",
        )
        p = tl.guard(row["request"], "save_return", action=k)
        same = p["version"] == version
        return Clear(same, same, p["finished"], version, latest)
    last = action["checks"][-1]["at"]
    return Clear(
        expired is None or last < expired,
        expired is None or last <= expired,
        tl.clock(last),
        version,
        latest,
    )


def demands(tl):
    """Bind target changes to submit/begin/clear and replay the demand at each entry."""
    j = tl.j
    signals = j["demands"]
    versions = j["requests"]
    seen = set()
    registered = set()
    pending = None
    previous = 0
    view = [(0, 0, None)]
    bounds = {e["version"]: e["at"] for e in tl.events if e["kind"] == "registered"}
    bounds.update(
        {
            e["slot"] + 4: e["at"]
            for e in tl.data["page"]
            if e["kind"] == "before_setup" and -3 <= e["slot"] < 0
        }
    )
    for stamp, version, target in signals:
        at = ns(stamp)
        require(
            type(version) is int
            and 1 <= version <= len(versions)
            and ordered(previous, at, ns(j["end"])),
            "out-of-order demand",
        )
        v = versions[version - 1]
        require(
            v["registered_at"] <= stamp <= v["end"],
            "demand outside registered version",
        )
        if version not in registered:
            require(
                version == len(registered) + 1
                and target is None
                and version in bounds
                and tl.origin + at <= bounds[version]
                and (pending is None or not pending.required),
                "missing initial demand",
            )
            registered.add(version)
            pending = None
        elif target is not None:
            k = len(seen)
            require(k < len(j["actions"]), "orphan visual target")
            action = j["actions"][k]
            row = tl.by_version[version]
            dispatch = tl.guard(row["request"], "dispatch", action=k)
            require(
                pending is None
                and version == len(registered)
                and action["version"] == version
                and action["goal"] == target
                and not dispatch["reasons"]
                and ordered(
                    dispatch["finished"], tl.origin + at, tl.clock(action["issue"])
                ),
                "target does not belong to dispatched action",
            )
            seen.add(k)
            pending = clearance(tl, k, action)
        else:
            require(
                pending is not None
                and pending.possible
                and pending.version == version
                and ordered(pending.earliest, tl.origin + at, pending.latest),
                "target cleared without a completed dispatch",
            )
            pending = None
        previous = at
        view.append((at, version, target))
    require(
        len(registered) == len(versions)
        and len(seen) == len(j["actions"])
        and (pending is None or not pending.required),
        "unobserved demand or action",
    )
    changes = [r[0] for r in view]
    for o in j["readings"]:
        _, version, target = view[bisect_right(changes, ns(o["entry"])) - 1]
        require(
            o["version_at_entry"] == version and o["goal_at_entry"] == target,
            "demand changed between entry and encoding",
        )


class VisionAudit:
    def __init__(self, tl, evidence):
        self.tl = tl
        self.j = tl.j
        self.calls = tl.data["calls"]
        self.frames = frames(tl, evidence["captures"])
        self.frame_ends = [ns(f["frame_end"]) for f in self.frames.values()]
        self.stamps, self.floors = check_generation(self.j, self.calls)
        self.observations = {}
        self.published = []
        self.real = []
        self.guard_ids = set()
        self.entries = tl.data["entries"]
        self.rejections = {}
        self.uses = {}
        self.reads = []
        readers = evidence["models"]["reader"]
        self.workers = {r["seq"]: r for r in readers}
        require(len(readers) == len(self.workers), "duplicate reader submission")
        demands(tl)
        self.timeline()
        self.refreshes()
        self.marking()
        self.consumption()

    def generation(self, at):
        return bisect_right(self.stamps, at)

    def timeline(self):
        end = self.j["producer_end"]
        self.closing = ns(end["closing_at"])
        require(
            ordered(ns(self.j["end"]), self.closing, ns(end["drained_at"]))
            and self.j["publication"] is True
            and self.j["publication_lifecycle"] is True
            and self.j["format"] == "openskydive.online.v1",
            "missing original publication schema",
        )
        last_at = last_seq = last_real = 0
        dropped = []
        for o, e in zip(self.j["readings"], self.entries, strict=True):
            seq, key = o["seq"], o["entry_seq"]
            at, start, stop = (ns(o[k]) for k in ("entry", "start", "end"))
            require(
                last_seq < key <= seq
                and (e["entry"], e["entry_seq"], e["result"]) == (at, key, seq)
                and ordered(last_at, at, start, stop, ns(end["drained_at"]))
                and self.frame_ends[key - 1] <= at
                and self.frame_ends[seq - 1] <= start
                and e["capture_start"] == ns(self.frames[key]["frame_start"])
                and ordered(
                    at + self.tl.origin, e["decided"], e["dispatched"], e["returned"]
                )
                and stop + self.tl.origin <= e["returned"]
                and o["reason"] in ("normal", "cache")
                and o["busy_at_entry"] is False,
                "unmatched original entry, result or capture",
            )
            cached = o["reason"] == "cache"
            if cached:
                require(
                    key == seq
                    and last_real > 0
                    and "scores" not in o
                    and "cells" not in o,
                    "unexpected cached result",
                )
                require(
                    "submit_start" not in e
                    and "submit_end" not in e
                    and seq not in self.workers
                    and ordered(
                        self.tl.origin + start,
                        e["decided"],
                        e["dispatched"],
                        self.tl.origin + stop,
                    ),
                    "speculative work on cached frame",
                )
            else:
                worker = self.workers[seq]
                require(
                    ordered(
                        e["dispatched"],
                        self.tl.origin + start,
                        e["submit_start"],
                        e["submit_end"],
                        self.tl.origin + stop,
                    )
                    and ordered(
                        e["submit_start"],
                        worker["see_start"],
                        worker["worker"],
                        worker["returned"],
                        self.tl.origin + stop,
                    ),
                    "incorrect executor submission",
                )
                last_real = seq
            source = self.frames[last_real]
            require(
                o["source"] == last_real == e["source"]
                and o["source_start"] == source["frame_start"],
                "wrong real source",
            )
            self.observations[seq] = o
            last_seq, last_at = seq, stop
            if "published_at" not in o:
                require(
                    "signal_generation" not in o
                    and "signal_closing" not in o
                    and not cached
                    and start <= self.closing <= stop
                    and e["returned"] <= self.tl.clock(end["drained_at"]),
                    "unexplained discard",
                )
                dropped.append(seq)
                continue
            signal = ns(o["published_at"])
            require(
                not dropped
                and ordered(stop, signal, self.closing)
                and e["returned"] <= self.tl.origin + signal
                and o["signal_generation"] == self.generation(signal)
                and o["signal_closing"] is False,
                "invalid signal",
            )
            last_at = signal
            self.published.append((signal, seq))
            if not cached:
                self.real.append((signal, seq, ns(o["source_start"])))
        require(
            self.published
            and end["latest"] == self.published[-1][1]
            and dropped == end["unpublished"]
            and len(dropped) <= 1,
            "producer tail mismatch",
        )

    def refreshes(self):
        """A get may request a new generation on entry, then exactly once per rejection."""
        starts = [at for at, _, _ in self.real]
        changes = self.j["generations"]
        for q in self.calls:
            index = bisect_right(starts, q["start"]) - 1
            source = self.real[index][2] if index >= 0 else -1
            floor = self.floors[self.generation(q["start"])]
            asks = [r for r in changes if r["call"] == q["id"]]
            first, last = q["reject_begin"], q["reject_end"]
            expected = list(range(first + 1, last + 1))
            if source < q["after"] and floor < q["after"]:
                expected.insert(0, first)
            require(
                [r["reject_count"] for r in asks] == expected
                and all(ns(r["after"]) == q["after"] for r in asks),
                "missing or speculative refresh",
            )

    def eligibility(self, e, point):
        status = e[point]
        checked = status["checked"] - self.tl.origin
        floor = e["decided"] if point == "reuse" else e["reuse"]["checked"]
        require(ordered(floor, status["checked"], e["dispatched"]), "gate clock")
        latest = bisect_right(self.frame_ends, checked)
        q = next((q for q in self.calls if q["start"] <= checked < q["exit"]), None)
        waiting = q["id"] if q else None
        current = False
        guard_at = None
        if q and q["request"] is not None:
            key = (q["request"], point, e["entry_seq"])
            require(key not in self.guard_ids, "repeated eligibility")
            self.guard_ids.add(key)
            guard = self.tl.guard(key[0], point, entry_seq=key[2], call=q["id"])
            guard_at = guard["at"]
            require(
                ordered(floor, guard_at, guard["finished"], status["checked"]),
                "stale eligibility record",
            )
            current = not guard["reasons"]
        expected = reasons(
            e, e["cache"], waiting, current, latest, checked >= self.closing
        )
        require(
            status["newest"] == latest
            and status["waiting"] == waiting
            and status["current"] is current
            and status["closing"] is (checked >= self.closing)
            and status["blocked"] == expected,
            "different intervention eligibility",
        )
        return not expected, guard_at

    def marking(self):
        prior = None
        last_gen = 0
        arm = self.tl.data["session"][3]
        for entry in self.entries:
            seq, start, at = (entry[k] for k in ("entry_seq", "capture_start", "entry"))
            require(
                (entry["category"], entry["call"], entry["prior"])
                == classify(self.calls, self.real, self.closing, at, seq, start),
                "same-time or retrospective marker disagreement",
            )
            o, cache = self.observations[entry["result"]], entry["cache"]
            gen = self.generation(at)
            encoded = prior["generation"] if prior else -1
            floor = self.floors[gen]
            source_time = ns(prior["source_start"]) if prior else None
            # request_fresh is the only setter. An ineligible or superseded
            # forward cannot clear it. Generation zero starts with the flag off.
            force = gen > 0 and (encoded != gen or source_time < floor)
            gate = (
                prior is not None
                and not force
                and encoded == gen
                and source_time >= floor
            )
            require(
                cache["allow"] is True
                and cache["priority"] is None
                and cache["delta"] is True
                and cache["image"] is (prior is not None)
                and cache["view"] is (prior is not None)
                and cache["force_fresh"] is force
                and cache["source"] == (prior["seq"] if prior else 0)
                and cache["start"] == source_time
                and cache["encoded"] == encoded
                and cache["fresh"] == gen
                and cache["boundary"] == floor
                and (
                    type(cache["changed"]) is bool if gate else cache["changed"] is None
                )
                and (cache["delta_l1"] is not None) is gate
                and (
                    not gate
                    or (
                        type(cache["delta_l1"]) is float
                        and 0 <= cache["delta_l1"] <= 255
                        and (cache["changed"] or cache["delta_l1"] < 0.2)
                    )
                )
                and o["delta_l1"] == (cache["delta_l1"] if gate else 255.0)
                and last_gen <= gen,
                "different original cache state",
            )
            last_gen = gen
            pass_one, _ = self.eligibility(entry, "reuse")
            require(
                ("handoff" in entry) is pass_one, "unearned or missing second check"
            )
            allowed, checked = (
                self.eligibility(entry, "handoff") if pass_one else (False, None)
            )
            forced = allowed and arm == "F"
            reuse = cache["changed"] is False and not forced
            require(
                entry["eligible"] is allowed
                and entry["forced"] is forced
                and (o["reason"] == "cache") is reuse
                and (not forced or seq == o["seq"] == o["source"]),
                "wrong arm, repeated or displaced forward",
            )
            if allowed:
                q = self.calls[entry["call"]]
                row = self.tl.rows[q["request"]]
                require(
                    q["version"] == row["version"]
                    and q["purpose"] == "verify"
                    and cache["source"] <= q["minimum"],
                    "wrong eligibility owner",
                )
                row["eligible"] += 1
                row["forced"] += int(forced)
                if forced:
                    # The work item is queued before submit returns and before
                    # the worker begins, whichever is observed first.
                    delivered = min(entry["submit_end"], self.workers[seq]["see_start"])
                    fence(row, f"force:{seq}", checked, delivered)
            if reuse:
                require(o["generation"] == encoded, "cache changed generation")
            else:
                require(
                    o["generation"] == gen - int(ns(o["source_start"]) < floor)
                    and self.generation(ns(o["start"])) == gen
                    and o["seq"] == entry["reuse"]["newest"],
                    "wrong generation or lost replacement",
                )
                prior = o
        require(
            len(self.guard_ids)
            == sum(
                e.get("point") in ("reuse", "handoff")
                for e in self.tl.events
                if e["kind"] == "guard"
            ),
            "orphan eligibility",
        )

    def read(self, q, record, rejected):
        end = ns(record["end"])
        seq, source = record["seq"], record["source"]
        gen = self.generation(end)
        o, p = self.observations[seq], self.observations[source]
        k = bisect_right(self.published, (end, len(self.frames))) - 1
        require(
            k >= 0
            and self.published[k][1] == seq
            and end < self.closing
            and ns(record["start"]) == q["start"] <= end <= q["exit"]
            and ns(record["after"]) == q["after"]
            and record["min_seq"] == q["minimum"] < seq
            and o["source"] == p["seq"] == p["source"] == source <= seq
            and p["reason"] == "normal"
            and ns(p["published_at"]) <= ns(o["published_at"])
            and gen
            == record["generation"]
            == o["generation"]
            == p["generation"]
            == o["signal_generation"]
            == p["signal_generation"]
            and ns(record["boundary"])
            == max(q["after"], self.floors[gen])
            <= ns(p["source_start"])
            <= ns(self.frames[seq]["frame_start"])
            and (source <= q["minimum"]) is rejected,
            "stale, unpublished, nonlatest or incorrectly rejected read",
        )
        if rejected:
            require(
                seq not in self.rejections and o["reason"] == "cache",
                "duplicate rejection",
            )
            self.rejections[seq] = q["id"]
        else:
            require(source not in self.uses, "source consumed twice")
            self.uses[source] = q["id"]

    def consumption(self):
        last = rejects = reads = 0
        for k, q in enumerate(self.calls):
            require(
                type(q["id"]) is type(q["minimum"]) is type(q["version"]) is int
                and type(q["after"])
                is type(q["reject_begin"])
                is type(q["reject_end"])
                is int
                and q["id"] == k
                and ordered(last, q["start"], q["exit"], self.closing)
                and 0 <= q["after"] <= q["start"]
                and q["minimum"] >= 0
                and q["reject_begin"]
                == rejects
                <= q["reject_end"]
                <= len(self.j["rejects"]),
                "overlapping or unknown read",
            )
            before = q["start"]
            for r in self.j["rejects"][rejects : q["reject_end"]]:
                self.read(q, r, True)
                require(before <= ns(r["end"]), "reversed rejection chain")
                before = ns(r["end"])
            last, rejects = q["exit"], q["reject_end"]
            i = q["request"]
            if k < 3:
                require(
                    i is q["action"] is q["check"] is None
                    and q["minimum"] == 0
                    and q["purpose"] == "init"
                    and q["version"] == k + 1,
                    "wrong initialization",
                )
            else:
                require(
                    type(i) is int and 0 <= i < len(self.tl.rows), "unknown read owner"
                )
                row = self.tl.rows[i]
                t = row["times"]
                require(
                    q["version"] == row["version"]
                    and q["purpose"] in ("initial", "reread", "draft", "verify")
                    and ordered(
                        t["work"],
                        self.tl.origin + q["after"],
                        self.tl.origin + q["exit"],
                        t["handled"],
                    ),
                    "transferred observation",
                )
                row["calls"].append(k)
            if "read" not in q:
                require(
                    q["disposition"] == "aborted"
                    and q.get("error") in ("TimeoutError", "CancelledError")
                    and not {"frame", "source", "returned", "classified"} & q.keys()
                    and i is not None
                    and self.tl.group(i, "timeout"),
                    "unexplained missing return",
                )
                self.reads.append({"call": k, "valid": False, "strict": False})
                continue
            r = self.j["reads"][reads]
            self.read(q, r, False)
            require(
                q["read"] == reads
                and "error" not in q
                and (q["frame"], q["source"]) == (r["seq"], r["source"])
                and before <= q["exit"] == ns(r["end"])
                and ordered(self.tl.origin + q["exit"], q["returned"], q["classified"]),
                "changed return identity",
            )
            reads += 1
            disposition = "init"
            if i is not None:
                p = self.tl.guard(i, "return", call=k)
                require(
                    ordered(
                        q["returned"],
                        p["at"],
                        p["finished"],
                        q["classified"],
                        t["handled"],
                    ),
                    "missing return disposition",
                )
                if not p["reasons"]:
                    disposition = "available"
                else:
                    disposition = (
                        "cleanup" if q["purpose"] in ("draft", "verify") else "discard"
                    )
            require(q["disposition"] == disposition, "late return incorrectly used")
            valid = disposition == "available" and live(row, q["classified"])
            self.reads.append(
                {
                    "call": k,
                    "valid": valid,
                    "strict": valid and r["seq"] == r["source"],
                    "frame": r["seq"],
                    "source": r["source"],
                    "disposition": disposition,
                }
            )
        require(
            rejects == len(self.j["rejects"]) and reads == len(self.j["reads"]),
            "unassigned raw return",
        )
