"""Count real work once, including in-flight and discarded results. Times are integer ns."""

from bisect import bisect_right
from collections import Counter
from itertools import pairwise

from . import MS, require
from .ledger import ns
from .timeline import one, ordered


def cpu(receipt, t0):
    start, stop = receipt["samples"]
    final = receipt["final"]
    require(
        receipt["status"] == 0
        and receipt["member"] is True
        and receipt["closed"] is True
        and receipt["limits"] == 0x2000
        and receipt["forced_exit"] is False
        and ordered(
            receipt["created"],
            receipt["assigned"],
            receipt["resumed"],
            start["before"],
            start["after"],
            stop["before"],
            stop["after"],
            receipt["exited"],
            final["before"],
            final["after"],
        )
        and final["active"] == 0
        and final["terminated"] == 0
        and all(
            0 < sample["active"] <= sample["total"] and sample["terminated"] == 0
            for sample in (start, stop)
        )
        and 2 <= start["total"] <= stop["total"] <= final["total"]
        and all(ordered(0, start[k], stop[k], final[k]) for k in ("user", "kernel")),
        "missing job containment, exit, natural drain or CPU clocks",
    )
    errors = [
        [sample[k] - target for k in ("before", "after")]
        for sample, target in ((start, t0), (stop, t0 + 10_000 * MS))
    ]

    def total(sample):
        return (sample["user"] + sample["kernel"]) * 100

    return {
        "cpu": total(stop) - total(start),
        "lifetime_cpu": total(final),
        "cpu_parts": [(stop[k] - start[k]) * 100 for k in ("user", "kernel")],
        "lifetime_parts": [final[k] * 100 for k in ("user", "kernel")],
        "endpoint_errors": errors,
        "endpoints_ok": all(abs(value) <= 5 * MS for pair in errors for value in pair),
        "job_processes": final["total"],
        "lifetime": final["after"] - receipt["created"],
        "startup": t0 - receipt["created"],
        "shutdown": final["after"] - t0 - 10_000 * MS,
    }


def intervals(spans):
    total = union = 0
    right = None
    for start, end in sorted(spans):
        require(ordered(start, end), "reversed work interval")
        total += end - start
        if right is None:
            right = start
        union += max(0, end - max(right, start))
        right = max(right, end)
    return {"sum": total, "union": union}


def segments(t0, rows, periods):
    limits = [t0, *(row["times"]["d"] for row in rows), t0 + 10_000 * MS]
    result = [0] * 21
    extra = Counter()
    for start, end in periods:
        k = bisect_right(limits, start) - 1
        if k < 0:
            extra["pre"] += 1
            extra["cross_in"] += int(end is not None and end >= t0)
        elif k >= len(result):
            extra["post"] += 1
        elif end is None:
            extra["unreturned"] += 1
        else:
            result[k] += 1
            extra["cross_out"] += int(end >= limits[-1])
    require(
        sum(result) == sum(t0 <= a < limits[-1] and b is not None for a, b in periods),
        "segmentation disagreement",
    )
    return {"segments": result, "count": sum(result), "all": len(periods), **extra}


def workload(tl, vision, models):
    result = {}
    captures = [(f["start_ns"], f["end_ns"]) for f in vision.frames.values()]
    result["capture"] = segments(tl.t0, tl.rows, captures)
    real = [o for o in vision.observations.values() if o["reason"] == "normal"]
    cycles = 0
    last = 0
    for record, o in zip(models["reader"], real, strict=True):
        scope = one(record["affinity"], "wrong Reader scope count")
        require(
            record["seq"] == o["seq"]
            and scope["threads"] == record["before_class"] == record["after_class"] == 1
            and scope["original"] == scope["restored"] == [16, 16]
            and scope["active"] == scope["on_return"] == [0, 16]
            and type(record["same_processor"]) is bool
            and record["cycles"] > 0
            and ordered(
                last,
                tl.clock(o["start"]),
                record["worker"],
                scope["start"],
                scope["bound_at"],
                record["start"],
                record["end"],
                scope["returned_at"],
                scope["end"],
                record["returned"],
                tl.clock(o["end"]),
            ),
            "uncovered, misplaced or unrestored Reader call",
        )
        last = record["returned"]
        cycles += record["cycles"]
    result["cycles"] = cycles
    periods = []
    for name, calls in models.items():
        slices = [(m["start"], m["end"]) for m in calls]
        periods.extend(slices)
        result[name] = {**segments(tl.t0, tl.rows, slices), **intervals(slices)}
    result["all_model_intervals"] = intervals(periods)
    return result


def paints(tl, evidence, numeric):
    changed = set(numeric["draw_changes"])
    frames = evidence["captures"]
    result = []
    draws = evidence["draws"]
    for current, following in pairwise([*draws, None]):
        if current["id"] not in changed or current["action"] is None:
            continue
        close = tl.rows[2 * current["slot"]]["times"]["close"]
        stop = min(close, following["start"]) if following else close
        start = current["ack"]
        covered = [
            f["seq"] for f in frames if start <= f["start_ns"] and f["end_ns"] < stop
        ]
        result.append(
            {
                "draw": current["id"],
                "action": current["action"],
                "ack": start,
                "stop": stop,
                "nonpositive": start >= stop,
                "cross_slot": start >= close,
                "frames": covered,
            }
        )
    return result


def candidates(q, vision, changed):
    keys = [
        f["seq"]
        for f in vision.frames.values()
        if f["seq"] > q["minimum"]
        and ns(f["frame_start"]) >= q["after"]
        and ns(f["frame_end"]) <= q["exit"]
    ]
    after_entry = [k for k in keys if vision.frame_ends[k - 1] >= q["start"]]
    publications = []
    for key in keys:
        o = vision.observations.get(key)
        if o is None or o["source"] != key or "published_at" not in o:
            continue
        at = ns(o["published_at"])
        gen = vision.generation(max(q["start"], at))
        if (
            at <= q["exit"]
            and at < vision.closing
            and o["generation"] == o["signal_generation"] == gen
            and ns(o["source_start"]) >= max(q["after"], vision.floors[gen])
        ):
            publications.append(key)
    different = sorted(changed.intersection(keys))
    signals = sorted(changed.intersection(publications))
    read = vision.reads[q["id"]]
    return {
        "call": q["id"],
        "purpose": q["purpose"],
        "action": q["action"],
        "check": q["check"],
        "first": keys[0] if keys else None,
        "first_after": after_entry[0] if after_entry else None,
        "first_real": publications[0] if publications else None,
        "changes": different,
        "published_changes": signals,
        "gap": bool(different and not signals),
        "published_not_used": bool(signals and q.get("source") not in signals),
        "used": q.get("source"),
        "effective_source": q.get("source") if read["valid"] else None,
        "strict": read["strict"],
        "valid": read["valid"],
        "effective": q["exit"] if read["valid"] else None,
        "use": q["disposition"],
    }


def attribution(vision, changed):
    entries = {e["entry_seq"]: e for e in vision.entries}
    assigned = {o["seq"]: o["entry_seq"] for o in vision.observations.values()}
    rejections = vision.rejections
    rows = []
    for seq in vision.frames:
        entry = entries.get(seq)
        read = vision.uses.get(seq)
        category = entry["category"] if entry else None
        call = entry["call"] if entry else None
        o = vision.observations.get(seq)
        real = o is not None and o["source"] == seq
        rejected = rejections.get(seq)
        item = {
            "seq": seq,
            "entry": assigned.get(seq),
            "category": category,
            "call": call,
            "different": seq in changed,
            "unencoded": o is None,
            "replaced": bool(entry and entry["result"] != seq),
            "original_reuse": bool(entry and entry["cache"]["changed"] is False),
            "eligible": bool(entry and entry["eligible"]),
            "forced": bool(entry and entry["forced"]),
            "actual_cache": bool(o and not real),
            "real": real,
            "published": bool(o and "published_at" in o),
            "source_read": read,
            "rejected": rejected,
            "same_reject": call is not None and call == rejected,
            "other_reject": rejected is not None and rejected != call,
            "same_read": call is not None and read == call,
            "later_read": read is not None and (call is None or read > call),
            "unread": read is None,
        }
        if call is not None:
            q = vision.calls[call]
            item.update(
                request=q["request"],
                action=q["action"],
                purpose=q["purpose"],
                check=q["check"],
            )
        rows.append(item)
    return rows


def rejection_details(vision):
    result = []
    indexed = {e["entry_seq"]: e for e in vision.entries}
    for r in vision.j["rejects"]:
        seq = r["seq"]
        q = vision.calls[vision.rejections[seq]]
        entry = indexed[seq]
        require(
            entry["result"] == seq and entry["cache"]["changed"] is False,
            "rejected cache was not the original same-frame result",
        )
        following = vision.frames.get(seq + 1)
        stamp = ns(r["end"])
        result.append(
            {
                "frame": seq,
                "call": q["id"],
                "action": q["action"],
                "check": q["check"],
                "request": q["request"],
                "rejected": stamp,
                "source": r["source"],
                "marked_call": entry["call"],
                "category": entry["category"],
                "entry_to_reject": stamp - entry["entry"],
                "result": q.get("source"),
                "reject_to_return": q["exit"] - stamp if "read" in q else None,
                "reject_to_valid": q["exit"] - stamp
                if vision.reads[q["id"]]["valid"]
                else None,
                "missing": q.get("error"),
                "use": q["disposition"],
                "next_start": ns(following["frame_start"]) - stamp
                if following
                else None,
                "next_return": ns(following["frame_end"]) - stamp
                if following
                else None,
            }
        )
    return result


def analyze(tl, evidence, vision, numeric, receipt):
    return measure(tl, evidence, vision, numeric, cpu(receipt, tl.t0))


def measure(tl, evidence, vision, numeric, resources):
    """The private Job receipt and the disclosed component sums have separate checks."""
    work = workload(tl, vision, evidence["models"])
    draws = paints(tl, evidence, numeric)
    changed = set(numeric["changed"])
    windows = [candidates(q, vision, changed) for q in vision.calls]
    checks = [w for w in windows if w["purpose"] == "verify"]
    for row in tl.rows:
        for k in row["calls"]:
            w = windows[k]
            if w["purpose"] != "initial":
                continue
            if w["first"] is not None:
                row["times"]["first_capture"] = vision.frames[w["first"]]["end_ns"]
            if w["first_real"] is not None:
                signal = vision.observations[w["first_real"]]["published_at"]
                row["times"]["first_signal"] = tl.clock(signal)
    cost = {
        **resources,
        "reader": work["reader"]["count"],
        "capture": work["capture"]["count"],
        "paint_changes": len(draws),
        "uncovered": sum(not d["frames"] for d in draws),
        "checks": len(checks),
        "changed_checks": sum(bool(w["changes"]) for w in checks),
        "unpublished": sum(w["gap"] for w in checks),
        "distinct_changes": len({seq for w in checks for seq in w["changes"]}),
        "distinct_published": len(
            {seq for w in checks for seq in w["published_changes"]}
        ),
        "gap_frames": len({seq for w in checks if w["gap"] for seq in w["changes"]}),
        "published_not_used": sum(w["published_not_used"] for w in checks),
        "cleanup": sum(w["use"] == "cleanup" for w in checks),
        "strict": sum(w["strict"] for w in checks),
        "effective": sum(w["valid"] for w in checks),
    }
    return {
        "cost": cost,
        "work": work,
        "draws": draws,
        "windows": windows,
        "frames": attribution(vision, changed),
        "rejections": rejection_details(vision),
    }
