"""Post hoc accounting for serial acquisitions on the original capture clock."""

from collections import Counter
from itertools import pairwise

from ..paired.evidence import require
from ..paired.exposure import stamp_ns
from ..transient.report import timing
from .breakdown import CLOCKS, PARTS, durations
from .timeline import LIMIT


def intersect(first, last, start, end):
    return max(0, min(last, end) - max(first, start))


def clocks(row):
    """Return original half-open host intervals for every measured acquisition."""
    values = durations(row["captures"], row["spans"])
    frames = []
    for f, s, v in zip(row["captures"], row["spans"], values, strict=True):
        bounds = [
            stamp_ns(f["start"]),
            *(stamp_ns(s[k]) for k in CLOCKS),
            stamp_ns(f["end"]),
        ]
        periods = dict(zip(PARTS, pairwise(bounds), strict=True))
        require(
            all(v[k] == b - a for k, (a, b) in periods.items()),
            "stage does not match original interval",
        )
        frames.append((bounds[0], bounds[-1], periods))
    return frames


def path(frames, start, seq):
    """Charge all time from ack, including remaining work on a crossing frame."""
    require(type(seq) is int and 1 <= seq <= len(frames), "missing path endpoint")
    i = seq - 1
    a, b, periods = frames[i]
    require(start <= a <= b, "ineligible endpoint")
    earlier = Counter()
    n = 0
    cursor = a
    for left, right, spans in reversed(frames[:i]):
        if right <= start:
            break
        require(right <= cursor, "non-serial capture")
        for phase, (t, u) in spans.items():
            earlier[phase] += intersect(t, u, start, a)
        n += 1
        cursor = left
    capture = {k: end - begin for k, (begin, end) in periods.items()}
    waiting = {k: earlier[k] for k in PARTS}
    gap = a - start - sum(waiting.values())
    require(
        gap >= 0 and gap + sum(waiting.values()) + sum(capture.values()) == b - start,
        "incomplete path",
    )
    return {
        "seq": seq,
        "prior_captures": n,
        "wait_ns": a - start,
        "gap_ns": gap,
        "remaining_ns": waiting,
        "capture_ns": capture,
        "return_ns": b - start,
        "cdp_ns": waiting["cdp"] + capture["cdp"],
        "after_cdp_ns": sum(waiting[k] + capture[k] for k in PARTS[2:]),
    }


def paths(row, events):
    frames = clocks(row)
    out = []
    for w, e in zip(row["windows"], events, strict=True):
        a, b = stamp_ns(w["ack"]), stamp_ns(w["until"])
        active = [
            k
            for left, right, spans in frames
            if left <= a < right
            for k, (s, t) in spans.items()
            if s <= a < t
        ]
        require(len(active) <= 1, "overlapping work at acknowledgment")
        first = next((j + 1 for j, (s, t, _) in enumerate(frames) if a <= s < b), None)
        require(first == e["first_seq"], "different first candidate")
        item = {
            "run": row["run"],
            "index": e["index"],
            "ack_in": active[0] if active else "gap",
            "status": e["first_status"],
            "exposure_ns": b - a,
            "candidate": path(frames, a, first) if first else None,
        }
        for j, key in enumerate(("first_match", "second_match")):
            seq = e["matched"][j] if len(e["matched"]) > j else None
            item[key] = path(frames, a, seq) if seq else None
            require(
                (item[key]["return_ns"] if seq else None) == e[key]
                and (seq is None or item[key]["return_ns"] < b - a),
                "different matching endpoint",
            )
        out.append(item)
    return out


def describe(items, key):
    actual = [e[key] for e in items if e[key] is not None]

    def section(group):
        cdp = sum(x["cdp_ns"] for x in group)
        wall = sum(x["return_ns"] for x in group)
        require(
            wall
            == cdp
            + sum(
                x["after_cdp_ns"]
                + x["gap_ns"]
                + x["remaining_ns"]["entry"]
                + x["capture_ns"]["entry"]
                for x in group
            ),
            "missing host interval",
        )
        return {
            "count": len(group),
            "return_sum_ns": wall,
            "cdp_sum_ns": cdp,
            "prior_captures": dict(Counter(str(x["prior_captures"]) for x in group)),
            "duration_ms": {
                k: timing([x[k + "_ns"] for x in group])
                for k in ("wait", "gap", "return", "cdp", "after_cdp")
            },
            **{
                k + "_ms": {p: timing([x[k + "_ns"][p] for x in group]) for p in PARTS}
                for k in ("remaining", "capture")
            },
        }

    return {
        "missing": len(items) - len(actual),
        "measured": section(actual),
        "late": section([x for x in actual if x["return_ns"] >= LIMIT]),
    }


def diagnostics(rows, events):
    details = {}
    by_arm = {}
    for r in rows:
        if r["kind"] != "pulse":
            continue
        series = paths(r, events[r["run"]])
        details[r["run"]] = series
        by_arm.setdefault(r["arm"], []).extend(series)
    require(
        len(details) == 16
        and set(by_arm) == set("ALVB")
        and all(len(v) == 32 for v in by_arm.values()),
        "missing paths",
    )
    return {
        "events": details,
        "arms": {
            arm: {
                "ack_during": dict(Counter(e["ack_in"] for e in group)),
                **{
                    k: describe(group, k)
                    for k in ("candidate", "first_match", "second_match")
                },
            }
            for arm, group in by_arm.items()
        },
    }
