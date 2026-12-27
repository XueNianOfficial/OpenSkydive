"""Host acquisition stages and pixel deadlines. No inference or policy."""

from collections import Counter
from itertools import pairwise
from re import fullmatch

from ..overlap.disclosure import fields
from ..paired.evidence import require
from ..paired.exposure import stamp_ns
from ..transient.report import timing
from .instrument import CLOCKS
from .timeline import LIMIT, Timeline

PARTS = ("entry", "cdp", "queue", "base64", "jpeg_decode", "rgb", "resume", "finish")


def durations(captures, spans, *, timed=True):
    """Use the same original host timestamps as the uninstrumented producer."""
    clock = Timeline(captures)
    require(
        type(spans) is list and len(spans) == (len(captures) if timed else 0),
        "missing or unexpected stages",
    )
    rows = []
    for i, f in enumerate(captures):
        fields(f, ("seq", "start", "end", "rgb"))
        require(fullmatch("[0-9a-f]{64}", f["rgb"]), "invalid RGB digest")
        a, b = clock.start[i], clock.end[i]
        r = {
            "total": b - a,
            "gap": a - clock.end[i - 1] if i else None,
            "period": a - clock.start[i - 1] if i else None,
        }
        if timed:
            record = spans[i]
            fields(record, ("seq", "jpeg", "bytes", *CLOCKS))
            require(
                type(record["seq"]) is int
                and record["seq"] == i + 1
                and type(record["bytes"]) is int
                and 0 < record["bytes"] < 4_000_000
                and fullmatch("[0-9a-f]{64}", record["jpeg"]),
                "invalid timed record",
            )
            boundaries = [a, *(stamp_ns(record[k]) for k in CLOCKS), b]
            parts = [y - x for x, y in pairwise(boundaries)]
            require(min(parts) >= 0 and sum(parts) == b - a, "invalid stage order")
            r.update(zip(PARTS, parts, strict=True))
            r["after_cdp"] = b - stamp_ns(record["received"])
        rows.append(r)
    return rows


def changes(row, sites):
    """Count all windows, including late, unknown, and wrong first returns.

    A second eligible screenshot is an opportunity to inspect the page again.
    It need not have begun after a model decision (there is no model here).
    """
    frames = row["captures"]
    clock = Timeline(frames)
    labels = [sites[f["rgb"]]["state"] for f in frames]
    windows = row["windows"]
    stop, drained = map(stamp_ns, (row["stop"], row["drained"]))
    require(
        len(windows) == 8
        and 0 < stamp_ns(row["background_at"]) < stamp_ns(windows[0]["begin"])
        and stamp_ns(windows[-1]["until"]) < stop <= drained
        and clock.start[-1] <= stop
        and clock.end[-1] <= drained
        and all(t is None or (type(t) is int and t in (0, 1)) for t in labels),
        "invalid stimulus or drain evidence",
    )
    events = []
    for i, w in enumerate(windows):
        fields(w, ("begin", "ack", "until", "state"))
        begin, a, b = (stamp_ns(w[k]) for k in ("begin", "ack", "until"))
        target = w["state"]
        require(
            type(target) is int
            and target == 1 - i % 2
            and begin <= a < b
            and (not i or begin == stamp_ns(windows[i - 1]["until"])),
            "incorrect stimulus order",
        )
        previous = next(
            (j for j, t in enumerate(clock.start) if t < a < clock.end[j]), None
        )
        first = next((j for j, t in enumerate(clock.start) if a <= t < b), None)
        matches = [
            j
            for j, label in enumerate(labels)
            if a <= clock.start[j] and clock.end[j] < b and label == target
        ]
        status = (
            "no_start"
            if first is None
            else "late"
            if clock.end[first] >= b
            else "unknown"
            if labels[first] is None
            else "current"
            if labels[first] == target
            else "opposite"
        )
        events.append(
            {
                "index": i,
                "exposure": b - a,
                "in_flight": previous is not None,
                "crossing_current": previous is not None and labels[previous] == target,
                "first_seq": first + 1 if first is not None else None,
                "first_status": status,
                "wait": clock.start[first] - a if first is not None else None,
                "matched": [j + 1 for j in matches],
                "first_match": clock.end[matches[0]] - a if matches else None,
                "second_match": clock.end[matches[1]] - a if len(matches) > 1 else None,
                "matching_under_30": sum(clock.end[j] - a < LIMIT for j in matches),
            }
        )
    return events


def summarize(events):
    require(events, "missing windows")
    return {
        "n": len(events),
        "in_flight": sum(e["in_flight"] for e in events),
        "crossing_current": sum(e["crossing_current"] for e in events),
        "first_status": dict(Counter(e["first_status"] for e in events)),
        **{
            key: timing([e[key] for e in events])
            for key in ("exposure", "wait", "first_match", "second_match")
        },
        "matching_under_30": sum(e["matching_under_30"] for e in events),
    }
