"""Rebuild change-level latency, including changes with no usable observation."""

import argparse
import gzip
import itertools
import json
import math
import random
from bisect import bisect_right
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np

from ..relay import APPS

MODES = ("pull", "cast", "video", "canvas")


STATIC_PAIR = ("video", "video_static")
MOTION = (*STATIC_PAIR, "video_area")
CONTRAST = ("video", "video_contrast")
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def script(seed):
    """An unscored warm-up and drain bracket 24 changes with unequal holds."""
    rng = random.Random(seed)
    holds = [40, 80, 160] * 8
    rng.shuffle(holds)
    events = []
    previous = None
    for hold in [350, *holds, 160]:
        app = rng.choice([i for i in range(len(APPS)) if i != previous])
        events.append([app, hold])
        previous = app
    return events


def trial_modes(index, pair_static, motion, contrast):
    if contrast:
        return CONTRAST[::-1] if index % 2 else CONTRAST
    if motion:
        return list(permutations(MOTION))[index % 6]
    if pair_static:
        return STATIC_PAIR[::-1] if index % 2 else STATIC_PAIR
    return [MODES[j] for j in ORDERS[index % 4]]


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def clock_error(t):
    # Minimum RTT at each endpoint, half the apparent drift on each side,
    # plus two 0.1 ms performance.now() ticks. An estimate, not a clock proof.
    require(
        len(t["rtt"]) == 2
        and all(math.isfinite(v) and v >= 0 for v in [*t["rtt"], t["drift"]]),
        "clock",
    )
    return (max(t["rtt"]) + t["drift"]) / 2 + 0.2


def audit_source(t, err):
    """Check transport accounting over the full run, including warm-up and drain."""
    mode = t["mode"]
    log = t["log"]
    paint = log["paint"]
    skipped = t.get("skipped", [])
    require(not skipped or mode in MOTION[1:] + CONTRAST[1:], "unexpected gate")
    require(
        all(type(n) is int and 1 <= n <= len(paint) for n in skipped)
        and skipped == sorted(set(skipped))
        and not set(skipped).intersection(r["id"] for r in t["rows"]),
        "gate order",
    )
    counts = [
        log["posted"],
        log["received"],
        log["drop"],
        t["unknown"],
        t["overwritten"],
        t["repeated"],
    ]
    require(all(type(n) is int and n >= 0 for n in counts), "transport counts")
    if mode in ("pull", "cast"):
        require(not any(counts[:3]), "unexpected post")
        seq = [r["meta"]["source_seq"] for r in t["rows"]]
        require(
            all(type(n) is int and n > 0 for n in seq) and seq == sorted(set(seq)),
            "CDP order",
        )
        return
    require(
        log["posted"] == len(t["rows"]) + sum(counts[3:]) + len(skipped),
        "post accounting",
    )
    if mode == "canvas":
        require(
            log["received"] == 0 and log["posted"] + log["drop"] == len(paint),
            "canvas accounting",
        )
    else:
        require(log["received"] == log["posted"] + log["drop"], "video accounting")
    last_pts = -1
    for row in t["rows"]:
        meta = row["meta"]
        require(
            paint[row["id"] - 1] <= meta["start"] <= meta["ready"] <= row["in"] + err,
            "post chronology",
        )
        pts = meta["pts"]
        if mode == "canvas":
            require(pts == -1, "unexpected PTS")
        else:
            require(math.isfinite(pts) and pts >= 0 and pts > last_pts, "video PTS")
            last_pts = pts


def changes(t):
    log = t["log"]
    sequence = t["sequence"]
    paint = log["paint"]
    first = [e["first"] for e in log["events"]]
    require(
        not log["errors"] and t["mode"] in MODES + MOTION + CONTRAST, "source errors"
    )
    require(
        len(first) == len(sequence) >= 3 and first[0] == 1 and first[-1] <= len(paint),
        "event boundaries",
    )
    require(all(a < b for a, b in itertools.pairwise(first)), "event order")
    require(
        all(math.isfinite(x) and x > 0 for x in paint + [log["end"]]),
        "paint timestamps",
    )
    # Two RAFs can share a quantized tick. Each actual window change must
    # still satisfy the positive hold time validated below.
    require(all(a <= b for a, b in zip(paint, paint[1:] + [log["end"]])), "paint order")
    require(all(0 <= app < len(APPS) and ms > 0 for app, ms in sequence), "stimulus")
    require(
        all(a[0] != b[0] for a, b in itertools.pairwise(sequence)), "unchanged window"
    )
    require(sequence == script(t["seed"]), "script mismatch")
    boundaries = [paint[n - 1] for n in first] + [log["end"]]
    require(
        all(
            stop - start >= hold - 0.001
            for (_, hold), start, stop in zip(sequence, boundaries, boundaries[1:])
        ),
        "short hold",
    )
    err = clock_error(t)
    by_event = [[] for _ in sequence]
    last_id = 0
    last_end = 0
    last_in = 0
    for row in t["rows"]:
        seq = row["id"]
        require(isinstance(seq, int) and last_id < seq <= len(paint), "frame order")
        due = row["in"]
        start = row["start"]
        end = row["end"]
        require(
            math.isfinite(end)
            and paint[seq - 1] - err <= due <= start <= end
            and last_end <= start
            and last_in <= due,
            "frame timing",
        )
        scores = row["scores"]
        require(
            len(scores) == len(APPS) and all(0 <= v <= 1 for v in scores),
            "invalid Reader scores",
        )
        i = bisect_right(first, seq) - 1
        by_event[i].append(row)
        last_id = seq
        last_end = end
        last_in = due
    audit_source(t, err)
    # Skip warm-up and drain. Never match a result from a previous stimulus,
    # even if a later window returns to the same application.
    for i in range(1, len(sequence) - 1):
        rows = by_event[i]
        app, hold = sequence[i]
        start = paint[first[i] - 1]
        stop = paint[first[i + 1] - 1]
        matches = [r for r in rows if int(np.argmax(r["scores"])) == app]
        lag = matches[0]["end"] - start if matches else None
        yield {
            "hold": hold,
            "duration": stop - start,
            "lag": lag,
            "hit": lag is not None and lag + err < stop - start,
            "within30": lag is not None
            and lag + err <= 30
            and lag + err < stop - start,
            "rows": len(rows),
            "correct": len(matches),
            "age": [r["in"] - paint[r["id"] - 1] for r in rows],
            "queue": [r["start"] - r["in"] for r in rows],
            "read": [r["end"] - r["start"] for r in rows],
        }


def percentiles(times):
    if not times:
        return None
    return [round(float(x), 3) for x in np.percentile(times, [50, 95])]


def stats(events):
    return {
        "changes": len(events),
        "hit": sum(e["hit"] for e in events),
        "within30": sum(e["within30"] for e in events),
        "unseen": sum(not e["rows"] for e in events),
        "wrong_only": sum(e["rows"] > 0 and not e["correct"] for e in events),
        "late": sum(e["lag"] is not None and not e["hit"] for e in events),
        "duration_ms": percentiles([e["duration"] for e in events]),
        "first_correct_ms": percentiles(
            [e["lag"] for e in events if e["lag"] is not None]
        ),
    }


def summarize(record):
    config = [record.get(k, False) for k in ("pair_static", "motion", "contrast")]
    require(all(type(x) is bool for x in config) and sum(config) <= 1, "protocol flags")
    modes = tuple(trial_modes(0, *config))
    arms = defaultdict(dict)
    for t in record["trials"]:
        group = arms[t["mode"]]
        require(t["seed"] not in group, "duplicate layout")
        group[t["seed"]] = t
    require(set(arms) == set(modes), "missing arm")
    expected = []
    for i in range(len(arms[modes[0]])):
        order = trial_modes(i, *config)
        expected.extend(
            ((28501 if record.get("contrast") else 27501) + i, mode) for mode in order
        )
    require(
        [(t["seed"], t["mode"]) for t in record["trials"]] == expected, "layout order"
    )
    reference = {s: t["sequence"] for s, t in arms[modes[0]].items()}
    report = {}
    for mode in modes:
        group = arms[mode]
        require(
            {s: t["sequence"] for s, t in group.items()} == reference,
            "unpaired layouts",
        )
        layouts = {s: list(changes(t)) for s, t in group.items()}
        events = [e for values in layouts.values() for e in values]
        report[mode] = dict(
            **stats(events),
            by_hold={
                str(h): stats([e for e in events if e["hold"] == h])
                for h in sorted({e["hold"] for e in events})
            },
            within30_by_seed={str(s): stats(v)["within30"] for s, v in layouts.items()},
            clock_error_max_ms=round(max(map(clock_error, group.values())), 4),
            rows=sum(e["rows"] for e in events),
            all_rows=sum(len(t["rows"]) for t in group.values()),
            all_skipped=sum(len(t.get("skipped", [])) for t in group.values()),
            correct=sum(e["correct"] for e in events),
            **{
                k + "_ms": percentiles([x for e in events for x in e[k]])
                for k in ("age", "queue", "read")
            },
            **{
                "all_" + k: sum(t[k] for t in group.values())
                for k in ("overwritten", "unknown", "repeated")
            },
            **{
                "all_" + k: sum(t["log"][k] for t in group.values())
                for k in ("posted", "drop", "received")
            },
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with gzip.open(args.archive, "rt", encoding="utf-8") as f:
        print(json.dumps(summarize(json.load(f)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
