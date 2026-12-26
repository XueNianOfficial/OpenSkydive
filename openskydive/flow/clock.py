"""Offline 100 ms dwell diagnostics on archived Reader outputs, no motor calls."""

import argparse
import gzip
import itertools
import json
import math
from bisect import bisect_right
from pathlib import Path

import numpy as np

from .metrics import changes, clock_error, percentiles, require

DWELL = 100
CLOCKS = ("pts", "in", "end", "fixed30", "fixed60")
DATA = Path(__file__).resolve().parents[2] / "research" / "flow"


def first_hits(predictions, times):
    """One proposal per continuous predicted foreground. No event labels or IDs."""
    active = None
    fired = False
    result = []
    for index, (app, now) in enumerate(zip(predictions, times, strict=True)):
        if active != app:
            active = app
            start = now
            fired = False
        if not fired and now - start >= DWELL - 1e-7:
            result.append(index)
            fired = True
    return result


def clocks(rows):
    pts = [r["meta"]["pts"] / 1000 for r in rows]
    require(
        all(math.isfinite(t) for t in pts)
        and all(a < b for a, b in itertools.pairwise(pts)),
        "non-increasing or non-finite video timestamps",
    )
    return {
        "pts": pts,
        "in": [r["in"] for r in rows],
        "end": [r["end"] for r in rows],
        "fixed30": [i * 1000 / 30 for i in range(len(rows))],
        "fixed60": [i * 1000 / 60 for i in range(len(rows))],
    }


def trial(t):
    require(t["mode"] == "video", "expected video arm")
    list(changes(t))  # validate ordering, calibration, Reader scores and timestamps
    rows = t["rows"]
    prediction = [int(np.argmax(r["scores"])) for r in rows]
    times = clocks(rows)
    hits = {k: first_hits(prediction, values) for k, values in times.items()}

    # Only the offline scorer joins instrumentation IDs and actual change times.
    log = t["log"]
    first = [e["first"] for e in log["events"]]
    paint = [log["paint"][r["id"] - 1] for r in rows]
    event = [bisect_right(first, r["id"]) - 1 for r in rows]
    keep = {i for i, e in enumerate(event) if 0 < e < len(first) - 1}
    intervals = []
    for i in sorted(keep):
        if i - 1 not in keep:
            continue
        gap = rows[i]["id"] - rows[i - 1]["id"]
        queue = [r["start"] - r["in"] for r in rows[i - 1 : i + 1]]
        intervals.append(
            {
                "gap": gap,
                "queue_shift": abs(queue[1] - queue[0]),
                "paint": paint[i] - paint[i - 1],
                **{k: v[i] - v[i - 1] for k, v in times.items()},
            }
        )
    # Match firing indices on the same predictions to isolate clock error.
    reference = set(first_hits(prediction, paint)) & keep
    observed = {
        k: (
            len(reference),
            len(reference.intersection(v)),
            len((set(v) & keep) - reference),
        )
        for k, v in hits.items()
    }
    events = []
    error = clock_error(t)
    for e in range(1, len(first) - 1):
        start, stop = (log["paint"][first[j] - 1] for j in (e, e + 1))
        target = t["sequence"][e][0]
        threshold = start + DWELL
        seen = [i for i in sorted(keep) if event[i] == e]
        ideal = next((i for i in seen if paint[i] >= threshold - 1e-7), None)
        result = {
            "due": threshold < stop,
            "unseen": not seen,
            "sample": ideal is not None,
        }
        for k, output in hits.items():
            local = [i for i in output if event[i] == e]
            proposal = {}
            if local:
                i = local[0]
                ready = rows[i]["end"]
                proposal = {
                    "wrong": prediction[i] != target,
                    "early": paint[i] < threshold - 1e-7,
                    "exact": i == ideal and prediction[i] == target,
                    "on_time": ready + error < stop,
                    "late": ready - error >= stop,
                    "lag": ready - threshold,
                    "extra": len(local) - 1,
                }
            result[k] = proposal
        events.append(result)
    return intervals, observed, events


def errors(intervals):
    return {
        "n": len(intervals),
        "paint_ms": percentiles([x["paint"] for x in intervals]),
        "interval_ms": {k: percentiles([x[k] for x in intervals]) for k in CLOCKS},
        "abs_error_ms": {
            k: percentiles([abs(x[k] - x["paint"]) for x in intervals]) for k in CLOCKS
        },
    }


def score(events, observed, k):
    due = [e[k] for e in events if e["due"]]
    valid = [p for p in due if p and not p["wrong"] and not p["early"]]
    return {
        "reference_firings": sum(o[k][0] for o in observed),
        "same_sample": sum(o[k][1] for o in observed),
        "other_samples": sum(o[k][2] for o in observed),
        "wait_false": sum(not e["due"] and bool(e[k]) for e in events),
        "missing": sum(not p for p in due),
        "early": sum(p["early"] for p in due if p),
        "wrong": sum(p["wrong"] for p in due if p),
        "exact": sum(p["exact"] for p in valid),
        "timely_exact": sum(p["exact"] and p["on_time"] for p in valid),
        "timely": sum(p["on_time"] for p in valid),
        "late_or_uncertain": sum(not p["on_time"] for p in valid),
        "late": sum(p["late"] for p in valid),
        "ready_lag_ms": percentiles([p["lag"] for p in valid]),
        "extra": sum(e[k]["extra"] for e in events if e[k]),
    }


def diagnose(record):
    trials = [t for t in record["trials"] if t["mode"] == "video"]
    require(
        trials and len({t["seed"] for t in trials}) == len(trials),
        "missing or duplicate video runs",
    )
    intervals, observed, events = [], [], []
    for t in trials:
        i, o, e = trial(t)
        intervals.extend(i)
        observed.append(o)
        events.extend(e)
    return {
        "threads": record.get("threads"),  # the initial archive predates this field
        "layouts": len(trials),
        "dwell_ms": DWELL,
        "all": errors(intervals),
        "skipped_paints": errors([i for i in intervals if i["gap"] > 1]),
        "queue_shift_5ms": errors([i for i in intervals if i["queue_shift"] >= 5]),
        "changes": len(events),
        "due": sum(e["due"] for e in events),
        "due_no_sample": sum(e["due"] and not e["sample"] for e in events),
        "unseen": sum(e["unseen"] for e in events),
        "results": {k: score(events, observed, k) for k in CLOCKS},
    }


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return diagnose(json.load(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path, nargs="*")
    args = p.parse_args()
    paths = args.archives or [DATA / k / "video.json.gz" for k in ("one", "four")]
    print(json.dumps([read(path) for path in paths], indent=2, allow_nan=False))
