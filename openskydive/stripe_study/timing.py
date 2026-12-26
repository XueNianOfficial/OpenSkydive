"""Reconstruct elapsed time, overlapping forwards and the registered paired decision."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import pairwise
from statistics import median

from ..duplex.device_overlap_audit import typed_equal
from ..online.affinity import FULL
from ..overlap.disclosure import fields
from ..paired.evidence import require
from .design import CANDIDATES, ROUNDS
from .workers import threads

MS = 1_000_000
POINTS = ("start", "bound_at", "model_start", "model_end", "returned_at", "end")


def stamps(values):
    require(
        all(type(t) is int and t >= 0 for t in values) and values == sorted(values),
        "timestamps must be ordered integer nanoseconds",
    )


def scope(w):
    fields(
        w,
        (
            *POINTS,
            "threads",
            "original",
            "active",
            "on_return",
            "restored",
            "before_class",
            "after_class",
            "same_processor",
            "cycles",
        ),
    )
    stamps([w[k] for k in POINTS])
    require(
        w["model_end"] > w["model_start"]
        and all(
            typed_equal(w[k], 1) for k in ("threads", "before_class", "after_class")
        )
        and type(w["same_processor"]) is bool
        and type(w["cycles"]) is int
        and w["cycles"] > 0
        and all(typed_equal(w[k], FULL) for k in ("original", "restored"))
        and all(typed_equal(w[k], [0, 16]) for k in ("active", "on_return")),
        "invalid class, restoration or clock",
    )


def segments(record):
    t = record["times"]
    require(type(t) is list and len(t) == 6, "incomplete handoff")
    stamps(t)
    ws = record["workers"]
    n = threads(record["arm"])
    require(
        type(ws) is list and len(ws) == (4 if record["arm"] == "S4" else n),
        "wrong worker count",
    )
    events = Counter()
    for w in ws:
        scope(w)
        require(
            t[2] <= w["start"] < w["end"] <= t[3], "worker outside forward interval"
        )
        events[w["model_start"]] += 1
        events[w["model_end"]] -= 1
    if n == 1:
        require(
            all(a["end"] <= b["start"] for a, b in pairwise(ws)),
            "serial scopes overlapped",
        )
    by_count = [0] * 5
    count = 0
    prev = t[2]
    for at in sorted(events):
        by_count[count] += at - prev
        count += events[at]
        require(0 <= count <= n, "impossible model overlap")
        prev = at
    by_count[0] += t[3] - prev
    total = sum(w["model_end"] - w["model_start"] for w in ws)
    require(
        count == 0
        and sum(by_count) == t[3] - t[2]
        and total == sum(i * v for i, v in enumerate(by_count)),
        "inconsistent union",
    )
    union = sum(by_count[1:])
    costs = dict(
        zip(
            ("queue", "resize", "forward", "pool", "return"),
            (b - a for a, b in pairwise(t)),
            strict=True,
        )
    )
    return {
        "call": t[-1] - t[0],
        **costs,
        "model_sum": total,
        "model_union": union,
        "non_model_in_forward": by_count[0],
        "parallel": sum(by_count[2:]),
        "full_width": by_count[n],
        "before_first_model": min(events) - t[2],
        "after_last_model": t[3] - max(events),
        "scope_overhead_sum": sum(w["end"] - w["start"] for w in ws) - total,
    }


def p95(samples):
    values = sorted(samples)
    i, r = divmod((len(values) - 1) * 19, 20)
    return values[i] + Fraction(r, 20) * (values[i + 1] - values[i]) if r else values[i]


def summary(values):
    return {"p50": float(median(values) / MS), "p95": float(p95(values) / MS)}


def times(calls):
    """Input indexed by (round, RGB). Include warmups only when explicitly supplied."""
    segments_by_field = defaultdict(list)
    cycles = 0
    same = 0
    per = defaultdict(list)
    for call in calls.values():
        for field, v in segments(call).items():
            segments_by_field[field].append(v)
        for i, w in enumerate(call["workers"]):
            cycles += w["cycles"]
            same += int(w["same_processor"])
            per[i].append(w["model_end"] - w["model_start"])
    elapsed = segments_by_field["call"]
    return {
        "calls": len(elapsed),
        "under_30_ms": sum(v < 30 * MS for v in elapsed),
        "cycles": cycles,
        "forwards": sum(map(len, per.values())),
        "same_processor": same,
        "stage_ms": {k: summary(v) for k, v in segments_by_field.items()},
        "stripe_ms": [summary(v) for v in per.values()],
        "peak_call_ns": max(elapsed),
        "peak_key": list(max(calls, key=lambda k: duration(calls[k]))),
        "full_width_calls": sum(v > 0 for v in segments_by_field["full_width"]),
    }


def duration(call):
    return call["times"][-1] - call["times"][0]


def paired(samples, h, a, h_cycles, a_cycles):
    expected = {(r, key) for r in range(ROUNDS) for key in samples}
    require(
        expected
        and expected == h.keys() == a.keys()
        and all(type(v) is int and v > 0 for v in (h_cycles, a_cycles)),
        "incomplete paired timing",
    )
    delta = {k: duration(a[k]) - duration(h[k]) for k in h}
    image = {key: median([delta[r, key] for r in range(ROUNDS)]) for key in samples}
    grouped = defaultdict(list)
    for key, v in image.items():
        grouped[str(samples[key]["layout"])].append(v)
    d = median(image.values())
    tail = p95(list(map(duration, a.values()))) - p95(list(map(duration, h.values())))
    failures = []
    if d > -MS:
        failures.append("paired_median")
    if any(median(xs) >= 0 for xs in grouped.values()):
        failures.append("layout")
    if tail > -MS // 2:
        failures.append("p95")
    if 4 * a_cycles > 9 * h_cycles:
        failures.append("cycles")
    return {
        "median_image_delta_ms": d / MS,
        "p95_delta_ms": float(tail / MS),
        "cycles_ratio": a_cycles / h_cycles,
        "images_faster_tied_slower": [
            sum(v < 0 for v in image.values()),
            sum(v == 0 for v in image.values()),
            sum(v > 0 for v in image.values()),
        ],
        "layout_median_ms": {k: median(xs) / MS for k, xs in sorted(grouped.items())},
        "round_median_ms": [
            median(v for (i, k), v in delta.items() if r == i) / MS
            for r in range(ROUNDS)
        ],
        "failures": failures,
    }


def select(contrasts, equivalent):
    require(
        all(
            a in contrasts and type(equivalent.get(a)) is bool
            for a in (*CANDIDATES, "H")
        ),
        "missing candidate checks",
    )
    qualified = [
        a
        for a in CANDIDATES
        if equivalent["H"] and equivalent[a] and not contrasts[a]["failures"]
    ]
    winner = "H"
    if qualified:
        best = min(
            Fraction(str(contrasts[a]["median_image_delta_ms"])) for a in qualified
        )
        winner = min(
            (
                a
                for a in qualified
                if Fraction(str(contrasts[a]["median_image_delta_ms"]))
                <= best + Fraction(1, 4)
            ),
            key=threads,
        )
    return {
        "qualified": qualified,
        "next_trial": winner,
        "reference_valid": equivalent["H"],
    }
