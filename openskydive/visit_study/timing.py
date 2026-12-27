"""Same-request host intervals. Durations in the archive use integer nanoseconds."""

from itertools import pairwise
from statistics import median

from ..paired.evidence import require
from ..stripe_study.timing import p95
from .plan import DEADLINE

FRAME_PARTS = (
    "cdp",
    "decode",
    "prepare",
    "forward",
    "pool",
    "deliver",
    "locate",
)
PARTS = (
    "to_B",
    *("B_" + k for k in FRAME_PARTS),
    "B_to_issue",
    "dispatch",
    "sent_to_wait",
    "wait",
    "wait_to_V",
    *("V_" + k for k in FRAME_PARTS),
    "V_to_effect",
    "effect",
    "after_effect",
)


def intervals(q):
    start, issue, sent = q["query_start"], q["issue"], q["sent"]
    b, v = q["B"]["times"], q["V"]["times"]
    call = q["effect"]
    dispatched = issue is not None
    complete = call["times"][1] if call else None
    accept = complete if call and call["verdict"] == "accept" else None
    if dispatched:
        stamps = [start, *b, issue, sent, *q["settle"], *v, *call["times"], q["end"]]
        parts = dict(zip(PARTS, (y - x for x, y in pairwise(stamps)), strict=True))
    else:
        parts = dict.fromkeys(PARTS)
        parts["to_B"] = b[0] - start
        for name, values in (("B", b), ("V", v)):
            for k, (x, y) in zip(FRAME_PARTS, pairwise(values), strict=True):
                parts[name + "_" + k] = y - x
    parts["omitted_to_V"] = None if dispatched else v[0] - b[-1]
    parts["after_omission"] = None if dispatched else q["end"] - v[-1]
    measured = [d for d in parts.values() if d is not None]
    require(
        min(measured) >= 0 and sum(measured) == q["end"] - start,
        "request intervals do not cover the clock",
    )
    return {
        "query_to_issue": issue - start if dispatched else None,
        "query_to_accept": accept - start if accept is not None else None,
        "query_to_effect_return": complete - start if complete is not None else None,
        "issue_to_sent": sent - issue if dispatched else None,
        "issue_to_accept": accept - issue if accept is not None else None,
        "sent_to_V_start": v[0] - sent if dispatched else None,
        "sent_to_V_return": v[2] - sent if dispatched else None,
        "sent_to_V_ready": v[6] - sent if dispatched else None,
        "sent_to_accept": accept - sent if accept is not None else None,
        "query_to_end": q["end"] - start,
        "B_capture": b[2] - b[0],
        "V_capture": v[2] - v[0],
        "B_reader": b[6] - b[2],
        "V_reader": v[6] - v[2],
        **{"part_" + k: d for k, d in parts.items()},
    }


def distribution(values):
    observed = [v for v in values if v is not None]
    require(all(type(v) is int and v >= 0 for v in observed), "invalid interval")
    return {
        "n": len(values),
        "measured": len(observed),
        "under_30_ms": sum(v < DEADLINE for v in observed),
        "min": min(observed) / 1e6 if observed else None,
        "p50": median(observed) / 1e6 if observed else None,
        "p95": float(p95(observed) / 1_000_000) if observed else None,
        "max": max(observed) / 1e6 if observed else None,
    }


def summarize(rows):
    return {k: distribution([r[k] for r in rows]) for k in rows[0]} if rows else {}


def report(episodes):
    timed = [
        (row["spec"], q, intervals(q)) for row in episodes for q in row["requests"]
    ]
    cells = {"all": summarize([d for _, _, d in timed])}
    for i in (1, 2):
        cells[f"request_{i}"] = summarize([d for _, q, d in timed if q["index"] == i])
        cells[f"wave_{i}"] = summarize([d for s, _, d in timed if s["wave"] == i])
        for goal in ("B", "C"):
            cells[f"{goal}/{i}"] = summarize(
                [d for s, q, d in timed if s["goal"] == goal and q["index"] == i]
            )
    return {
        "requests": cells,
        "episodes": {
            key: distribution(
                [
                    r["end"] - r["start"]
                    for r in episodes
                    if key in ("all", r["spec"]["goal"])
                ]
            )
            for key in ("all", "B", "C")
        },
    }
