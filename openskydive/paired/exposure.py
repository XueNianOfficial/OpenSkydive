"""Pair transient windows by design and describe sensitivity to unequal exposure."""

import argparse
from collections import Counter
from decimal import Decimal

from ..relay.evaluate import percentiles
from .archive import ARCHIVE, archived
from .evidence import digest, load, require, write
from .pulse_audit import verify_pulse_design

MAX_GAP_NS = 1_500_000


def stamp_ns(value):
    """Preserve recorded precision at the inclusive 1.5 ms boundary."""
    require(type(value) in (int, float), "non-numeric timestamp")
    ns = Decimal(str(value)) * 1_000_000
    require(ns.is_finite() and ns == int(ns), "invalid timestamp precision")
    return int(ns)


def pairs(manifest, rows, events):
    design = verify_pulse_design(manifest)
    lookups = {(e["run"], e["index"]): e for e in events}
    require(len(lookups) == len(events) == len(design) * 8, "event identity")
    for row, item in zip(rows, design, strict=True):
        require(all(row[k] == v for k, v in item.items()), "wrong pair order")
        require(
            len(row["windows"]) == 8
            and all((row["run"], i) in lookups for i in range(8)),
            "missing window",
        )
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        require(
            a["seed"] == b["seed"]
            and a["duration_ms"] == b["duration_ms"]
            and {a["mode"], b["mode"]} == {"paced", "priority"},
            "different design cells",
        )
        x, y = sorted((a, b), key=lambda r: r["mode"])
        for i, (w, v) in enumerate(zip(x["windows"], y["windows"], strict=True)):
            require(w["state"] == v["state"] == 1 - i % 2, "unpaired state")
            spans = [stamp_ns(t["until"]) - stamp_ns(t["ack"]) for t in (w, v)]
            require(min(spans) > 0, "nonpositive exposure")
            dx, dy = [lookups[(row["run"], i)] for row in (x, y)]
            for r, window, event in ((x, w, dx), (y, v, dy)):
                require(
                    event["strict"] == window["matched"]
                    and event["busy"] is window["busy"]
                    and event["run"] == r["run"],
                    "changed window evidence",
                )
            yield {
                "seed": x["seed"],
                "nominal_ms": x["duration_ms"],
                "first": a["mode"],
                "runs": [x["run"], y["run"]],
                "index": i,
                "exposure_ns": spans,
                "gap_ns": spans[1] - spans[0],
                "included": abs(spans[1] - spans[0]) <= MAX_GAP_NS,
                "both_busy": dx["busy"] and dy["busy"],
                "strict": [e["strict"] is not None for e in (dx, dy)],
                "pixel": [e["visible"] is not None for e in (dx, dy)],
                "miss": [w["miss"], v["miss"]],
            }


def endpoints(items, key):
    counts = Counter(tuple(p[key]) for p in items)
    both = counts[True, True]
    lost, gained = counts[True, False], counts[False, True]
    return {
        "paced": both + lost,
        "priority": both + gained,
        "both": both,
        "paced_only": lost,
        "priority_only": gained,
        "neither": counts[False, False],
        "priority_minus_paced": gained - lost,
    }


def describe(items):
    return {
        "pairs": len(items),
        "both_busy": sum(e["both_busy"] for e in items),
        "absolute_gap_ms_p50_p95": percentiles([abs(e["gap_ns"]) / 1e6 for e in items])
        if items
        else None,
        "strict": endpoints(items, "strict"),
        "pixel": endpoints(items, "pixel"),
        "by_seed": {
            str(seed): {
                "pairs": len(group := [p for p in items if p["seed"] == seed]),
                "strict": endpoints(group, "strict"),
                "pixel": endpoints(group, "pixel"),
            }
            for seed in sorted({p["seed"] for p in items})
        },
    }


def sensitivity(name):
    meta, rows, scores = archived(name)
    manifest = meta["manifest"]
    items = list(pairs(manifest, rows, scores["events"]))
    result = {}
    for ms in sorted({p["nominal_ms"] for p in items}):
        section = [p for p in items if p["nominal_ms"] == ms]
        result[str(ms)] = {
            "all": describe(section),
            "matched": describe([p for p in section if p["included"]]),
            "excluded": describe([p for p in section if not p["included"]]),
        }
    return {
        "definition": "Post hoc. Ordered [paced, priority]; same seed, duration, pair and window. Pixel includes crossing captures. Prediction time only.",
        "archive_sha256": digest(ARCHIVE / f"{name}.jsonl.gz"),
        "timer": rows[0].get("timer", "legacy_asyncio"),
        "max_absolute_gap_ns": MAX_GAP_NS,
        "results": result,
        "windows": items,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+")
    for name in parser.parse_args().ids:
        data = sensitivity(name)
        file = ARCHIVE / f"{name}-exposure.json"
        if file.exists():
            require(load(file) == data, "exposure report changed")
        else:
            write(file, data)
        for ms, value in data["results"].items():
            for group in ("all", "matched", "excluded"):
                d = value[group]
                print(name, ms, group, d["pairs"], d["strict"], d["pixel"])
