"""Post hoc: relate the pixels in flight at ack to the next serial acquisition."""

import json
from collections import Counter
from statistics import median

from ..paired.evidence import require
from ..paired.exposure import stamp_ns
from . import snap_archive
from .timeline import LIMIT


def aggregate(entries):
    """Include candidates after window end; preserve the original validity flag."""
    paths = [d["candidate"] for _, d in entries]
    require(paths and all(paths), "missing first candidate in the sealed series")
    ready = sum(
        e["first_match"] is not None and e["first_match"] < LIMIT for e, _ in entries
    )
    require(
        ready == sum(p["return_ns"] < LIMIT for p in paths),
        "first candidates and timely matches diverged",
    )
    cdp = sum(p["cdp_ns"] for p in paths)
    wall = sum(p["return_ns"] for p in paths)
    return {
        "windows": len(entries),
        "timely_first": ready,
        "outside": sum(e["first_status"] == "late" for e, _ in entries),
        "stage_at_ack": dict(Counter(d["ack_in"] for _, d in entries)),
        "median_ms": {
            k: median(items) / 1e6
            for k, items in (
                ("wait", [p["wait_ns"] for p in paths]),
                ("earlier_cdp", [p["remaining_ns"]["cdp"] for p in paths]),
                ("capture", [sum(p["capture_ns"].values()) for p in paths]),
                ("combined_cdp", [p["cdp_ns"] for p in paths]),
                ("return", [p["return_ns"] for p in paths]),
            )
        },
        "wait_sum_ns": sum(p["wait_ns"] for p in paths),
        "earlier_cdp_sum_ns": sum(p["remaining_ns"]["cdp"] for p in paths),
        "cdp_sum_ns": cdp,
        "return_sum_ns": wall,
        "cdp_percent": round(100 * cdp / wall, 4),
        "cdp_at_least_30": sum(p["cdp_ns"] >= LIMIT for p in paths),
        "capture_at_least_30": sum(
            sum(p["capture_ns"].values()) >= LIMIT for p in paths
        ),
    }


def report(meta, rows, stats):
    """A retrospective split by target content, unavailable to the live collector."""
    groups = {"all": [], "at_least_30": [], "current": [], "opposite": []}
    misses = []
    for r in rows:
        if r["kind"] != "pulse":
            continue
        run, frames = r["run"], r["captures"]
        labels = meta["pixels"][str(r["seed"])]
        events = stats["events"][run]
        detail = stats["diagnostics"]["events"][run]
        for w, e, d in zip(r["windows"], events, detail, strict=True):
            a, b = stamp_ns(w["ack"]), stamp_ns(w["until"])
            require(
                type(e["first_seq"]) is int
                and 2 <= e["first_seq"] <= len(frames)
                and d["candidate"] is not None,
                "missing candidate or preceding capture",
            )
            index = e["first_seq"] - 1
            prev, f = frames[index - 1], frames[index]
            current = labels[prev["rgb"]]["state"] == w["state"]
            end = stamp_ns(f["end"])
            p = d["candidate"]
            require(
                stamp_ns(prev["start"]) < a < stamp_ns(prev["end"])
                and e["in_flight"]
                and labels[prev["rgb"]]["state"] in (0, 1)
                and e["crossing_current"] == current
                and a <= stamp_ns(f["start"]) < b
                and labels[f["rgb"]]["state"] == w["state"]
                and p["seq"] == f["seq"]
                and p["prior_captures"] == 1
                and p["return_ns"] == end - a
                and e["first_status"] == ("current" if end < b else "late")
                and e["first_match"] == (end - a if end < b else None),
                "post hoc split does not apply to this observation",
            )
            groups["all"].append((e, d))
            groups["current" if current else "opposite"].append((e, d))
            if end - a >= LIMIT:
                groups["at_least_30"].append((e, d))
            if end >= b:
                misses.append(
                    {
                        "run": run,
                        "window": e["index"] + 1,
                        "seq": f["seq"],
                        "exposure_ns": b - a,
                        "wait_ns": p["wait_ns"],
                        "cdp_ns": p["cdp_ns"],
                        "return_ns": end - a,
                        "overrun_ns": end - b,
                    }
                )
    return {"subsets": {k: aggregate(v) for k, v in groups.items()}, "outside": misses}


if __name__ == "__main__":
    print(json.dumps(report(*snap_archive.study()), indent=2))
