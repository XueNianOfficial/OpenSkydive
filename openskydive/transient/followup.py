"""Retrospective diagnosis only: replay public events and optionally rerun CPU Reader."""

import argparse
import json
from collections import Counter
from hashlib import sha256

import cv2
import numpy as np
import torch

from ..duplex.device_overlap_audit import typed_equal
from ..online.models import CPUVision
from ..paired.archive import ARCHIVE, archived
from ..paired.evidence import digest, load, require, run_path, write
from ..paired.exposure import stamp_ns
from ..relay import OUT
from ..relay.evaluate import percentiles
from .report import PINS, report

NAME = "pulse03"
RAW = PINS[".jsonl.gz"]
REPORT = PINS["-publication.json"]
COSTS = (0, 2, 4, 6, 8, 12)
FILE = ARCHIVE / (NAME + "-followup.json")


def opportunity(frame, states, window, trigger):
    """Earliest possible start on a fixed trace, with no claim of actual execution."""
    if frame is None:
        return None
    a, b = stamp_ns(window["ack"]), stamp_ns(window["until"])
    ready = max(trigger, stamp_ns(frame["end"]))
    return {
        "seq": frame["seq"],
        "capturing_at_trigger": stamp_ns(frame["start"])
        <= trigger
        < stamp_ns(frame["end"]),
        "strict_source": a <= stamp_ns(frame["start"]) <= stamp_ns(frame["end"]) < b
        and states[frame["rgb"]]["state"] == window["state"],
        "delay_ns": ready - a,
        "remaining_ns": b - ready,
    }


def feasible(item, ms, *, before_30=False):
    cost = ms * 1_000_000
    return (
        item is not None
        and item["strict_source"]
        and cost + 1 < item["remaining_ns"]
        and (not before_30 or item["delay_ns"] + cost < 30_000_000)
    )


def misses(row, events, states):
    frames = {c["seq"]: c for c in row["captures"]}
    readings = {o["seq"]: o for o in row["readings"]}
    pubs = {
        p["seq"]: p["published_at"]
        for p in row["publications"]
        if p["status"] == "published"
    }
    result = []
    for i, w in enumerate(row["windows"]):
        event = events[row["run"], i]
        if event["strict_published"] is not None:
            continue
        first = event["visible_published"]
        receipt = {
            "run": row["run"],
            "index": i,
            "arm": f"{row['mode']}-{row['duration_ms']}",
            "miss": event["strict_publish_miss"],
            "strict_sources": w["captured"],
            "visible_published": first,
        }
        if event["strict_publish_miss"] == "not_encoded":
            sources = [
                readings[s]["source"] if s in readings else None for s in w["captured"]
            ]
            receipt["returned_sources"] = sources
            if all(s is None for s in sources):
                receipt["path"] = "skipped"
            elif first is not None and all(s == first for s in sources):
                receipt["path"] = "reused_crossing"
                require(
                    all(readings[s]["reason"] == "cache" for s in w["captured"])
                    and stamp_ns(frames[first]["start"]) < stamp_ns(w["ack"]),
                    "not a crossing cache source",
                )
                ts = stamp_ns(pubs[first])
                later = next(
                    (f for f in frames.values() if stamp_ns(f["start"]) >= ts), None
                )
                receipt["next_frame"] = opportunity(
                    frames.get(first + 1), states, w, ts
                )
                receipt["new_capture"] = opportunity(later, states, w, ts)
            else:
                receipt["path"] = "mixed"
        else:
            receipt["path"] = event["strict_publish_miss"]
        result.append(receipt)
    return result


def summarize(rows, events, pixels):
    lookup = {(e["run"], e["index"]): e for e in events}
    failures = [
        event for r in rows for event in misses(r, lookup, pixels[str(r["seed"])])
    ]
    summaries = {}
    for arm in sorted({f"{r['mode']}-{r['duration_ms']}" for r in rows}):
        subset = [r for r in rows if f"{r['mode']}-{r['duration_ms']}" == arm]
        f = [e for e in failures if e["arm"] == arm]
        reused = [e for e in f if e["path"] == "reused_crossing"]
        summaries[arm] = {
            "misses": dict(Counter(m["path"] for m in f)),
            "capture_p50_p95_ms": percentiles(
                [c["end"] - c["start"] for r in subset for c in r["captures"]]
            ),
            "qwen_event_p50_p95_ms": percentiles(
                [c["cuda_ms"] for r in subset for c in r["timings"]["qwen"]]
            ),
            "next_in_flight": sum(
                bool(m["next_frame"] and m["next_frame"]["capturing_at_trigger"])
                for m in reused
            ),
            "hypotheses": {
                case: {
                    str(cost): {
                        "in_window": sum(feasible(m[case], cost) for m in reused),
                        "also_under_30_ms": sum(
                            feasible(m[case], cost, before_30=True) for m in reused
                        ),
                    }
                    for cost in COSTS
                }
                for case in ("next_frame", "new_capture")
            },
        }
    return {"formal_misses": failures, "per_arm": summaries}


@torch.inference_mode()
def rerun(images, expected, *, name=NAME):
    """One fresh CPU call per distinct input; store all outputs for exact comparison."""
    require(digest(OUT / "observer.pt") == expected, "different Reader weights")
    torch.set_num_threads(1)
    model = CPUVision(device="cpu")
    values = {}
    for key in sorted(images):
        frame = cv2.imread(
            str(run_path(name) / "images" / (key + ".png")), cv2.IMREAD_COLOR
        )
        require(frame is not None, "missing local RGB")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        require(sha256(rgb).hexdigest() == key, "unexpected image")
        v = model.see(rgb)
        values[key] = {"scores": v.scores.tolist(), "cells": v.cells.tolist()}
    require(not torch.cuda.is_initialized(), "CPU check opened CUDA")
    return values


def compare(rows, views):
    first = {}
    counts = Counter()
    changed = Counter()
    worst = 0
    for r in rows:
        captures = {c["seq"]: c["rgb"] for c in r["captures"]}
        for o in r["readings"]:
            if o["reason"] == "cache":
                continue
            key = captures[o["source"]]
            require(
                first.setdefault(key, (o["scores"], o["cells"]))
                == (o["scores"], o["cells"]),
                "inconsistent CUDA predictions for identical pixels",
            )
            a, b = np.array(o["scores"]), np.array(views[key]["scores"])
            x, y = np.array(o["cells"]), np.array(views[key]["cells"])
            require(
                a.shape == b.shape == x.shape == y.shape == (29,)
                and np.isfinite(b).all()
                and np.all((b >= 0) & (b <= 1))
                and y.dtype.kind == "i"
                and np.all((y >= 0) & (y < 540)),
                "unexpected CPU model output",
            )
            counts["predictions"] += 1
            counts["all_scores_exact"] += int(np.array_equal(a, b))
            counts["all_cells_exact"] += int(np.array_equal(x, y))
            counts["all_thresholds_exact"] += int(np.array_equal(a >= 0.5, b >= 0.5))
            counts["search_cell_exact"] += int(x[0] == y[0])
            changed.update(str(i) for i in np.flatnonzero(x != y))
            worst = max(worst, float(np.max(np.abs(a - b))))
    require(first.keys() == views.keys(), "CPU image inventory")
    return {
        "including_warmup": True,
        "images": len(views),
        **counts,
        "changed_class_indices": dict(changed),
        "max_abs_score_delta": worst,
        "cpu_outputs": views,
    }


def diagnose(*, local=False, create=False):
    if not create:
        require(
            digest(FILE)
            == "20a3d293f9f1a8f863cd76b6fd4d312686ad16cab8330685a01fb70586087d46",
            "changed post hoc CPU replay",
        )
    require(
        digest(ARCHIVE / (NAME + ".jsonl.gz")) == RAW
        and digest(ARCHIVE / (NAME + "-publication.json")) == REPORT,
        "incorrect source study",
    )
    result = report(NAME, local=local or create)
    meta, rows, _ = archived(NAME)
    keys = {key for group in result["pixels"].values() for key in group}
    views = (
        rerun(keys, meta["manifest"]["sha256"]["observer.pt"])
        if local or create
        else load(FILE)["replay"]["cpu_outputs"]
    )
    data = {
        "schema": "openskydive.transient-followup.v1",
        "post_hoc": True,
        "archive_sha256": RAW,
        "report_sha256": REPORT,
        "hypothetical_cost_ms": list(COSTS),
        "replay": compare(meta["warmup_trials"] + rows, views),
        **summarize(rows, result["events"], result["pixels"]),
    }
    if create:
        write(FILE, data)
    require(typed_equal(data, load(FILE)), "post hoc results changed")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--local",
        action="store_true",
        help="Recompute image checks and rerun CPU Reader",
    )
    p.add_argument(
        "--create",
        action="store_true",
        help="Write the initial post hoc diagnostic once",
    )
    a = p.parse_args()
    d = diagnose(local=a.local, create=a.create)
    print(
        json.dumps(
            {
                "misses": {k: v["misses"] for k, v in d["per_arm"].items()},
                "replay": {k: v for k, v in d["replay"].items() if k != "cpu_outputs"},
            },
            indent=2,
        )
    )
