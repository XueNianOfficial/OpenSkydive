"""Post hoc cut, position and slow-call checks. These cannot enter arm selection."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from statistics import median

import numpy as np

from ..paired.evidence import require
from ..relay import APPS, CLASSES
from . import accuracy, archive, design, run, stripes, timing


def crossing(cuts, radius=45):
    """A cut separates [0, cut) from [cut, width); column i is centered on i*16."""
    return [
        i
        for i in range(stripes.COLUMNS)
        if any(
            i * stripes.STEP - radius < c * stripes.STEP <= i * stripes.STEP + radius
            for c in cuts
        )
    ]


def spatial(pairs, directory):
    """Read only the original FP32 grids. Count each source once, in round 0."""
    columns = crossing(stripes.SPLITS[4][1:-1])
    mask = np.isin(np.arange(stripes.COLUMNS), columns)
    peak = np.zeros(stripes.COLUMNS)
    counts = np.zeros(stripes.COLUMNS, dtype=np.int64)
    images = cells = 0

    def array(key):
        raw = (directory / (key + ".f32")).read_bytes()
        require(sha256(raw).hexdigest() == key, "different original grid")
        return (
            np.frombuffer(raw, dtype="<f4")
            .astype(np.float64)
            .reshape(CLASSES, stripes.ROWS, stripes.COLUMNS)
        )

    for h, z in pairs:
        delta = np.abs(array(h["grid"]) - array(z["grid"]))
        require(np.isfinite(delta).all(), "invalid grid")
        over = delta > accuracy.GRID_LIMIT
        images += int(over.any())
        cells += int(over.any(0).sum())
        counts += over.sum(axis=(0, 1))
        peak = np.maximum(peak, delta.max(axis=(0, 1)))
    return {
        "columns": columns,
        "images": images,
        "positions": cells,
        "logits": int(counts.sum()),
        "logits_away_from_cuts": int(counts[~mask].sum()),
        "max_away_from_cuts": float(peak[~mask].max()),
        "count_by_column": counts.tolist(),
        "peak_by_column": peak.tolist(),
    }


def dispatch_changes(pairs, samples):
    """Look at all twelve goals even when the actual task requested a different one."""
    changes = Counter()
    for key, (h, z) in pairs.items():
        for i, (a, b) in enumerate(
            zip(accuracy.locations(h), accuracy.locations(z), strict=True)
        ):
            if a != b:
                changes[
                    (
                        samples[key]["layout"],
                        APPS[i],
                        h["scores"][i],
                        z["scores"][i],
                        z["scores"][12],
                        h["cells"][i],
                        z["cells"][i],
                        z["cells"][12],
                        a[0] if a else None,
                        b[0] if b else None,
                    )
                ] += 1
    return [{"pattern": list(k), "images": v} for k, v in changes.items()]


def tails(calls, arm, order):
    rows = []
    for (r, key), rec in calls[arm].items():
        if r < 0:
            continue
        workers = rec["workers"]
        h = timing.duration(calls["H"][r, key])
        elapsed = timing.duration(rec)
        starts = [w["model_start"] for w in workers]
        durations = [w["model_end"] - w["model_start"] for w in workers]
        rows.append(
            {
                "round": r,
                "rgb": key,
                "position": order[r, key].index(arm) + 1,
                "elapsed_ns": elapsed,
                "delta_ns": elapsed - h,
                "start_spread_ns": max(starts) - min(starts),
                "longest_forward_ns": max(durations),
            }
        )
    rows.sort(key=lambda v: -v["elapsed_ns"])
    slow = rows[:99]
    return {
        "wins": sum(x["delta_ns"] < 0 for x in rows),
        "ties": sum(x["delta_ns"] == 0 for x in rows),
        "peak": rows[0],
        "median_ms_by_position": [
            median(v["elapsed_ns"] for v in rows if v["position"] == p) / timing.MS
            for p in range(1, 7)
        ],
        "median_ms_all_and_slowest_99": {
            k: [median(v[k] for v in group) / timing.MS for group in (rows, slow)]
            for k in ("elapsed_ns", "start_spread_ns", "longest_forward_ns")
        },
        "slowest_losses": [x for x in rows if x["delta_ns"] > 0][:5],
    }


def analyze(calls, samples, *, local=False):
    order = {(r, k): seq for r, k, seq in design.schedule(samples)}
    pairs = {k: (calls["H"][0, k], calls["Z4"][0, k]) for k in samples}
    report = {
        "archive": archive.RAW_SHA,
        "Z4_locations": dispatch_changes(pairs, samples),
        "timing": {a: tails(calls, a, order) for a in design.ARMS},
    }
    if local:
        report["Z4_spatial"] = spatial(pairs.values(), run.FOLDER / "grids")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--local", action="store_true", help="Also inspect the FP32 grids")
    args = cli.parse_args()
    _, calls, _ = archive.study(local=args.local)
    _, samples = design.records()
    print(json.dumps(analyze(calls, samples, local=args.local), indent=2))
