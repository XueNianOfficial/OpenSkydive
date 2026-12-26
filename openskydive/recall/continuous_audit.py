"""Pair the two live streams by task, then summarize latency and query outcomes."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import OUT
from .continuous import clicked, modes, report_name, schedule, summarize

DURATIONS = ("ms", "observe_policy_ms", "observe_click_ms")


def distribution(values):
    return [round(float(v), 4) for v in np.percentile(values, [50, 95])]


def review(data, mode):
    key = []
    records = []
    if data["mode"] != mode or data["summary"] != summarize(data["runs"]):
        raise ValueError("summary or mode mismatch")
    changes = []
    for i, t in enumerate(data["runs"]):
        j = t["journal"]
        seed = 141000 + i
        order = modes(seed, True)
        if j["run"] != str(seed) or t["order"] != order.index(mode):
            raise ValueError("bad session identity or run order")
        work, backup, jobs = schedule(seed)
        queries = [c for c in t["commands"] if "expected" in c]
        scores = []
        for ((condition, role), goal), r, a in zip(
            jobs, t["rounds"], j["actions"], strict=True
        ):
            if (condition, role, goal) != (
                r["condition"],
                r["original_role"],
                r["goal"],
            ) or goal != a["goal"]:
                raise ValueError("scenario mismatch")
            if r["intact"] and condition != "supersede":
                work = goal
            chosen = role ^ int(condition == "supersede")
            if r["revision"]:
                changes.append(r["revision"]["processed"] - r["revision"]["at"])
            if len(r["queries"]) != 2:
                raise ValueError("missing query")
            for pos, seq in enumerate(r["queries"]):
                row = queries[len(scores)]
                if seq != row["seq"] or (work, backup)[chosen ^ pos] != row["expected"]:
                    raise ValueError("wrong query or expected role")
                if row["event"] != (4 - chosen if pos else 6):
                    raise ValueError("wrong requested event")
                key.append((seed, condition, goal, role, pos, row["expected"]))
                scores.append(row)
        if len(scores) != len(queries):
            raise ValueError("extra query")
        records.extend(scores)
    durations = np.asarray([[row[k] for k in DURATIONS] for row in records])
    if (
        not np.isfinite(durations).all()
        or (durations < 0).any()
        or (np.diff(durations, axis=1) < 0).any()
    ):
        raise ValueError("invalid timings")
    summary = {
        "sessions": len(data["runs"]),
        "queries": len(records),
        "correct": sum(clicked(row) for row in records),
        "revisions": len(changes),
        "revision_ms": distribution(changes) if changes else None,
        "timing_ms": {
            k: distribution(t) for k, t in zip(DURATIONS, durations.T, strict=True)
        },
        "within_30_ms": {
            k: int((t <= 30).sum()) for k, t in zip(DURATIONS, durations.T, strict=True)
        },
        "by_click_count": {},
    }
    for n in sorted({len(row["events"]) for row in records}):
        values = [row["observe_click_ms"] for row in records if len(row["events"]) == n]
        summary["by_click_count"][str(n)] = {
            "n": len(values),
            "ms": distribution(values),
        }
    return key, durations, summary


def compare(fresh, reuse):
    x, a, first = review(fresh, "fresh")
    y, b, second = review(reuse, "reuse")
    if fresh["weights"] != reuse["weights"] or x != y:
        raise ValueError("unmatched model or queries")
    savings = a[:, -1] - b[:, -1]
    return {
        "percentiles": [50, 95],
        "fresh": first,
        "reuse": second,
        "paired_ms_saved": distribution(savings),
        "reuse_faster": int((savings > 0).sum()),
    }


def read(folder, mode):
    path = folder / report_name(mode)
    if path.with_suffix(".json").exists():
        return json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    with gzip.open(path.with_suffix(".json.gz"), "rt", encoding="utf8") as f:
        return json.load(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=OUT)
    args = p.parse_args()
    fresh, reuse = (read(args.input, mode) for mode in ("fresh", "reuse"))
    report = compare(fresh, reuse)
    print(json.dumps(report, indent=2))
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "continuous-latency.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    for data in (fresh, reuse):
        raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
        (OUT / f"{report_name(data['mode'])}.json.gz").write_bytes(
            gzip.compress(raw, mtime=0)
        )
