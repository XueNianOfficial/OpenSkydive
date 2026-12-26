"""Paired pulse06 analysis. The protocol fixes the R−A criterion before capture."""

from collections import Counter, defaultdict
from itertools import combinations
from statistics import median

from ..duplex.device_overlap_audit import typed_equal
from ..paired.evidence import require
from ..paired.exposure import MAX_GAP_NS, stamp_ns
from ..transient.consumption_detail import describe_window
from ..transient.consumption_score import contrast, performance, score_trial
from ..transient.report import timing
from . import plan, shadow


def request_cost(row):
    d = row["decoding"][0]
    spans = row["timings"]["reader"]
    return {
        "reader": len(spans),
        "reader_host_ns": sum(
            stamp_ns(o["end"]) - stamp_ns(o["start"])
            for o in row["readings"]
            if o["reason"] != "cache"
        ),
        "reader_cuda_ns": sum(stamp_ns(o["cuda_ms"]) for o in spans),
        "first_prefix_ns": stamp_ns(d["prefixes"][0][0]) - stamp_ns(d["start"]),
        "first_goal_ns": stamp_ns(d["published"][0][0]) - stamp_ns(d["start"]),
        "full_decode_ns": stamp_ns(d["end"]) - stamp_ns(d["start"]),
    }


def costs(left, right):
    """Each request contributes exactly one cost, regardless of hits or windows."""
    require(
        len(left) == len(right) == 12 and left.keys() == right.keys(), "cost pairing"
    )
    diffs = []
    for key, a in left.items():
        b = right[key]
        lcost, rcost = request_cost(a), request_cost(b)
        diffs.append(
            {
                "left": a["run"],
                "right": b["run"],
                **{field: rcost[field] - lcost[field] for field in lcost},
            }
        )
    return {
        "median": {
            k: median(d[k] for d in diffs)
            for k in request_cost(next(iter(left.values())))
        },
        "paired_requests": diffs,
        "max_extra_reader": max(d["reader"] for d in diffs),
    }


def paired(left, right, events):
    pairs = []
    for key, a in left.items():
        b = right[key]
        require(a["position"] != b["position"], "identical order position")
        for i, (x, y) in enumerate(
            zip(events[a["run"]], events[b["run"]], strict=True)
        ):
            require(
                x["index"] == y["index"] == i and i < 8,
                "missing or reordered paired window",
            )
            pairs.append(((*key, i), x, y))
    require(len(pairs) == 96, "incomplete paired windows")
    matches = [
        p for p in pairs if abs(p[2]["exposure_ns"] - p[1]["exposure_ns"]) <= MAX_GAP_NS
    ]

    def table(subset):
        return contrast(subset, "consumed")

    return {
        "all": table(pairs),
        "matched": table(matches),
        "by_seed": {
            str(seed): table([p for p in pairs if p[0][0] == seed])
            for seed in plan.SEEDS
        },
        "by_order": {
            name: table(
                [
                    p
                    for p in pairs
                    if (left[p[0][:2]]["position"] < right[p[0][:2]]["position"])
                    == earlier
                ]
            )
            for name, earlier in (("left_first", True), ("right_first", False))
        },
        "excluded": [
            {"key": list(k), "gap_ns": y["exposure_ns"] - x["exposure_ns"]}
            for k, x, y in pairs
            if abs(y["exposure_ns"] - x["exposure_ns"]) > MAX_GAP_NS
        ],
        "cost": costs(left, right),
    }


def followup(groups, pairs):
    primary = [pairs[str(ms)]["R-A"] for ms in plan.DURATIONS]
    net = [p["all"]["hits"]["net"] for p in primary]
    fast = [p["all"]["under_30_ms"]["net"] for p in primary]
    layouts = {
        str(seed): sum(p["by_seed"][str(seed)]["hits"]["net"] for p in primary)
        for seed in plan.SEEDS
    }
    wrong = [
        groups[f"R-{ms}"]["in_window_wrong"] - groups[f"A-{ms}"]["in_window_wrong"]
        for ms in plan.DURATIONS
    ]
    maximum = [p["cost"]["max_extra_reader"] for p in primary]
    require(sum(layouts.values()) == sum(net), "inconsistent layout net")
    checks = {
        "no_loss": min(net) >= 0,
        "combined_gain": sum(net) >= 10,
        "layout_gains": sum(n > 0 for n in layouts.values()) >= 2,
        "under_30_ms": min(fast) >= -4,
        "wrong_proposals": max(wrong) <= 0,
        "extra_reader": max(maximum) <= 8,
    }
    return {
        "contrast": "R-A",
        "duration_ms": list(plan.DURATIONS),
        "net_strict": net,
        "net_under_30_ms": fast,
        "net_by_seed": layouts,
        "net_wrong_proposals": wrong,
        "max_extra_reader": maximum,
        "criteria": checks,
        "preferred_comparison": "R" if all(checks.values()) else "A",
        "input_authorized": False,
        "default_changed": False,
    }


def diagnose(rows, events, pixels, ledgers):
    """Retain window-level explanations and distinguish the extra computation."""
    out = {}
    for row in rows:
        run = row["run"]
        sites = pixels[str(row["seed"])]
        traced = shadow.select(row, sites, events[run], ledgers[run])
        for e, w in zip(events[run], traced["windows"], strict=True):
            w.update(describe_window(row, e, sites))
        out[run] = traced
    return out


def additional(rows, traces, ledgers):
    records = [g for r in rows for g in ledgers[r["run"]]]
    streams = [traces[r["run"]] for r in rows]
    windows = [w for t in streams for w in t["windows"]]
    segments = defaultdict(list)
    for w in windows:
        for name, lag in w.get("steps_ns", {}).items():
            segments[name].append(lag)
    errors = [q for w in windows for q in w["wrong"]]
    costs = [request_cost(r) for r in rows]
    attempts = [g for g in records if g["branch"] in ("repeat", "paced", "shadow")]
    return {
        "paths": dict(Counter(w["path"] for w in windows)),
        "first_hit_segments": {k: timing(v) for k, v in segments.items()},
        "attempts": len(attempts),
        "in_flight_at_publication": sum(g["in_flight"] for g in attempts),
        "cache_suppressions": sum(g["branch"] != "shadow" for g in attempts),
        "repeated_forwards": sum(g["repeat"] for g in attempts),
        "outcomes": dict(Counter(g["outcome"] for g in records)),
        "wrong_cached": sum(q["cached"] for q in errors),
        "wrong_origins": dict(Counter(q["origin"] for q in errors)),
        "wrong_source_pixels": dict(Counter(q["source_pixels"] for q in errors)),
        "shadow": shadow.summary(streams),
        "entry_inspection": timing([g["inspection_ns"] for g in records]),
        "pacing_waited": timing([g["pacing_ns"] for g in records if g["waiting"]]),
        "capture": timing(
            [
                stamp_ns(f["end"]) - stamp_ns(f["start"])
                for r in rows
                for f in r["captures"]
            ]
        ),
        "first_prefix": timing([c["first_prefix_ns"] for c in costs]),
        "reader_host_per_request": timing([c["reader_host_ns"] for c in costs]),
        "reader_cuda_per_request": timing([c["reader_cuda_ns"] for c in costs]),
        "qwen_cuda": timing(
            [stamp_ns(s["cuda_ms"]) for r in rows for s in r["timings"]["qwen"]]
        ),
    }


def analyze(rows, pixels, ledgers):
    events = {}
    index = defaultdict(dict)
    for row, item in zip(rows, plan.design(), strict=True):
        require(typed_equal({k: row[k] for k in item}, item), "changed design or order")
        run = row["run"]
        events[run] = score_trial(row, pixels[str(row["seed"])])
        index[row["arm"], row["duration_ms"]][row["seed"], row["pair"]] = row
    traces = diagnose(rows, events, pixels, ledgers)
    groups, pairs = {}, {}
    for ms in plan.DURATIONS:
        for arm in plan.ARMS:
            selected = list(index[arm, ms].values())
            windows = [e for r in selected for e in events[r["run"]]]
            require(
                len(windows) == 96 and len(selected) == 12, "wrong group denominator"
            )
            groups[f"{arm}-{ms}"] = {
                **performance(selected, windows),
                **additional(selected, traces, ledgers),
            }
        pairs[str(ms)] = {
            f"{b}-{a}": paired(index[a, ms], index[b, ms], events)
            for a, b in combinations(plan.ARMS, 2)
        }
    return {
        "groups": groups,
        "pairs": pairs,
        "decision": followup(groups, pairs),
        "events": events,
        "diagnostic": traces,
    }
