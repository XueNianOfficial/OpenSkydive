"""Full-denominator statistics, paired sensitivity and frozen integer vetoes."""

from collections import Counter
from dataclasses import asdict
from itertools import product

from . import MS, require
from .outcome import endpoints_by_clock
from .plan import population, sessions
from .store import stable

KEYS = ("Y", "T_a", "T_d")
LIMITS = (30, 100, 160, 180, 250, 320, 400)
COSTS = ("capture", "reader", "cpu", "lifetime_cpu", "uncovered", "unpublished")
STAGES = (
    "wake",
    "notify",
    "notify_end",
    "receive",
    "register_start",
    "submit",
    "registered",
    "register_end",
    "work",
    "read_entry",
    "first_capture",
    "first_signal",
    "read",
    "proposal",
    "ready",
    "issue",
    "sent",
    "open_issue",
    "open_sent",
    "first_accept_raw",
    "accept_raw",
    "accept",
    "mutation",
    "first_apply",
    "apply",
    "comparison_start",
    "comparison_end",
    "comparison_drained",
    "consumer_start",
    "validation",
    "gate_start",
    "gate_end",
    "candidate_ready",
    "candidate_end",
    "revalidation",
    "commit",
    "consumer_end",
    "query_end",
    "handled",
    "settle_start",
    "settle_end",
    "release",
    "completion",
    "invalidated",
    "first_denial",
    "blocked",
)


def percentile100(values, p):
    """Exact numerator in hundredths of a ns, including the endpoints."""
    if not values:
        return None
    ordered = sorted(values)
    left, remainder = divmod((len(values) - 1) * p, 100)
    return (
        ordered[left] * (100 - remainder)
        + ordered[min(left + 1, len(values) - 1)] * remainder
    )


def distribution(values, *, elapsed=True):
    sample = [x for x in values if x is not None]
    out = {
        "n": len(values),
        "observed": len(sample),
        "missing": len(values) - len(sample),
    }
    for p in (50, 95):
        v = percentile100(sample, p)
        out[f"p{p}"] = v / 100 if v is not None else None
    out.update(min=min(sample, default=None), max=max(sample, default=None))
    if elapsed:
        out["under30"] = sum(0 <= x < 30 * MS for x in sample)
    return out


def completion(rows, clock):
    values = [row.get("completion_" + clock) for row in rows]
    sample = sorted(x for x in values if x is not None)
    result = {
        "planned": len(rows),
        "available": distribution(values),
        "curve": {str(n): sum(x < n * MS for x in sample) for n in LIMITS},
        "service": sum(r["T_" + clock] for r in rows),
    }
    for p in (50, 95):
        rank = (len(rows) * p + 99) // 100
        result[f"full_p{p}"] = sample[rank - 1] if 0 < rank <= len(sample) else None
    return result


def sensitivity(deltas):
    require(
        len(deltas) == 6 and all(type(n) is int and -40 <= n <= 40 for n in deltas),
        "not six paired layouts",
    )
    totals = sorted(map(sum, product(deltas, repeat=6)))
    require(len(totals) == 46656, "missing ordered resample")
    return {
        "n": 240,
        "layouts": deltas,
        "net": sum(deltas),
        "resamples": len(totals),
        "interval": [totals[1166], totals[45489]],
        "delete_n": 200,
        "delete": [sum(deltas) - n for n in deltas],
    }


def pairs(rows, spec):
    expected = population(spec)
    require(len(rows) == len(expected) == 480, "all assigned requests required")
    indexed = {}
    for row in rows:
        key = row["pair"], row["request"], row["arm"]
        require(key not in indexed, "duplicate assignment")
        indexed[key] = row
    output = []
    for assignment in expected:
        row = indexed[assignment.pair, assignment.request, assignment.arm]
        reference = asdict(assignment)
        require(
            stable({k: row[k] for k in reference}) == stable(reference),
            "changed paired assignment",
        )
        if assignment.arm == "C":
            output.append((row, indexed[assignment.pair, assignment.request, "F"]))
    return output


def cells(rows, key):
    p = Counter((c.get(key, 0), f.get(key, 0)) for c, f in rows)
    result = {
        "both": p[1, 1],
        "C_only": p[1, 0],
        "F_only": p[0, 1],
        "neither": p[0, 0],
    }
    require(sum(result.values()) == len(rows), "nonbinary pair")
    return {
        "n": len(rows),
        **result,
        "C": p[1, 1] + p[1, 0],
        "F": p[1, 1] + p[0, 1],
        "net": p[0, 1] - p[1, 0],
        "C_pct": 100 * (p[1, 1] + p[1, 0]) / len(rows) if rows else None,
        "F_pct": 100 * (p[1, 1] + p[0, 1]) / len(rows) if rows else None,
        "net_pp": 100 * (p[0, 1] - p[1, 0]) / len(rows) if rows else None,
    }


def delay(row):
    t = row["times"]
    return t["arrival"] - t["d"] if t.get("arrival") is not None else None


def latency(row, clock, stage):
    t = row["times"]
    end = t.get(stage)
    return end - t[clock] if end is not None and clock in t else None


def paired_times(values):
    result = {arm: distribution([v[k] for v in values]) for k, arm in enumerate("CF")}
    result.update(
        delta=distribution(
            [f - c if c is not None and f is not None else None for c, f in values],
            elapsed=False,
        ),
        C_only=sum(c is not None and f is None for c, f in values),
        F_only=sum(f is not None and c is None for c, f in values),
        neither=sum(f is c is None for c, f in values),
    )
    return result


def counts(group):
    return {key: cells(group, key) for key in (*KEYS, "first30_a", "first30_d")}


def safety(row):
    """Do not turn an unavailable trace or an unresolved delivery into a clean request."""
    if not row.get("side_effects_known", row["actions"] is not None):
        return "unknown"
    if any(tag.startswith("unknown") for tags in row["harm"].values() for tag in tags):
        return "unknown"
    return "harm" if row["harm"] else "clear"


def harm_pairs(paired):
    """Always expose all nine cells, including the one-sided unknowns."""
    labels = ("harm", "clear", "unknown")
    matrix = Counter((safety(c), safety(f)) for c, f in paired)
    return {
        "n": len(paired),
        "C_by_F": {c: {f: matrix[c, f] for f in labels} for c in labels},
        "both": matrix["harm", "harm"],
        "C_only": matrix["harm", "clear"],
        "F_only": matrix["clear", "harm"],
        "neither": matrix["clear", "clear"],
        "unknown": sum(n for pair, n in matrix.items() if "unknown" in pair),
    }


def partitions(paired):
    methods = {
        "pair": lambda c: c["pair"],
        "wave": lambda c: c["wave"],
        "layout": lambda c: c["layout"],
        "slot": lambda c: c["slot"],
        "code": lambda c: c["code"],
        "operation": lambda c: c["operation"],
        "first": lambda c: c["request"] == 0,
        "order": lambda c: "CF" if c["position"] == 0 else "FC",
        "route": lambda c: (
            "save"
            if c["page_change"] is None
            else "cross"
            if c["page_change"]
            else "direct"
        ),
    }
    return {
        name: {
            str(value): counts([(a, b) for a, b in paired if fn(a) == value])
            for value in dict.fromkeys(fn(c) for c, _ in paired)
        }
        for name, fn in methods.items()
    }


def summary(rows):
    events = [
        (r["pair"], r["request"], identity, tags)
        for r in rows
        for identity, tags in sorted(r["harm"].items())
    ]
    counts_by_layout = [
        sum((r["eligible"] or 0) for r in rows if r["layout"] == i and r["code"] == "D")
        for i in range(6)
    ]
    return {
        "status": dict(Counter(r["status"] for r in rows)),
        "safety": dict(Counter(safety(r) for r in rows)),
        "unobserved": sum(r["actions"] is None for r in rows),
        "harm": {
            "events": len(events),
            "requests": sum(bool(r["harm"]) for r in rows),
            "pairs": len({p for p, _, _, _ in events}),
            "labels": dict(Counter(tag for _, _, _, tags in events for tag in tags)),
            "identities": events,
        },
        "wrong_proposals": sum(r.get("wrong_proposals", 0) for r in rows),
        "D_eligible": counts_by_layout,
        "completion": {key: completion(rows, key) for key in ("a", "d")},
    }


def compare(spec, rows, sessions_by_name):
    paired = pairs(rows, spec)
    total, by = counts(paired), partitions(paired)
    arms = {arm: [r for r in rows if r["arm"] == arm] for arm in "CF"}
    arm_report = {a: summary(arms[a]) for a in "CF"}
    gates, bounds = {}, {}
    g = spec["gates"]
    names = [p + a for p, _, _, a, _ in sessions(spec)]
    require(set(names) == set(sessions_by_name), "unassigned or missing session")
    complete = all(sessions_by_name[name].get("verified") is True for name in names)
    gates["complete"] = complete
    gates["supervision"] = complete and all(
        s.get("supervision") is True for s in sessions_by_name.values()
    )
    gates["initialization"] = complete and all(
        s["initialization"]["correct"] for s in sessions_by_name.values()
    )
    gates["setup"] = complete and all(r.get("setup") is None for r in rows)
    gates["cost_endpoints"] = complete and all(
        s["cost"]["endpoints_ok"] for s in sessions_by_name.values()
    )
    delayed = [(delay(c), delay(f)) for c, f in paired]
    differences = [abs(f - c) for c, f in delayed if c is not None and f is not None]
    gates["release_pair"] = (
        len(differences) == 240
        and max(differences) <= g["max_pair_release_difference_ns"]
    )
    for arm, subset in arms.items():
        delays = [delay(r) for r in subset]
        valid = all(x is not None for x in delays)
        gates["release_range_" + arm] = (
            valid and 0 <= min(delays) <= max(delays) <= g["max_release_delay_ns"]
        )
        gates["release_p95_" + arm] = (
            valid and percentile100(delays, 95) <= g["max_release_p95_ns"] * 100
        )
        gates["exposure_" + arm] = (
            complete
            and min(arm_report[arm]["D_eligible"])
            >= g["min_eligible_D_per_layout_per_arm"]
        )
        gates["no_harm_" + arm] = (
            complete
            and not arm_report[arm]["safety"].get("unknown")
            and arm_report[arm]["harm"]["events"] <= g["max_harm_events_per_arm"]
        )
        gates["correct_" + arm] = total["Y"][arm] >= g["min_correct_per_arm"]
    gates["forcing"] = complete and all(
        r["forced"] == (r["eligible"] if r["arm"] == "F" else 0) for r in rows
    )
    for key in KEYS:
        layout = [by["layout"][str(i)][key]["net"] for i in range(6)]
        wave = [by["wave"][str(i)][key]["net"] for i in (1, 2)]
        bounds[key] = result = sensitivity(layout)
        require(
            sum(wave) == result["net"] == total[key]["net"], "inconsistent paired gains"
        )
        if key == "Y":
            gates["correct_net"] = result["net"] >= 0
            gates["correct_wave"] = min(wave) >= 0
            gates["correct_code"] = all(v[key]["net"] >= 0 for v in by["code"].values())
            gates["correct_lower"] = result["interval"][0] >= 0
            continue
        gates[key + "_net"] = result["net"] >= g["min_gain_each_clock"]
        gates[key + "_D"] = by["code"]["D"][key]["net"] >= g["min_D_gain_each_clock"]
        gates[key + "_wave"] = min(wave) > 0
        gates[key + "_layout"] = (
            sum(n > 0 for n in layout) >= g["min_positive_layouts_each_clock"]
        )
        gates[key + "_lower"] = result["interval"][0] > 0
        gates[key + "_delete"] = min(result["delete"]) > 0
        nav = by["operation"]["navigate"]
        gates[key + "_navigation"] = nav[key]["net"] >= 0
        for code in "UVK":
            gates[key + "_" + code] = by["code"][code][key]["net"] >= 0
        gates[key + "_first"] = (
            nav["first30_" + key[-1]]["net"]
            >= -g["max_loss_navigation_first_issue_under_30_ms"]
        )
    costs = None
    if complete:
        costs = {
            arm: {
                key: sum(
                    sessions_by_name[n]["cost"][key] for n in names if n.endswith(arm)
                )
                for key in COSTS
            }
            for arm in "CF"
        }
    for k in COSTS:
        if not complete:
            gates["cost_" + k] = False
            continue
        c, f = costs["C"][k], costs["F"][k]
        if k == "capture":
            ok = c > 0 and f * 100 >= c * g["min_capture_ratio_percent"]
        elif k in ("reader", "cpu", "lifetime_cpu"):
            ceiling = (
                g["max_reader_ratio_percent"]
                if k == "reader"
                else g["max_cpu_ratio_percent"]
            )
            ok = c > 0 and f > 0 and f * 100 <= c * ceiling
        else:
            ok = 0 <= f <= c
        gates["cost_" + k] = ok
    strict = complete and all(
        costs["F"][k] <= costs["C"][k] for k in ("reader", "cpu", "lifetime_cpu")
    )
    times = {
        clock: {
            stage: paired_times(
                [
                    (latency(c, clock, stage), latency(f, clock, stage))
                    for c, f in paired
                ]
            )
            for stage in STAGES
        }
        for clock in ("arrival", "d")
    }
    return {
        "planned": 240,
        "cells": total,
        "strata": by,
        "arms": arm_report,
        "bounds": bounds,
        "clocks": times,
        "release": paired_times(delayed),
        "max_pair_release_difference": max(differences, default=None),
        "harm_pairs": harm_pairs(paired),
        "costs": costs,
        "no_extra_work": strict if complete else None,
        "gates": gates,
        "failed": sorted(k for k, ok in gates.items() if not ok),
        "eligible_for_review": all(gates.values()),
        "default_changed": False,
    }


def missing(assignment, reason):
    from .timeline import empty

    row = empty(assignment, reason)
    endpoints_by_clock(row, None)
    return row
