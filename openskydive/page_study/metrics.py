"""Registered page endpoints. Missing dispatches stay in the full denominators."""

from collections import Counter, defaultdict
from itertools import pairwise
from statistics import median

from ..online.audit import expected
from ..paired.audit import stale_reads
from ..paired.evidence import require
from ..paired.exposure import stamp_ns as ns
from ..stripe_study.timing import MS, p95
from . import paths, plan, reader

LIMIT = 30 * MS


def stats(values):
    series = list(values)
    xs = [v for v in series if v is not None]
    require(all(type(x) is int and x >= 0 for x in xs), "invalid elapsed time")
    return {
        "total": len(series),
        "measured": len(xs),
        "under_30_ms": sum(v < LIMIT for v in xs),
        "p50": median(xs) / MS if xs else None,
        "p95": float(p95(xs) / MS) if xs else None,
        "min": min(xs) / MS if xs else None,
        "max": max(xs) / MS if xs else None,
    }


def columns(rows):
    entries = list(rows)
    names = sorted({k for row in entries for k in row})
    return {k: stats(row.get(k) for row in entries) for k in names}


def primary(row):
    issue = row["from_query"]["first_issue"]
    return row["correct"] and issue is not None and issue < LIMIT


def paired_delta(records):
    series = list(records)
    values = [x - y for y, x in series if y is not None and x is not None]
    return {
        "total": len(series),
        "measured": len(values),
        "median_ms": median(values) / MS if values else None,
        "P4_faster": sum(v < 0 for v in values),
        "tied": sum(v == 0 for v in values),
        "H_faster": sum(v > 0 for v in values),
    }


def contrast(pairs):
    pairs = list(pairs)
    wins = Counter((primary(a), primary(b)) for a, b in pairs)
    return {
        "queries": len(pairs),
        "H": wins[True, True] + wins[True, False],
        "P4": wins[True, True] + wins[False, True],
        "both": wins[True, True],
        "H_only": wins[True, False],
        "P4_only": wins[False, True],
        "neither": wins[False, False],
        "gain": wins[False, True] - wins[True, False],
        "paired": {
            k: paired_delta((a["from_query"][k], b["from_query"][k]) for a, b in pairs)
            for k in ("first_issue", "open_issue", "verified_open", "query_end")
        },
    }


def navigations(batches):
    """Keep the same run identifier in both waves, indexed under different wave keys."""
    table = {}
    require(list(batches) == list(plan.DESIGN), "missing or reordered batches")
    for name, (meta, rows, scores) in batches.items():
        wave, off, arm = plan.DESIGN[name]
        for row in rows:
            run = row["run"]
            layout = row["schedule"]["seed"]
            require(layout == 416315 + off, "unknown page layout")
            jobs = scores["runs"][run]["jobs"]
            timeline = paths.Path(row)
            for i in range(len(row["queries"])):
                v = timeline.query(i, jobs[i // 2])
                key = (wave, layout, run, i // 2, i % 2)
                require(arm not in table.setdefault(key, {}), "duplicate arm")
                table[key][arm] = {
                    "batch": name,
                    "arm": arm,
                    "wave": wave,
                    "layout": layout,
                    **v,
                }
    require(
        len(table) == 528
        and all(
            set(v) == set(plan.ARMS) and v["H"]["condition"] == v["P4"]["condition"]
            for v in table.values()
        ),
        "incomplete query pairs",
    )
    return {k: tuple(v[arm] for arm in plan.ARMS) for k, v in sorted(table.items())}


def compare(table):
    contrasts = defaultdict(list)
    changed = []
    equal = Counter()
    for k, pair in table.items():
        h, p = pair
        wave, layout = k[:2]
        contrasts[f"wave{wave}"].append(pair)
        contrasts[f"wave{wave}_{layout}"].append(pair)
        contrasts[f"layout_{layout}"].append(pair)
        contrasts["resume" if k[-1] == 0 else "other_role"].append(pair)
        contrasts["H_first" if h["batch"] < p["batch"] else "P4_first"].append(pair)
        contrasts["reread" if h["reread"] else "single_read"].append(pair)
        route = h["first"] if h["route"] == p["route"] else "different"
        contrasts["route_" + route].append(pair)
        contrasts["condition_" + h["condition"]].append(pair)
        mismatched = []
        for name, left in h["identity"].items():
            match = left == p["identity"][name]
            equal[name] += int(match)
            if not match:
                mismatched.append(name)
        if mismatched:
            changed.append({"key": list(k), "different": mismatched})
    return {
        "pooled": contrast(table.values()),
        "different_routes": len(contrasts["route_different"]),
        "missing_either_dispatch": sum(
            any(r["first"] == "missing" for r in pair) for pair in table.values()
        ),
        "strata": {k: contrast(v) for k, v in sorted(contrasts.items())},
        "exactly_equal": dict(equal),
        "differences": changed,
    }


def read_stats(reads):
    reads = list(reads)
    return {
        "reads": len(reads),
        "prior_in_flight": sum(r["prior_in_flight"] for r in reads),
        "cache": sum(r["source"] != r["seq"] for r in reads),
        "different_first_rgb": sum(not r["first_rgb_equal"] for r in reads),
        "different_delivered_rgb": sum(not r["delivered_rgb_equal"] for r in reads),
        "skipped": sum(r["skipped"] for r in reads),
        "any_skip": sum(r["skipped"] > 0 for r in reads),
        "boundary_skipped": sum(r["boundary_skipped"] for r in reads),
        "boundary_any_skip": sum(r["boundary_skipped"] > 0 for r in reads),
        "different_boundary_rgb": sum(not r["boundary_rgb_equal"] for r in reads),
        "first_capture_return_ms": stats(
            r["first_capture_end"] - r["origin"] for r in reads
        ),
        "read_ms": stats(r["end"] - r["origin"] for r in reads),
        "stages_ms": columns(r["stages"] for r in reads),
    }


def decisions(records):
    return {
        "queries": len(records),
        "correct": sum(v["correct"] for v in records),
        "primary": sum(primary(v) for v in records),
        "from_query_ms": columns(v["from_query"] for v in records),
    }


def visual_cost(measured):
    entries = list(measured)
    workers = [worker for x in entries for worker in x["workers"]]
    return {
        "calls": len(entries),
        "forwards": len(workers),
        "cycles": sum(w["cycles"] for w in workers),
        "same_processor": sum(w["same_processor"] for w in workers),
        "full_team": sum(len(set(x["team"])) == len(x["team"]) for x in entries),
        "full_overlap": sum(x["full_ns"] > 0 for x in entries),
        "aggregate_union_ns": sum(x["union_ns"] for x in entries),
        "aggregate_sum_ns": sum(x["sum_ns"] for x in entries),
        "aggregate_full_ns": sum(x["full_ns"] for x in entries),
        "per_call_ms": columns(
            {
                **{k.removesuffix("_ns"): v for k, v in x.items() if k.endswith("_ns")},
                "outside_model": x["forward_ns"] - x["union_ns"],
                "prediction": x["before_ns"] + x["forward_ns"] + x["after_ns"],
            }
            for x in entries
        ),
        "stripe_ms": [
            stats(w["model_end"] - w["model_start"] for w in group)
            for group in zip(*(x["workers"] for x in entries), strict=True)
        ],
    }


def stimulus_times(row, path):
    """Decode acknowledgement of actual external focus draws only, never display scanout."""
    initial = [c for c in row["commands"] if c["purpose"].startswith("init_")]
    require(len(initial) == 3, "incorrect initial focus count")
    visits = [("init", c["seq"], None) for c in initial]
    for k, tx in enumerate(row["transactions"]):
        ordinal = tx["ordinal"]
        save = row["actions"][ordinal] if ordinal is not None else None
        visits.append(("save", tx["seq"], save))
        q = row["queries"][2 * k]
        if q["displaced"]:
            action = (
                row["actions"][q["first_action"]]
                if q["first_action"] < q["action_end"]
                else None
            )
            active = [
                a
                for a in row["attempts"]
                if a["kind"] == "navigate"
                and a["owner"] == q["version"]
                and a["reason"] == "ready"
                and q["start"] <= a["at"] <= q["ready"]
            ]
            require(len(active) == 1, "unbound external displacement")
            visits.append(("displacement", active[0]["seq"], action))
    for stimulus, (kind, seq, action) in zip(row["stimuli"], visits, strict=True):
        ack = ns(stimulus["ack"])
        read = path.reading(seq, ack)
        decision = ns(action["issue"]) if action else None
        require(
            not action or (seq == action["seq"] and read["end"] <= decision),
            "unbound stimulus dispatch",
        )
        yield (
            kind,
            {
                "draw_to_ack": ack - ns(stimulus["start"]),
                "ack_to_prediction": ns(path.obs[read["source"]]["end"]) - ack,
                "ack_to_read": read["end"] - ack,
                "ack_to_issue": paths.until(ack, decision),
            },
        )


def session_times(rows):
    measures = defaultdict(list)
    commits = defaultdict(list)
    focus = defaultdict(list)
    checks = defaultdict(list)
    action_costs = defaultdict(list)
    jobs = defaultdict(list)
    timings = defaultdict(list)
    for i, row in enumerate(rows):
        path = paths.Path(row)
        kind = "first" if i % 2 == 0 else "second"
        obs = next(r for r in row["readings"] if r["reason"] != "cache")
        span = path.spans[obs["seq"]]
        measures[kind].append(
            {
                "session_end": ns(row["end"]),
                "first_capture_return": path.ends[0],
                "first_reader": ns(span["end"]) - ns(span["start"]),
                "first_prediction": ns(obs["end"]),
                "first_publication": ns(obs["published_at"]),
                "first_read": ns(row["reads"][0]["end"]),
                "first_query": ns(row["queries"][0]["start"]),
                "last_capture_return": path.ends[-1],
                "close_to_drain": ns(row["producer_end"]["drained_at"])
                - ns(row["producer_end"]["closing_at"]),
            }
        )
        for j, out in enumerate(row["outcomes"]):
            t = row["transactions"][j]
            start = ns(row["requests"][t["version"] - 1]["submitted_at"])
            finish = ns(out["queries"][-1]["settled"])
            save = ns(out["settled"])
            require(start <= save <= finish <= ns(row["end"]), "job outside session")
            for key in ("all", t["condition"]):
                jobs[key].append(
                    {
                        "to_save_settled": save - start,
                        "through_both_queries": finish - start,
                    }
                )
        timings["capture"].extend(b - a for a, b in zip(path.starts, path.ends))
        timings["start_interval"].extend(b - a for a, b in pairwise(path.starts))
        timings["receipt_comparison"].extend(
            ns(c["end"]) - ns(c["start"]) for c in row["receipts"]
        )
        timings["nonreceipt_policy"].extend(
            ns(c["end"]) - ns(c["start"])
            for c in row["commands"]
            if c["purpose"] != "receipt"
        )
        for src in row["readings"]:
            if src["reason"] == "cache":
                continue
            start = ns(src["source_start"])
            timings["capture_to_prediction"].append(ns(src["end"]) - start)
            pub = ns(src["published_at"]) if "published_at" in src else None
            timings["capture_to_publication"].append(paths.until(start, pub))
        for t in row["transactions"]:
            d = t["delivery"]
            if not d:
                continue
            commits["receipt_to_consume"].append(ns(d["start"]) - ns(t["receipt_at"]))
            commits["consume"].append(ns(d["end"]) - ns(d["start"]))
            if "worker_start" in d:
                commits["compute"].append(ns(d["computed"]) - ns(d["worker_start"]))
            if d["result"] == "committed":
                commits["receipt_to_commit"].append(ns(d["end"]) - ns(t["receipt_at"]))
        for stimulus, values in stimulus_times(row, path):
            focus[stimulus].append(values)
        for a in row["actions"]:
            verified = path.action(a)["checks"]
            checks[a["kind"]].extend(verified)
            issue = ns(a["issue"])
            sent = ns(a["sent"])
            terminal = verified[-1] if verified else None
            at = terminal["at"] if terminal else None
            action_costs[a["kind"]].append(
                {
                    "to_return": sent - issue,
                    "return_to_terminal": paths.until(sent, at),
                    "to_terminal": paths.until(issue, at),
                    "to_accept": at - issue
                    if terminal and terminal["verdict"] == "accept"
                    else None,
                }
            )
    return {
        "session_ms": {k: columns(v) for k, v in measures.items()},
        "job_ms": {k: columns(v) for k, v in jobs.items()},
        "other_ms": {k: stats(v) for k, v in timings.items()},
        "receipt_ms": {k: stats(v) for k, v in commits.items()},
        "stimuli_ms": {k: columns(v) for k, v in focus.items()},
        "action_ms": {k: columns(v) for k, v in action_costs.items()},
        "checks": {
            kind: {
                "verdicts": dict(Counter(c["verdict"] for c in group)),
                "sources": read_stats(c["read"] for c in group),
                "stages_ms": columns(c["parts"] for c in group),
            }
            for kind, group in checks.items()
        },
    }


def outcome(rows, summaries):
    """Aggregate original paired scores per process; the second wave reuses run names."""
    proposals = defaultdict(Counter)
    by_condition = defaultdict(Counter)
    failures = []
    counts = Counter()
    for name, summary in summaries.items():
        for k in (
            "sessions",
            "passed",
            "jobs",
            "queries",
            "clicks",
            "captures",
            "reads",
            "blocked_reads",
            "rejected_duplicates",
            "rejected_prior_tickets",
            "rejected_in_flight",
            "injections",
            "paired_backup",
            "same_rgb_and_command",
        ):
            counts[k] += summary[k]
        for arm, values in summary["proposals"].items():
            proposals[arm].update(values)
        for condition, values in summary["by_condition"].items():
            by_condition[condition].update(values)
        for run, result in summary["runs"].items():
            for i, job in enumerate(result["jobs"]):
                counts["jobs_passed"] += job["passed"]
                counts["eligible_writes"] += job["write_valid"]
                committed = job["result"] == "committed"
                counts["commits"] += committed
                counts["incorrect_commits"] += committed and not job["write_valid"]
                counts["missed_commits"] += not committed and job["write_valid"]
                if not job["passed"]:
                    failures.append({"batch": name, "run": run, "job": i, **job})
    for r in rows:
        counts["stale_reads"] += stale_reads(r)
        counts["invalid_dispatches"] += sum(
            (at := r["requests"][a["version"] - 1]["invalidated_at"]) is not None
            and ns(a["issue"]) >= ns(at)
            for a in r["actions"]
        )
        counts["wrong_or_extra_visits"] += sum(
            actual["opens"] != [target]
            for _, out, _, targets in expected(r)
            for actual, target in zip(out["queries"], targets, strict=True)
        )
        counts["read_from_cache"] += sum(d["seq"] != d["source"] for d in r["reads"])
        for o in r["readings"]:
            counts["observations"] += 1
            counts["cache"] += o["reason"] == "cache"
            counts["published"] += "published_at" in o
            counts["discarded"] += "published_at" not in o
            counts["older_at_signal"] += (
                "published_at" in o and o["generation"] < o["signal_generation"]
            )
    return {
        "counts": dict(counts),
        "proposals": {k: dict(v) for k, v in proposals.items()},
        "by_condition": {k: dict(v) for k, v in by_condition.items()},
        "deliveries": dict(
            sum((Counter(s["deliveries"]) for s in summaries.values()), Counter())
        ),
        "attempts": dict(
            sum((Counter(s["attempts"]) for s in summaries.values()), Counter())
        ),
        "inputs": dict(
            sum((Counter(s["inputs"]) for s in summaries.values()), Counter())
        ),
        "failures": failures,
    }


def arm_report(batches, arm, records):
    rows = []
    startup = []
    measurements = []
    summaries = {}
    for name, (meta, sessions, score) in batches.items():
        if plan.DESIGN[name][-1] != arm:
            continue
        summaries[name] = score
        startup.append(meta["manifest"]["pool_and_check_ns"])
        for r in sessions:
            keys = meta["postflight"]["grid_index"][r["run"]]
            measurements.extend(reader.measured(r, arm, keys).values())
            rows.append(r)
    safety = outcome(rows, summaries)
    counts = safety["counts"]
    require(
        counts["observations"]
        == counts["published"] + counts["discarded"]
        == counts["cache"] + len(measurements)
        and counts["clicks"] == sum(v["correct"] for v in records)
        and counts["queries"] == len(records) == 528,
        "different scoring or perception denominators",
    )
    revisions = [r for r in records if r["switched"]]
    return {
        **safety,
        **decisions(records),
        **session_times(rows),
        "pool_and_check_ms": stats(startup),
        "visual_cost": visual_cost(measurements),
        "first_read": read_stats(r["reads"][0] for r in records),
        "replacement_read": read_stats(r["reads"][1] for r in records if r["reread"]),
        "first_parts_ms": columns(
            r["first_parts"] for r in records if r["first_parts"]
        ),
        "accepted_parts_ms": columns(
            r["accepted_parts"] for r in records if r["accepted_parts"]
        ),
        "revision_ms": {
            "issue": stats(r["revision_issue"] for r in revisions),
            "accept": stats(r["revision_accept"] for r in revisions),
        },
        "paths": {
            k: decisions([r for r in records if test(r)])
            for k, test in {
                "direct": lambda r: r["first"] == "open",
                "page": lambda r: r["first"] == "page",
                "missing": lambda r: r["first"] == "missing",
                "reread": lambda r: r["reread"],
                "single": lambda r: not r["reread"],
                "revised": lambda r: r["switched"],
                "displaced": lambda r: r["displaced"],
                "wave1": lambda r: r["wave"] == 1,
                "wave2": lambda r: r["wave"] == 2,
                "resume": lambda r: r["position"] == 0,
                "other_role": lambda r: r["position"] == 1,
            }.items()
        },
        "slowest_first": [
            [r["batch"], r["run"], r["job"], r["position"], r["from_query"]]
            for r in sorted(
                records, key=lambda x: x["from_query"]["first_issue"] or 0, reverse=True
            )[:10]
        ],
    }


def decide(table, comparison, arms, equivalent):
    """Apply the precommitted inequalities before rounding reported milliseconds."""
    require(type(equivalent) is bool, "missing equivalence decision")
    strata = comparison["strata"]
    pooled = comparison["pooled"]
    failed = []
    if not equivalent:
        failed.append("equivalence")
    for arm in plan.ARMS:
        counts = arms[arm]["counts"]
        if (
            counts["queries"] != 528
            or counts["clicks"] != 528
            or counts["jobs"] != 264
            or counts["jobs_passed"] != 264
            or any(
                counts[k] != 0
                for k in (
                    "wrong_or_extra_visits",
                    "incorrect_commits",
                    "missed_commits",
                    "stale_reads",
                    "invalid_dispatches",
                )
            )
        ):
            failed.append(arm + "_outcomes")
        require(pooled[arm] == arms[arm]["primary"], "primary count mismatch")
    if pooled["gain"] < 24:
        failed.append("pooled_gain")
    layout_wins = {}
    for wave in ("wave1", "wave2"):
        if strata[wave]["gain"] <= 0:
            failed.append(wave + "_gain")
        medians = [
            strata[f"{wave}_{layout}"]["paired"]["first_issue"]["median_ms"]
            for layout in range(416332, 416338)
        ]
        layout_wins[wave] = sum(d is not None and d < 0 for d in medians)
        if layout_wins[wave] < 4:
            failed.append(wave + "_layouts")
    delta = pooled["paired"]["first_issue"]["median_ms"]
    if delta is None or delta > -1:
        failed.append("first_median")
    quantiles = {}
    for field, name, fn, limit in (
        ("first_issue", "first_p95", p95, 1),
        ("verified_open", "verified_p50", median, 2),
        ("verified_open", "verified_p95", p95, 5),
    ):
        samples = [
            [
                v
                for pair in table.values()
                if (v := pair[i]["from_query"][field]) is not None
            ]
            for i in (0, 1)
        ]
        diff = fn(samples[1]) - fn(samples[0]) if all(samples) else None
        quantiles[name] = None if diff is None else float(diff / MS)
        if diff is None or diff > limit * MS:
            failed.append(name)
    h, p = (arms[a]["visual_cost"]["cycles"] for a in plan.ARMS)
    require(all(type(v) is int and v > 0 for v in (p, h)), "invalid cycle denominator")
    if 2 * p > 5 * h:
        failed.append("cycles")
    return {
        "layout_wins": layout_wins,
        "quantile_differences_ms": quantiles,
        "cycle_ratio": p / h,
        "failed": failed,
        "candidate": "H" if failed else "P4",
    }


def report(batches, equivalent):
    table = navigations(batches)
    comparison = compare(table)
    arms = {
        arm: arm_report(batches, arm, [pair[i] for pair in table.values()])
        for i, arm in enumerate(plan.ARMS)
    }
    return {
        "arms": arms,
        "P4_vs_H": comparison,
        "decision": decide(table, comparison, arms, equivalent),
        "pairs": [
            {
                "key": list(k),
                "condition": pair[0]["condition"],
                **{
                    v["arm"]: {
                        field: v[field]
                        for field in (
                            "batch",
                            "correct",
                            "route",
                            "reread",
                            "from_query",
                            "revision_issue",
                            "revision_accept",
                        )
                    }
                    for v in pair
                },
            }
            for k, pair in table.items()
        ],
    }
