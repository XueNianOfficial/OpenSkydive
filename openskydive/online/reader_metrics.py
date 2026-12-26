"""Compare initial query decisions across thread schedules on the frozen page tasks."""

from collections import Counter
from itertools import pairwise
from statistics import median

from ..paired.audit import latency, stale_reads
from ..paired.evidence import require
from .audit import expected
from .publication_study import durations, outcomes, sources
from .score import job_result

ISSUE = "initial_query_to_first_issue"
OPEN = "initial_query_to_first_open"
ACCEPT = "initial_query_to_verified_open"
PROPOSAL = "initial_query_to_proposal"
STAGES = (
    "wait_for_source",
    "source_capture",
    "queue_after_capture",
    "worker_and_resize",
    "apply_and_check",
    "before_hook",
    "reader",
    "after_hook",
    "restore_and_check",
    "pool_and_resume",
    "publication",
    "published_to_read",
    "read_to_proposal",
    "proposal_to_dispatch",
)


def steps(row):
    """Use original sources for compute costs and the delivered signal for read lag."""
    readings = {o["seq"]: o for o in row["readings"]}
    reads = {r["seq"]: r for r in row["reads"]}
    spans = sources(row)
    scopes = dict(zip(spans, row["reader_affinity"], strict=True))
    jobs = [job_result(row, i, *v) for i, v in enumerate(expected(row))]
    for i, q in enumerate(row["queries"]):
        job, pos = divmod(i, 2)
        first = row["commands"][q["first_command"]]
        rd = reads[q["initial_seq"]]
        seq = rd["source"]
        capture = row["captures"][seq - 1]
        obs = readings[seq]
        emitted = readings[rd["seq"]]
        span, scope = spans[seq], scopes[seq]
        actions = row["actions"][q["first_action"] : q["action_end"]]
        stamps = [
            q["start"],
            capture["start"],
            capture["end"],
            obs["start"],
            scope["start"],
            scope["bound_at"],
            span["start"],
            span["end"],
            scope["returned_at"],
            scope["end"],
            obs["end"],
            obs["published_at"],
            rd["end"],
            first["end"],
        ]
        if actions:
            stamps.append(actions[0]["issue"])
        require(
            stamps == sorted(stamps)
            and obs["published_at"] <= emitted["published_at"] <= rd["end"],
            "out-of-order decision path",
        )
        intervals = [round(y - x, 6) for x, y in pairwise(stamps)]
        if not actions:
            intervals.append(None)
        stages = dict(zip(STAGES, intervals, strict=True))
        issue = round(actions[0]["issue"] - q["start"], 6) if actions else None
        ok = jobs[job]["navigation"][pos]
        yield (
            (row["run"], job, pos),
            {
                "condition": jobs[job]["condition"],
                "source": seq,
                "class": [span["before_class"], span["after_class"]],
                "first": actions[0]["kind"] if actions else "missing",
                "reread": q["displaced"] or q["command"] != q["first_command"],
                "issue": issue,
                "correct": ok,
                "before_read": round(rd["end"] - q["start"], 6),
                "stages": stages,
                "signal_to_read": round(rd["end"] - emitted["published_at"], 6),
                "identity": {
                    "source_rgb": capture["rgb"],
                    "event": first["event"],
                    "scores": obs["scores"],
                    "cells": obs["cells"],
                    "logits": first["logits"],
                    "first_proposal": first["proposal"],
                    "selected": q["proposal"],
                    "visits": row["outcomes"][job]["queries"][pos]["opens"],
                },
            },
        )


def paths(rows):
    data = {}
    for row in rows:
        for k, v in steps(row):
            require(k not in data, "duplicate decision")
            data[k] = v
    return data


def success(item):
    return item["correct"] and item["issue"] is not None and item["issue"] < 30


def deadlines(rows):
    """Post-hoc counts using a single origin, including missed and superseded queries."""
    counts = dict.fromkeys(
        (
            "started_capture",
            "captured",
            "predicted",
            "published",
            "read",
            "proposed",
            "issued",
            "opened",
            "verified",
        ),
        0,
    )
    for row in rows:
        reads = {d["seq"]: d for d in row["reads"]}
        predictions = {o["seq"]: o for o in row["readings"]}
        for q in row["queries"]:
            rd = reads[q["initial_seq"]]
            source = predictions[rd["source"]]
            frame = row["captures"][source["seq"] - 1]
            actions = row["actions"][q["first_action"] : q["action_end"]]
            opens = [a for a in actions if a["kind"] == "open"]
            stamps = [
                frame["start"],
                frame["end"],
                source["end"],
                source["published_at"],
                rd["end"],
                row["commands"][q["first_command"]]["end"],
                actions[0]["issue"] if actions else None,
                opens[0]["issue"] if opens else None,
                next(
                    (
                        c["at"]
                        for a in opens
                        for c in a["checks"]
                        if c["verdict"] == "accept"
                    ),
                    None,
                ),
            ]
            for stage, t in zip(counts, stamps, strict=True):
                counts[stage] += int(t is not None and round(t - q["start"], 6) < 30)
    return counts


def first_decisions(records):
    measured = [r for r in records if r["issue"] is not None]
    total = sum(r["issue"] for r in measured)
    return {
        "queries": len(records),
        "correct": sum(r["correct"] for r in records),
        "deadline_and_correct": sum(success(r) for r in records),
        "issue": latency(r["issue"] for r in records),
        "before_read_fraction": round(
            sum(r["before_read"] for r in measured) / total, 6
        )
        if total
        else None,
        "stages": {k: latency(r["stages"][k] for r in measured) for k in STAGES},
        "signal_to_read": latency(r["signal_to_read"] for r in measured),
    }


def describe(rows):
    data = paths(rows)
    info = outcomes(rows)
    scopes = [s for r in rows for s in r["reader_affinity"]]
    info["affinity_ms"] = {
        "application": latency(s["bound_at"] - s["start"] for s in scopes),
        "restoration": latency(s["end"] - s["returned_at"] for s in scopes),
        "scope": latency(s["end"] - s["start"] for s in scopes),
    }
    info["stale_reads"] = sum(stale_reads(r) for r in rows)
    info["wrong_or_extra_visits"] = sum(
        actual["opens"] != [target]
        for r in rows
        for (_, out, _, targets) in expected(r)
        for actual, target in zip(out["queries"], targets, strict=True)
    )
    info["decisions"] = first_decisions(list(data.values()))
    info["strata"] = {
        key: first_decisions([d for d in data.values() if predicate(d)])
        for key, predicate in {
            "first_page": lambda d: d["first"] == "page",
            "first_open": lambda d: d["first"] == "open",
            "reread": lambda d: d["reread"],
            "single_read": lambda d: not d["reread"],
        }.items()
    }
    worst = sorted(
        [k for k, v in data.items() if v["issue"] is not None],
        key=lambda k: -data[k]["issue"],
    )[:5]
    info["longest_dispatches"] = [
        {
            "key": list(k),
            **{name: v for name, v in data[k].items() if name != "identity"},
        }
        for k in worst
    ]
    return info


def compare_paths(left, right):
    require(left.keys() == right.keys() and left, "unmatched scheduling queries")
    wins = Counter((success(left[k]), success(right[k])) for k in left)
    names = next(iter(left.values()))["identity"].keys()
    equal = {
        name: sum(left[k]["identity"][name] == right[k]["identity"][name] for k in left)
        for name in names
    }
    return {
        "queries": len(left),
        "deadline_and_correct": {
            "both": wins[True, True],
            "H_only": wins[True, False],
            "control_only": wins[False, True],
            "neither": wins[False, False],
        },
        "equal": equal,
        "differences": [
            {
                "key": list(k),
                "fields": [
                    n
                    for n in names
                    if left[k]["identity"][n] != right[k]["identity"][n]
                ],
            }
            for k in left
            if left[k]["identity"] != right[k]["identity"]
        ],
    }


def delta(left, right):
    require(left.keys() == right.keys() and left, "unmatched scheduling events")
    diff = [
        left[k] - right[k] for k in left if left[k] is not None and right[k] is not None
    ]
    return {
        "total": len(left),
        "H": latency(left.values()),
        "control": latency(right.values()),
        "both_measured": len(diff),
        "median_H_minus_control_ms": round(median(diff), 6) if diff else None,
    }


def compare(rows, control):
    left, right = rows["H"], rows[control]
    require(
        [r["schedule"] for r in left] == [r["schedule"] for r in right],
        "mismatched scheduling order",
    )
    a, b = durations(left), durations(right)
    return {
        "control": control,
        **compare_paths(paths(left), paths(right)),
        "paired": {
            k: delta(a[k], b[k])
            for k in (
                PROPOSAL,
                ISSUE,
                OPEN,
                ACCEPT,
                "initial_source_reader",
                "initial_source_capture_to_publication",
                "receipt_to_commit",
            )
        },
    }


def decision(arms, layouts):
    h, a = arms["H"], arms["A"]
    diffs = [
        item["H-A"]["paired"][ISSUE]["median_H_minus_control_ms"] for item in layouts
    ]
    gains = sum(x is not None and x < 0 for x in diffs)
    better = (
        h["decisions"]["deadline_and_correct"] > a["decisions"]["deadline_and_correct"]
    )
    safe = (
        h["wrong_or_extra_visits"] <= a["wrong_or_extra_visits"]
        and h["writes"]["incorrect_commits"] <= a["writes"]["incorrect_commits"]
        and h["stale_reads"] <= a["stale_reads"]
    )
    return {
        "layouts_with_negative_median": gains,
        "more_deadline_successes": better,
        "no_increase_in_errors": safe,
        "consider_H_for_followup": len(diffs) == 6 and gains >= 4 and better and safe,
    }
