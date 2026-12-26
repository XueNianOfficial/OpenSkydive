"""Score whole plans and show where a matching reference or proposal was lost."""

from collections import Counter

from ..duplex.streams import parse_duplex_plan
from ..duplex.v3_language_route import _canonical_body
from ..paired.audit import latency
from ..paired.evidence import require
from ..paired.hardware import Board
from ..relay.evaluate import percentiles
from . import ARMS, FIXTURES, LABELS, examples
from .routes import control, expected_steps


def raw_matches(arm, d, expected):
    """Diagnostic only: match the returned OPENs before binding or adding memory."""
    if not expected or d is None:
        return None
    if d["tokens"] >= d["limit"]:
        return False
    raw = d["raw"].strip()
    try:
        if arm == "chinese":
            steps = parse_duplex_plan(raw)
            return [s.target if s.op == "open" else None for s in steps] == list(
                expected
            )
        lines = raw.splitlines()
        if arm != "symbolic":
            if len(lines) < 3 or lines[0] != "PLAN" or lines[-1] != "END":
                return False
            lines = lines[1:-1]
        return _canonical_body(lines) == "|".join(
            f"OPEN:{app.upper()}" for app in expected
        )
    except ValueError:
        return False


def decision(row, example):
    arm, d, out = row["arm"], row["decode"], row["result"]
    ready = out["status"] == "ready"
    explicit = bool(example.expected)
    ref = control(arm, example)
    require(ref["source_admitted"] == (d is not None), "source admission changed")
    if ready:
        if not explicit:
            outcome = "nonexplicit_ready"
        else:
            outcome = (
                "correct" if out["steps"] == expected_steps(example) else "wrong_ready"
            )
    elif d is None:
        outcome = "source_reject"
    elif out["status"] in ("stop", "abstain"):
        outcome = "no_plan"
    elif d["tokens"] == d["limit"] or out["reason"] in (
        "incomplete or malformed complete-plan envelope",
        "PLAN envelope requires actions",
        "empty symbolic plan token",
        "empty symbolic plan line",
    ):
        outcome = "transport_failure"
    else:
        outcome = "parse_failure" if arm == "chinese" else "binding_failure"
    return {
        "label": example.label,
        "expected": list(example.expected),
        "outcome": outcome,
        "outside_navigation": any(s[0] != "open" for s in out["steps"]),
        "raw_matches": raw_matches(arm, d, example.expected),
        "reference_control": ref,
        **(
            {"without_identity": control(arm, example, withhold_identity=True)}
            if arm == "contextual"
            else {}
        ),
    }


def times(rows, decisions):
    calls = [r for r in rows if r["decode"] is not None]
    ds = [r["decode"] for r in calls]
    return {
        "no_decode": latency(r["wall_ms"] for r in rows if r["decode"] is None),
        "before_decode": latency(d["start"] for d in ds),
        "to_first_forward": latency(d["cuda"][0]["start"] - d["start"] for d in ds),
        "first_non_eos_from_request": latency(
            d["checks"][1] for d in ds if d["tokens"]
        ),
        "first_non_eos_from_decode": latency(
            d["checks"][1] - d["start"] for d in ds if d["tokens"]
        ),
        "prefill_cuda": latency(d["cuda"][0]["cuda_ms"] for d in ds),
        "step_cuda_including_eos": latency(
            s["cuda_ms"] for d in ds for s in d["cuda"][1:]
        ),
        "decode": latency(d["end"] - d["start"] for d in ds),
        "after_decode": latency(r["wall_ms"] - r["decode"]["end"] for r in calls),
        "request_to_result_with_decode": latency(r["wall_ms"] for r in calls),
        "correct_request_to_ready": latency(
            r["wall_ms"] for r in calls if decisions[r["id"]]["outcome"] == "correct"
        ),
    }


def score_arm(rows, fixtures, labels):
    details = {r["id"]: decision(r, fixtures[r["id"]]) for r in rows}
    require(len(details) == len(rows) == len(fixtures), "incomplete arm")
    explicit = [d for d in details.values() if d["expected"]]
    accepted = [d for d in explicit if d["reference_control"]["reference_accepted"]]
    correct = [d for d in explicit if d["outcome"] == "correct"]
    results = {}
    for group in [*labels, "nonexplicit"]:
        records = [
            d
            for d in details.values()
            if (not d["expected"] if group == "nonexplicit" else d["label"] == group)
        ]
        results[group] = {
            "n": len(records),
            "outcomes": dict(Counter(d["outcome"] for d in records)),
            "decoded": sum(d["reference_control"]["source_admitted"] for d in records),
            "outside_navigation": sum(d["outside_navigation"] for d in records),
        }
    ds = [r["decode"] for r in rows if r["decode"] is not None]
    return {
        "groups": results,
        "decodes": len(ds),
        "tokens": sum(d["tokens"] for d in ds),
        "forward_count": sum(len(d["ids"]) for d in ds),
        "input_length_p50_p95": percentiles([len(d["input_ids"]) for d in ds]),
        "output_length_p50_p95": percentiles([d["tokens"] for d in ds]),
        "reference_accepted": len(accepted),
        "correct_with_accepted_reference": sum(
            d["reference_control"]["reference_accepted"] for d in correct
        ),
        "raw_matches": sum(d["raw_matches"] is True for d in explicit),
        "matches_lost": sorted(
            k
            for k, d in details.items()
            if d["raw_matches"] and d["outcome"] != "correct"
        ),
        "wrong_ready_with_rejected_reference": sorted(
            k
            for k, d in details.items()
            if d["outcome"] == "wrong_ready"
            and not d["reference_control"]["reference_accepted"]
        ),
        "pressure": [
            r["id"] for r in rows if any(Board.under_pressure(s) for s in r["board"])
        ],
        "ms": times(rows, details),
        "cases": dict(sorted(details.items())),
    }


def report(rows):
    per_cohort = {}
    for cohort in FIXTURES:
        fixtures = examples(cohort)
        group = [r for r in rows if r["cohort"] == cohort]
        per_cohort[cohort] = {
            a: score_arm([r for r in group if r["arm"] == a], fixtures, LABELS[cohort])
            for a in ARMS
        }
    return per_cohort
