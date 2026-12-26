"""Separate actions already issued when a new request arrives from stale dispatch."""

import argparse
from collections import Counter

from ..paired.archive import ARCHIVE, archived
from ..paired.audit import latency, paired
from ..paired.evidence import load, require, write
from .live import live_arms


def event(r):
    old, new = r["requests"]
    cutoff = new["submitted_at"]
    issue = r["boundaries"][::2]
    returned = r["boundaries"][1::2]
    require(
        len(r["received"]) == len(issued := r["actions"]),
        "expected browser event for each input",
    )
    before = []
    for a, b, c, e in zip(issued, issue, returned, r["received"], strict=True):
        if a["version"] == 1:
            before.append(
                {
                    "kind": a["kind"],
                    "goal": a["goal"],
                    "issued_ms": b["at"],
                    "returned_ms": c["at"],
                    "outcome": e,
                    "overlaps_submission": b["at"] < cutoff <= c["at"],
                    "after_submission": b["at"] >= cutoff,
                }
            )
    q = r["decoding"][0]
    return {
        "run": r["run"],
        "early": r["task"]["early"],
        "first_old_release_ms": q["published"][0][0] if q["published"] else None,
        "old_issues": before,
        "replacement_ms": cutoff,
        "invalidated_ms": old["invalidated_at"],
        "first_new_issue_ms": next((t["at"] for t in issue if t["version"] == 2), None),
        "opened": r["opened"],
        "expected": r["task"]["visits"],
        "last_window": r["last_window"],
        "passed": r["success"],
        "strict": r["strict"],
    }


def group(rows):
    early = [event(r) for r in rows if r["task"]["early"]]
    old = [a for e in early for a in e["old_issues"]]
    no_timer = [r for r in rows if not r["task"]["early"]]
    sub30 = [
        r
        for r in rows
        if r["first_action_ms"] is not None and r["boundaries"][0]["at"] < 30
    ]
    actions = [a for r in sub30 for a in r["actions"][:1]]
    return {
        "trials": len(rows),
        "timer_trials": len(early),
        "before_timer_replacement": dict(
            Counter(a["kind"] for a in old if not a["after_submission"])
        ),
        "overlapping_timer_replacement": sum(a["overlaps_submission"] for a in old),
        "at_or_after_timer_replacement": sum(a["after_submission"] for a in old),
        "all_timer_failures": [e["run"] for e in early if not e["passed"]],
        "reached_final_window": sum(
            e["last_window"] == e["expected"][-1] for e in early
        ),
        "first_input_under_30": len(actions),
        "sub30_kind": dict(Counter(a["kind"] for a in actions)),
        "sub30_pass": sum(r["success"] for r in sub30),
        "sub30_strict": sum(r["strict"] for r in sub30),
        "sub30_prior_to_timer_revision": sum(
            bool(r["task"]["early"] and r["actions"][0]["version"] == 1) for r in sub30
        ),
        "without_timer_first_input": latency(
            r["boundaries"][0]["at"] for r in no_timer if r["actions"]
        ),
        "without_timer_first_open": latency(
            next(
                (
                    r["boundaries"][2 * i]["at"]
                    for i, a in enumerate(r["actions"])
                    if a["kind"] == "open"
                ),
                None,
            )
            for r in no_timer
        ),
        "without_timer_pass": sum(r["success"] for r in no_timer),
        "without_timer_strict": sum(r["strict"] for r in no_timer),
        "early_details": early,
    }


def compute(name):
    _, rows, _ = archived(name)
    arms = live_arms(rows)
    return {
        "arms": {arm: group([r for r in rows if r["mode"] == arm]) for arm in arms},
        "paired_without_timer": {
            f"{test}_minus_{ref}": {
                key: paired([r for r in rows if not r["task"]["early"]], test, ref, key)
                for key in ("first_action_ms", "e2e_ms")
            }
            for ref, test in zip(arms[:2], arms[2:], strict=True)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+")
    for name in parser.parse_args().ids:
        result = compute(name)
        path = ARCHIVE / f"{name}-replacement.json"
        if path.exists():
            require(load(path) == result, "changed replacement audit")
        else:
            write(path, result)
        for arm, r in result["arms"].items():
            print(
                name,
                arm,
                r["first_input_under_30"],
                r["sub30_pass"],
                r["before_timer_replacement"],
                r["all_timer_failures"],
            )
