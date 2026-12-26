"""Post hoc session timing and role-specific errors on an immutable live trace."""

import argparse
from collections import Counter

from ..paired.audit import latency
from ..paired.evidence import load, require, write
from .archive import ARCHIVE, archived
from .score import timing


def commits(rows):
    """Separate time to schedule, actual candidate work, and final verification."""
    events = []
    for row in rows:
        for tx in row["transactions"]:
            d = tx["delivery"]
            if d is None or d["result"] != "committed":
                continue
            stamps = [
                tx["receipt_at"],
                d["start"],
                d["worker_start"],
                d["computed"],
                d["worker_end"],
                d["end"],
            ]
            require(stamps == sorted(stamps), "commit order")
            events.append(
                {
                    "run": row["run"],
                    "condition": tx["condition"],
                    "ordinal": tx["ordinal"],
                    "receipt_to_commit": round(stamps[-1] - stamps[0], 6),
                    "receipt_to_consume": round(stamps[1] - stamps[0], 6),
                    "validation_and_queue": round(stamps[2] - stamps[1], 6),
                    "candidate": round(stamps[3] - stamps[2], 6),
                    "worker_return": round(stamps[4] - stamps[3], 6),
                    "resume_and_revalidate": round(stamps[5] - stamps[4], 6),
                }
            )
    return sorted(events, key=lambda e: -e["receipt_to_commit"])


def by_role(rows, runs):
    counts = {
        name: {"work": Counter(), "backup": Counter()}
        for name in runs[rows[0]["run"]]["arms"]
    }
    for row in rows:
        record = runs[row["run"]]
        for i, q in enumerate(row["queries"]):
            role = ("work", "backup")[q["role"]]
            target = record["targets"][i]
            for name, detail in record["arms"].items():
                stats = counts[name][role]
                actual = detail["proposed"][i]
                stats["queries"] += 1
                stats["correct"] += int(actual == target)
                stats["wait"] += int(actual == "-")
                stats["wrong_window"] += int(actual not in ("-", target))
    return {
        name: {role: dict(x) for role, x in per_role.items()}
        for name, per_role in counts.items()
    }


def breakdown(rows):
    """Latency from the initial query, including supersession and view changes."""
    data = {
        k: []
        for k in (
            "wait_for_source",
            "source_capture",
            "capture_to_prediction",
            "prediction_to_read",
            "read_to_decision",
            "decision_to_issue",
        )
    }
    until_read = total = 0.0
    for row in rows:
        reads = {r["seq"]: r for r in row["reads"]}
        predictions = {o["seq"]: o for o in row["readings"]}
        for q in row["queries"]:
            c = row["commands"][q["first_command"]]
            read = reads[c["seq"]]
            obs = predictions[read["source"]]
            capture = row["captures"][read["source"] - 1]
            if q["first_action"] == q["action_end"]:
                continue
            issue = row["actions"][q["first_action"]]["issue"]
            stamps = [
                q["start"],
                capture["start"],
                capture["end"],
                obs["end"],
                read["end"],
                c["end"],
                issue,
            ]
            require(stamps == sorted(stamps), "query timing")
            for key, left, right in zip(data, stamps[:-1], stamps[1:], strict=True):
                data[key].append(right - left)
            until_read += read["end"] - q["start"]
            total += issue - q["start"]
    return {
        "ms": {k: latency(xs) for k, xs in data.items()},
        "fraction_of_total_time_before_read": round(until_read / total, 6)
        if total
        else None,
    }


def report(rows, summary):
    # The split follows execution order, including alternation of the two
    # backup windows. It is descriptive and cannot identify CPU placement.
    require(len(rows) % 2 == 0 and len(rows) > 0, "incomplete paired sessions")
    half = len(rows) // 2

    def partition(section):
        return {
            "runs": [r["run"] for r in section],
            "ms": timing(section),
            "to_first_action": breakdown(section),
        }

    return {
        "scope": "Post hoc; actual session order; all sessions retained. Only Delta issued inputs.",
        "sessions": [partition([r]) for r in rows],
        "first_half": partition(rows[:half]),
        "second_half": partition(rows[half:]),
        "all": partition(rows),
        "commits_ms": commits(rows),
        "by_role": by_role(rows, summary["runs"]),
        "predictions": sum(len(r["readings"]) for r in rows),
        "published": sum("published_at" in o for r in rows for o in r["readings"]),
        "drained_unpublished": sum(len(r["producer_end"]["unpublished"]) for r in rows)
        if "producer_end" in rows[0]
        else None,
        "published_while_closing": sum(
            o.get("signal_closing", False) for r in rows for o in r["readings"]
        )
        if "producer_end" in rows[0]
        else None,
        "wait_checks": sum(
            c["verdict"] == "wait"
            for r in rows
            for a in r["actions"]
            for c in a["checks"]
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+")
    for name in parser.parse_args().ids:
        meta, records, summary = archived(name)
        result = report(records, summary)
        path = ARCHIVE / f"{name}-diagnostics.json"
        if path.exists():
            require(load(path) == result, "changed timing decomposition")
        else:
            write(path, result)
        print(
            name,
            "Reader P50/P95 in session order",
            *[
                result[k]["ms"]["reader_forward"]["p50_p95"]
                for k in ("first_half", "second_half")
            ],
        )
