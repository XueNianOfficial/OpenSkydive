"""Summaries on a locked set of paired return windows, including misses."""

from collections import Counter, defaultdict
from itertools import product

from .instant_veto_design import CADENCES, SCENES, SIZE, VISIBLE
from .source_study import DEADLINE, LAG

ARMS = ("instant", "veto")


def _validate(row):
    original, veto = (row[k] for k in ARMS)
    if row["first"] == "none":
        if row != {"instant": "none", "veto": "none", "first": "none"}:
            raise ValueError("no proposal cannot dispatch")
        return
    if row["first"] not in ("right", "wrong") or original not in (
        "right",
        "wrong",
        "preempt",
    ):
        raise ValueError("invalid outcome")
    if (
        type(row["first_ms"]) is not int
        or type(row["scheduled_ms"]) is not int
        or row["first_ms"] < 0
        or row["scheduled_ms"] != row["first_ms"] + LAG
    ):
        raise ValueError("invalid virtual queue timing")
    followup = row["followup"]
    if followup not in ("preempt", "agree", "conflict", "missing"):
        raise ValueError("invalid follow-up")
    if (followup == "preempt") != (original == "preempt"):
        raise ValueError("inconsistent command boundary")
    if veto != ("blocked" if followup == "conflict" else original):
        raise ValueError("the veto cannot dispatch a different action")


def timely(row, arm):
    return row[arm] == "right" and row["scheduled_ms"] < DEADLINE


def aggregate(rows):
    """The candidate can only drop an instant action, never add or replace it."""
    out = {}
    for arm in ARMS:
        count = Counter(r[arm] for r in rows)
        out[arm] = {
            "right": count["right"],
            "wrong": count["wrong"],
            "timely": sum(timely(r, arm) for r in rows),
            "abstain": count["blocked"] + count["none"] + count["preempt"],
        }
    out["delta"] = {k: out["veto"][k] - v for k, v in out["instant"].items()}
    out["n"] = len(rows)
    out["no_proposal"] = sum(r["first"] == "none" for r in rows)
    out["preempted"] = sum(r["instant"] == "preempt" for r in rows)
    out["first_wrong"] = sum(r["first"] == "wrong" for r in rows)
    out["paired"] = {
        "blocked_right": sum(
            r["instant"] == "right" and r["veto"] == "blocked" for r in rows
        ),
        "blocked_wrong": sum(
            r["instant"] == "wrong" and r["veto"] == "blocked" for r in rows
        ),
        "lost_timely": sum(
            timely(r, "instant") and r["veto"] == "blocked" for r in rows
        ),
        "new_wrong": sum(
            r["instant"] != "wrong" and r["veto"] == "wrong" for r in rows
        ),
    }
    return out


def gate(data):
    before, after, pairs = data["instant"], data["veto"], data["paired"]
    return {
        "reduce_wrong": (
            before["wrong"] > 0 and 10 * after["wrong"] <= 9 * before["wrong"]
        ),
        "retain": (
            before["right"] > 0 and 100 * pairs["blocked_right"] <= before["right"]
        ),
        "timely": pairs["lost_timely"] == 0,
        "no_new_errors": pairs["new_wrong"] == 0,
    }


def summarize(episodes):
    groups = defaultdict(list)
    remaining = set(product(CADENCES, range(SIZE), SCENES, (0, 1)))
    for ep in episodes:
        key = ep["cadence"], ep["index"], ep["scene"], ep["loss"]
        if (
            type(ep["index"]) is not int
            or type(ep["loss"]) is not int
            or key not in remaining
            or len(ep["windows"]) != 2
        ):
            raise ValueError("duplicate, malformed or unknown episode")
        remaining.remove(key)
        cell = f"{ep['cadence']}/{ep['loss']}"
        for slot, row in enumerate(ep["windows"]):
            _validate(row)
            groups[f"{cell}/{ep['scene']}"].append(row)
            if ep["scene"] in VISIBLE:
                groups[cell].append(row)
                groups[f"{cell}/pop{slot + 1}"].append(row)
    if remaining:
        raise ValueError("missing paired data")
    table = {key: aggregate(rows) for key, rows in groups.items()}
    checks = {key: gate(data) for key, data in table.items() if key.count("/") == 1}
    return {
        "table": table,
        "checks": checks,
        "passed": all(all(c.values()) for c in checks.values()),
    }
