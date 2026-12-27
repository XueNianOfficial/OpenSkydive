"""Reconstruct visit labels from ordered environment evidence, independently of the model."""

from ..duplex.device_overlap_audit import typed_equal
from ..overlap.disclosure import fields
from ..paired.evidence import require
from ..relay import APPS, STATES


def snapshot(record):
    fields(record, ("clicks", "log", "opens", "saves", "notes", "scene", "faults"))
    scene = record["scene"]
    fields(scene, ("seed", "page", "window", "status", "tick", "note", "flipped"))
    require(
        type(scene["seed"]) is int
        and type(scene["page"]) is int
        and scene["page"] in (0, 1)
        and scene["window"] in tuple(APPS)
        and scene["status"] in STATES
        and type(scene["tick"]) is int
        and scene["tick"] >= 0
        and type(scene["flipped"]) is bool
        and scene["note"] == ""
        and record["notes"] == {}
        and record["saves"] == []
        and record["faults"] in ({}, {"open": "silent"}),
        "unexpected scene, fault or write",
    )
    require(
        type(record["clicks"]) is list
        and type(record["log"]) is list
        and type(record["opens"]) is list
        and all(k in tuple(APPS) for k in record["opens"]),
        "invalid event streams",
    )
    for click in record["clicks"]:
        require(
            type(click) is list
            and len(click) == 4
            and all(type(x) is int for x in click[:3])
            and type(click[3]) is bool,
            "invalid click",
        )
    for event in record["log"]:
        fields(event, ("event", "window", "outcome"))
        require(
            event["window"] in tuple(APPS)
            and event["event"] in (*APPS, ">", "miss")
            and event["outcome"] in ("applied", "ignored", "refused", "busy_drop"),
            "unrecognized page event",
        )


def initial(spec):
    return {
        "scene": {
            "seed": spec["seed"],
            "flipped": spec["flipped"],
            "page": 0,
            "window": "B",
            "status": "ready",
            "tick": 0,
            "note": "",
        },
        "clicks": [],
        "log": [],
        "opens": [],
        "notes": {},
        "saves": [],
        "faults": {},
    }


def increment(pre, post, field, issues):
    previous, current = pre[field], post[field]
    if not typed_equal(previous, current[: len(previous)]):
        issues.append("broken_prefix_" + field)
    return current[len(previous) :]


def changed(scene, event):
    """Use the observed event, never the fault letter, to check the transition."""
    op, outcome = event["event"], event["outcome"]
    expected = {**scene, "tick": scene["tick"] + 1}
    visits = []
    if outcome == "ignored" and op in APPS:
        return expected, visits
    if outcome == "refused" and op == "miss":
        expected["status"] = "refused"
    elif outcome == "applied" and op == ">":
        expected.update(page=1 - scene["page"], status="ready")
    elif outcome == "applied" and op in APPS:
        expected.update(window=op, status="ready")
        visits.append(op)
    else:
        return None, None
    return expected, visits


def active(scene, goal):
    return scene["window"] == goal and scene["status"] == "ready"


def assess(spec, q, previous):
    """Unknown evidence is never treated as a negative. Retain actual wrong visits."""
    pre, post = q["pre"], q["post"]
    goal = spec["goal"]
    issues = []
    if not typed_equal(previous, pre):
        issues.append("reset_or_inter_request_change")
    clicks, logs, visits = (
        increment(pre, post, k, issues) for k in ("clicks", "log", "opens")
    )
    point = q["point"]
    event = logs[0] if len(logs) == 1 else None
    outcome = event["outcome"] if event else None
    hit = event is not None and event["event"] == goal
    matching_click = point is not None and typed_equal(clicks, [[*point, 0, True]])
    if point is None:
        if not typed_equal(pre, post):
            issues.append("change_without_dispatch")
    else:
        if not matching_click:
            issues.append("missing_extra_or_different_click")
        if event is None:
            issues.append("missing_or_extra_event")
        else:
            if event["window"] != pre["scene"]["window"]:
                issues.append("wrong_prior_window")
            scene, expected = changed(pre["scene"], event)
            if not typed_equal(scene, post["scene"]):
                issues.append("inconsistent_scene")
            if not typed_equal(expected, visits):
                issues.append("inconsistent_visit_increments")
            residual = {} if event["event"] in APPS else q["armed"]
            if post["faults"] != residual:
                issues.append("fault_consumption")
    known = not issues
    visit = (hit and outcome == "applied" and visits == [goal]) if known else None
    if point is None:
        issues.append("omitted")
    elif event is not None and not hit:
        issues.append("wrong_target")
    if (
        hit
        and outcome != {"A": "applied", "I": "ignored"}[spec["word"][q["index"] - 1]]
    ):
        issues.append("deviated_from_control")
    return {
        "clicks": clicks,
        "events": logs,
        "visits": visits,
        "trusted_target_click": matching_click and hit,
        "matching_click": matching_click,
        "hit": hit,
        "outcome": outcome,
        "target_visit": visit,
        "ready_before": active(pre["scene"], goal),
        "ready_after": active(post["scene"], goal),
        "issues": issues,
        "complete": not issues,
    }


def label(row):
    spec = row["spec"]
    first, second = row["requests"]
    return [
        assess(spec, first, initial(spec)),
        assess(spec, second, first["post"]),
    ]
