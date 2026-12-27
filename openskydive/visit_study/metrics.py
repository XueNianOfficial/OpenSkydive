"""Frozen visit01 statistics. Neither the controls nor the labels enter the policy."""

from collections import Counter

from ..effect_study.features import signature
from ..paired.evidence import require
from ..relay import APPS
from . import contrasts, events, plan, timing

RULES = ("original", "rgb", "grid", "pooled", "features", "became_active")
VERDICTS = ("accept", "wait", "retry", "missing")
CLASSES = ("applied", "ignored", "other", "omitted", "unknown")


def decisions(q, goal):
    """Fixed-trajectory replay only. Keep abstentions separate from negative predictions."""
    call = q["effect"]
    if call is None:
        return dict.fromkeys(RULES)
    b, v = q["B"], q["V"]
    active = APPS.index(goal) + 13
    vector = signature(call)
    conditions = (
        True,
        b["rgb"] != v["rgb"],
        b["grid"] != v["grid"],
        contrasts.pooled(b) != contrasts.pooled(v),
        vector[:24] != vector[24:48],
        b["scores"][active] < 0.5 <= v["scores"][active],
    )
    return {
        name: call["verdict"] == "accept" and changed
        for name, changed in zip(RULES, conditions, strict=True)
    }


def explained(spec, q, label):
    if label["target_visit"] is None:
        category = "unknown"
    elif q["point"] is None:
        category = "omitted"
    elif not label["hit"]:
        category = "other"
    else:
        category = label["outcome"]
    require(category in CLASSES, "unclassified actual request")
    return {
        "index": q["index"],
        "category": category,
        "verdict": q["effect"]["verdict"] if q["effect"] else "missing",
        "input": q["point"],
        "rules": decisions(q, spec["goal"]),
        **label,
    }


def detail(row, labels):
    spec = row["spec"]
    return {
        **spec,
        "middle": contrasts.middle(row),
        "complete": all(t["complete"] for t in labels),
        "requests": [
            explained(spec, q, label)
            for q, label in zip(row["requests"], labels, strict=True)
        ],
    }


def confusion(samples, rule):
    result = dict.fromkeys(("tp", "fp", "fn", "tn", "missing"), 0)
    for sample in samples:
        visit = sample["target_visit"]
        pred = sample["rules"][rule]
        if visit is None or pred is None:
            result["missing"] += 1
        elif pred:
            result["tp" if visit else "fp"] += 1
        else:
            result["fn" if visit else "tn"] += 1
    return result


def bits(pair):
    return "".join("?" if v is None else str(int(v)) for v in pair)


def sequences(rows, rule):
    """An exact count can still associate the visit with the wrong request."""
    cross = Counter()
    totals = Counter()
    for row in rows:
        real = [q["target_visit"] for q in row["requests"]]
        pred = [q["rules"][rule] for q in row["requests"]]
        cross[f"{bits(real)}/{bits(pred)}"] += 1
        if None in real or None in pred:
            totals["missing"] += 1
        elif real == pred:
            totals["exact"] += 1
        elif sum(pred) < sum(real):
            totals["under"] += 1
        elif sum(pred) > sum(real):
            totals["over"] += 1
        else:
            totals["wrong_order"] += 1
    return {
        "n": len(rows),
        **{k: totals[k] for k in ("exact", "under", "over", "wrong_order", "missing")},
        "actual_predicted": dict(sorted(cross.items())),
    }


def summary(samples):
    cross = Counter((s["category"], s["verdict"]) for s in samples)
    accepted = [s for s in samples if s["verdict"] == "accept"]
    state = Counter(
        ("ready" if s["ready_after"] else "other", s["target_visit"]) for s in accepted
    )
    return {
        "n": len(samples),
        "issued": sum(s["input"] is not None for s in samples),
        "complete": sum(s["complete"] for s in samples),
        "received": sum(len(s["clicks"]) for s in samples),
        "matching_clicks": sum(s["matching_click"] for s in samples),
        "trusted_target_clicks": sum(s["trusted_target_click"] for s in samples),
        "target_events": sum(s["hit"] for s in samples),
        "observed_visits": sum(len(s["visits"]) for s in samples),
        "target_visits": sum(s["target_visit"] is True for s in samples),
        "unknown_visits": sum(s["target_visit"] is None for s in samples),
        "wrong_visits": sum(
            len(s["visits"]) for s in samples if s["category"] == "other"
        ),
        "visits_with_uncertain_identity": sum(
            len(s["visits"]) for s in samples if s["category"] == "unknown"
        ),
        "accepted": len(accepted),
        "accepted_ready": sum(s["ready_after"] for s in accepted),
        "accepted_after_ignore": cross["ignored", "accept"],
        "accepted_without_target_visit": sum(
            s["target_visit"] is False for s in accepted
        ),
        "issues": dict(
            sorted(Counter(i for s in samples for i in s["issues"]).items())
        ),
        "event_verdict": {
            category: {v: cross[category, v] for v in VERDICTS} for category in CLASSES
        },
        "accepted_state_visit": {
            key: {
                "visited": state[key, True],
                "no_visit": state[key, False],
                "unknown": state[key, None],
            }
            for key in ("ready", "other")
        },
        "rules": {name: confusion(samples, name) for name in RULES},
    }


def series(rows):
    samples = [q for r in rows for q in r["requests"]]
    verdicts = Counter(tuple(q["verdict"] for q in r["requests"]) for r in rows)
    return {
        "episodes": len(rows),
        "complete_episodes": sum(r["complete"] for r in rows),
        "middle_equal": {
            k: sum(r["middle"][k] for r in rows)
            for k in ("rgb", "jpeg", "grid", "pool")
        },
        "requests": summary(samples),
        "verdict_pairs": {
            first: {second: verdicts[first, second] for second in VERDICTS}
            for first in VERDICTS
        },
        "sequences": {k: sequences(rows, k) for k in RULES},
    }


def strata(rows, goal):
    selected = [r for r in rows if r["goal"] == goal]
    samples = [q for r in selected for q in r["requests"]]
    return {
        "all": series(selected),
        "by_wave": {
            str(k): series([r for r in selected if r["wave"] == k]) for k in (1, 2)
        },
        "by_request": {
            str(k): summary([q for q in samples if q["index"] == k]) for k in (1, 2)
        },
        "by_initial_state": {
            label: summary([q for q in samples if q["ready_before"] is ready])
            for ready, label in ((True, "ready"), (False, "other"))
        },
        "by_control": {
            word: {
                "episodes": series([r for r in selected if r["word"] == word]),
                "requests": {
                    str(i): summary(
                        [r["requests"][i - 1] for r in selected if r["word"] == word]
                    )
                    for i in (1, 2)
                },
            }
            for word in plan.WORDS
        },
    }


def report(episodes):
    labels = [events.label(row) for row in episodes]
    rows = [detail(row, lab) for row, lab in zip(episodes, labels, strict=True)]
    comparisons = contrasts.report(episodes, labels)
    matches = {
        ep
        for group in comparisons["groups"]
        if group["matched"]
        for ep in group["episodes"]
    }
    return {
        "primary": {
            "goal": "B",
            "groups": comparisons["targets"]["B"]["groups"],
            "matched": comparisons["targets"]["B"]["matched_groups"],
        },
        "evidence_complete": all(
            q["target_visit"] is not None for row in rows for q in row["requests"]
        ),
        "overall": series(rows),
        "targets": {goal: strata(rows, goal) for goal in ("B", "C")},
        "matched_only": {
            goal: series(
                [r for r in rows if r["episode"] in matches and r["goal"] == goal]
            )
            for goal in ("B", "C")
        },
        "timing_ms": timing.report(episodes),
        "comparisons": comparisons,
        "episodes": rows,
    }
