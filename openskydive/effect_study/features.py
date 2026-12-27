"""Exact FP32 inputs to Effect and within-action substitutions of one endpoint."""

from collections import Counter
from statistics import median
from struct import pack

from ..paired.evidence import require
from ..relay import APPS
from ..relay.model import RESULTS
from ..stripe_study.timing import p95

CONTRASTS = (("BV", "VV"), ("BB", "VB"), ("BB", "BV"), ("VB", "VV"))


def projection(b, v, goal, kind):
    """Reconstruct the affine input from published scores, without using the forward."""
    target = APPS.index(goal)
    require(kind in ("page", "open"), "unexpected navigation kind")
    values = []
    for scores in (b, v):
        values.extend([scores[target], scores[target + 13], *scores[25:29]])
    values.extend([float(kind == "page"), float(kind == "open"), 0.0])
    return pack("<15f", *values)


def signature(call):
    return pack("<15f", *call["features"])


def shift(calls, first, second):
    transitions = Counter()
    changes = []
    identical = 0
    for rec in calls:
        x, y = rec[first], rec[second]
        transitions[x["verdict"], y["verdict"]] += 1
        identical += signature(x) == signature(y)
        changes.append(y["probabilities"][0] - x["probabilities"][0])
    return {
        "n": len(changes),
        "identical_inputs": identical,
        "transitions": {
            left: {right: transitions[left, right] for right in RESULTS}
            for left in RESULTS
        },
        "delta_accept_probability": {
            "min": min(changes, default=None),
            "p50": median(changes) if changes else None,
            "p95": float(p95(changes)) if changes else None,
            "max": max(changes, default=None),
            "lower": sum(d < 0 for d in changes),
            "equal": sum(d == 0 for d in changes),
            "higher": sum(d > 0 for d in changes),
        },
    }


def report(actions):
    calls = [{c["pair"]: c for c in a["calls"] if c["pair"] != "BX"} for a in actions]
    different = [r for r in calls if signature(r["BB"]) != signature(r["VV"])]
    return {
        "same_visual_features": len(calls) - len(different),
        "distinct_visual_features": len(different),
        "contrasts": {
            first + "_" + second: {
                "all": shift(calls, first, second),
                "distinct": shift(different, first, second),
            }
            for first, second in CONTRASTS
        },
    }
