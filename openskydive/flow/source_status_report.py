"""Paired accounting for the visible-status study. No online decisions."""

from collections import defaultdict
from itertools import product

from .source_report import metrics, paired
from .source_scene import CONTROL
from .source_status_scene import PLANS, SCENES

READERS = {
    "sham": "linked",
    "status": "linked",
    "instant": "fast",
    "reset": "reset",
    "slow": "slow",
}
ARMS = (*READERS, "veto", "require")
PAIRS = (
    ("sham", "status"),
    ("instant", "status"),
    ("reset", "status"),
    ("status", "veto"),
    ("status", "require"),
)


def comparison(base, trial, disabled=None):
    """The first gate scopes the two error counts to the stripe interventions.

    Retention and timely outcomes always use all visible interventions.
    Report the paired retention as well as the prior study's ratio of totals.
    """
    ref, candidate = trial["arms"][base], trial["arms"]["status"]
    if ref["n"] != candidate["n"] or not ref["sent_right"]:
        raise ValueError("invalid reference")
    stable = trial["pairs"][f"{base}/status"]["dispatch/right"]["both"]
    check = {
        "retain_total": 100 * candidate["sent_right"] >= 99 * ref["sent_right"],
        "retain_paired": 100 * stable >= 99 * ref["sent_right"],
        "timely": candidate["timely"] >= ref["timely"],
    }
    if disabled is not None:
        ref, candidate = disabled["arms"][base], disabled["arms"]["status"]
        check["first_error"] = candidate["first_wrong"] < ref["first_wrong"]
    check["dispatch_error"] = candidate["sent_wrong"] < ref["sent_wrong"]
    return check


def summarize(episodes):
    expected = set(product(("old", "new"), range(32), PLANS, SCENES))
    groups = defaultdict(list)
    for ep in episodes:
        split, idx, loss, link, name = (
            ep[k] for k in ("split", "index", "loss", "link", "scene")
        )
        key = (split, idx, (loss, link), name)
        if key not in expected or len(ep["windows"]) != 2:
            raise ValueError("unknown, duplicate or malformed episode")
        expected.remove(key)
        prefix = f"{split}/{loss}/{link}"
        for slot, row in enumerate(ep["windows"]):
            if set(row) != set(ARMS):
                raise ValueError("unpaired arm")
            groups[f"{prefix}/{name}"].append(row)
            if name != CONTROL:
                groups[prefix].append(row)
                groups[f"{prefix}/pop{slot + 1}"].append(row)
                if name in ("masked", "disabled"):
                    groups[f"{prefix}/stripe"].append(row)
    if expected:
        raise ValueError("missing episode")
    table = {}
    for name, rows in groups.items():
        table[name] = {
            "arms": {arm: metrics([r[arm] for r in rows]) for arm in ARMS},
            "pairs": {f"{a}/{b}": paired(rows, a, b) for a, b in PAIRS},
        }
    gates = {"marker": {}, "memory": {}}
    for split in ("old", "new"):
        prefix = f"{split}/0/normal"
        totals = table[prefix]
        gates["marker"][split] = comparison("sham", totals, table[f"{prefix}/stripe"])
        gates["memory"][split] = comparison("instant", totals)
    return {
        "gates": gates,
        "passed": {
            key: all(all(r.values()) for r in comparisons.values())
            for key, comparisons in gates.items()
        },
        "table": table,
    }
