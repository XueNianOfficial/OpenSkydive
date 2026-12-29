"""Paired dispatch checks, keeping preemption, abstention and misses separate."""

from collections import Counter, defaultdict
from itertools import product

from .dispatch_design import ARMS, PRIMARY
from .instant_veto_design import CADENCES, SCENES, SIZE
from .source_study import DEADLINE

OUTCOMES = ("right", "wrong", "none", "preempt", "abstain")
LOCATORS = ("split", "cadence", "index", "scene", "loss", "slot")
SPLITS = ("old", "new")


def validate(window):
    row = window["initial"]
    span = window["stop"] - window["pop"]
    if set(window["arms"]) != set(ARMS) or span <= 0:
        raise ValueError("invalid time range or arm set")
    if row is not None and (
        row["hit"][0] != window["goal"]
        or any(
            type(row[k]) is not int or row[k] < 0
            for k in ("source", "capture_ms", "first_ms", "row")
        )
        or not row["capture_ms"] <= row["first_ms"] < span
        or row["first"] not in ("right", "wrong")
        or type(row["source_right"]) is not bool
    ):
        raise ValueError("invalid first proposal")
    for arm, r in window["arms"].items():
        for key in (
            "source",
            "capture_ms",
            "arrival_ms",
            "scheduled_ms",
            "dispatch_ms",
        ):
            if r[key] is not None and (type(r[key]) is not int or r[key] < 0):
                raise ValueError("expected integer clock or source")
        y = r["outcome"]
        if y not in OUTCOMES or (row is None) != (y == "none"):
            raise ValueError("invalid outcome")
        due = row["first_ms"] + int(arm[-1]) if row else None
        dispatch = due if y in ("right", "wrong") else None
        if (
            r["scheduled_ms"] != due
            or (y == "preempt") != (due is not None and due >= span)
            or r["dispatch_ms"] != dispatch
            or r["timely"] is not (y == "right" and due < DEADLINE)
        ):
            raise ValueError("inconsistent dispatch or command boundary")
        if y in ("none", "preempt"):
            if any(
                r[k] is not None for k in ("source", "capture_ms", "arrival_ms", "hit")
            ):
                raise ValueError("unissued decision has a source")
            continue
        if any(r[k] is None for k in ("source", "capture_ms", "arrival_ms")):
            raise ValueError("issued or abstained without an observation")
        if not (
            row["source"] <= r["source"]
            and row["capture_ms"] <= r["capture_ms"] <= r["arrival_ms"] <= due
            and r["arrival_ms"] >= row["first_ms"]
        ):
            raise ValueError("backward or future source")
        if (r["hit"] is None) != (y == "abstain"):
            raise ValueError("inconsistent abstention")
        if r["hit"] is not None and r["hit"][0] != window["goal"]:
            raise ValueError("target binding changed")
        fixed = arm.startswith("lock") or r["source"] == row["source"]
        if fixed and (
            r["arrival_ms"] != row["first_ms"]
            or any(r[k] != row[k] for k in ("source", "capture_ms", "hit"))
        ):
            raise ValueError("changed a locked observation")


def cell_stats(windows, arm):
    counts = Counter(dict.fromkeys(OUTCOMES, 0))
    paired = Counter()
    harmed = {"new_wrong": set(), "lost_right": set(), "lost_timely": set()}
    for w in windows:
        ref = w["arms"]["lock8"]
        r = w["arms"][arm]
        counts[r["outcome"]] += 1
        counts["timely"] += int(r["timely"])
        pairs = {
            "right": (ref["outcome"] == "right", r["outcome"] == "right"),
            "wrong": (ref["outcome"] == "wrong", r["outcome"] == "wrong"),
            "timely": (ref["timely"], r["timely"]),
        }
        for label, (a, b) in pairs.items():
            gained = "new_wrong" if label == "wrong" else "gained_" + label
            lost = "prevented_wrong" if label == "wrong" else "lost_" + label
            paired[gained] += int(b and not a)
            paired[lost] += int(a and not b)
            change = gained if b else lost
            if a != b and change in harmed:
                harmed[change].add(w["index"])
    return {
        "n": len(windows),
        **counts,
        "paired": dict(paired),
        "layouts": {k: len(v) for k, v in harmed.items()},
    }


def gates(table):
    base = table["lock8"]
    result = {}
    for arm in PRIMARY:
        row = table[arm]
        p = row["paired"]
        result[arm] = {
            "errors": base["wrong"] > 0 and row["wrong"] * 10 <= base["wrong"] * 9,
            "retain": p["lost_right"] * 100 <= base["right"],
            "no_new_wrong": p["new_wrong"] == 0,
            "no_lost_timely": p["lost_timely"] == 0,
        }
    return result


def summarize(windows):
    expected = set(product(SPLITS, CADENCES, range(SIZE), SCENES, (0, 1), (0, 1)))
    groups = defaultdict(list)
    for w in windows:
        key = tuple(w[k] for k in LOCATORS)
        if (
            any(type(w[k]) is not int for k in ("index", "slot", "loss", "pop", "stop"))
            or key not in expected
        ):
            raise ValueError("invalid or duplicate window")
        expected.remove(key)
        validate(w)
        cell = f"{w['split']}/{w['cadence']}/{w['loss']}"
        if w["scene"] == "twin":
            cell += "/twin"
        else:
            groups[f"{cell}/scene/{w['scene']}"].append(w)
        groups[cell].append(w)
        groups[f"{cell}/slot/{w['slot']}"].append(w)
    if expected:
        raise ValueError("missing window")
    table = {
        k: {arm: cell_stats(group, arm) for arm in ARMS} for k, group in groups.items()
    }
    checks = {
        k: gates(t)
        for k, t in table.items()
        if k.startswith("new/") and k.count("/") == 2
    }
    if len(checks) != 4:
        raise ValueError("wrong number of primary cells")
    passed = {
        arm: all(all(c[arm].values()) for c in checks.values()) for arm in PRIMARY
    }
    return {"table": table, "checks": checks, "passed": passed}
