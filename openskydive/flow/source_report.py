"""Tabulate locked first proposals, virtual dispatches and paired changes."""

from collections import Counter, defaultdict
from itertools import product
from statistics import median

from .source_scene import CONTROL, LINKS, SCENES


def metrics(rows):
    first = Counter(r["first"] for r in rows)
    dispatch = Counter(r["dispatch"] for r in rows)
    sent = [r["dispatch_ms"] for r in rows if r["dispatch"] == "right"]
    return {
        "n": len(rows),
        "proposals": sum(r["count"] for r in rows),
        "pre_command": sum(r.get("pre_command", False) for r in rows),
        "source_right": sum(r.get("source_right", False) for r in rows),
        "wrong_binding": sum(r.get("wrong_binding", False) for r in rows),
        "first_right": first["right"],
        "first_wrong": first["wrong"],
        "none": first["none"],
        "sent_right": dispatch["right"],
        "sent_wrong": dispatch["wrong"],
        "cancel": dispatch["cancel"],
        "timely": sum(r["timely"] for r in rows),
        "right_median_ms": median(sent) if sent else None,
    }


def paired(rows, base="reset", candidate="linked"):
    result = {}
    for key, category in (
        ("first", "right"),
        ("first", "wrong"),
        ("dispatch", "right"),
        ("dispatch", "wrong"),
        ("timely", True),
    ):
        counts = Counter(
            (row[base][key] == category, row[candidate][key] == category)
            for row in rows
        )
        result[f"{key}/{category}"] = {
            "both": counts[True, True],
            "lost": counts[True, False],
            "gained": counts[False, True],
            "neither": counts[False, False],
        }
    return result


def gate(base, trial):
    if trial["n"] != base["n"] or not base["n"] or not base["sent_right"]:
        raise ValueError("unscorable comparison")
    return {
        "first_error": trial["first_wrong"] <= base["first_wrong"],
        "dispatch_error": trial["sent_wrong"] <= base["sent_wrong"],
        "retention": 100 * trial["sent_right"] >= 99 * base["sent_right"],
        "timely_gain": trial["timely"] > base["timely"],
    }


def summarize(episodes, arms):
    expected = set(product(("old", "new"), range(32), LINKS, SCENES))
    groups = defaultdict(list)
    for ep in episodes:
        split, idx, link, scene = (ep[k] for k in ("split", "index", "link", "scene"))
        key = (split, idx, link, scene)
        if key not in expected or len(ep["windows"]) != 2:
            raise ValueError("duplicate, incomplete or unknown episode")
        expected.remove(key)
        for slot, window in enumerate(ep["windows"]):
            if set(window) != set(arms):
                raise ValueError("missing or unexpected arm")
            cell = f"{split}/{link}"
            groups[f"{cell}/{scene}"].append(window)
            if scene != CONTROL:
                groups[cell].append(window)
                groups[f"{cell}/pop{slot + 1}"].append(window)
    if expected:
        raise ValueError("missing episode")
    table = {}
    primary = {}
    for name, rows in groups.items():
        per_arm = {arm: metrics([r[arm] for r in rows]) for arm in arms}
        table[name] = {"arms": per_arm, "reset_to_linked": paired(rows)}
        if name.count("/") == 1:
            primary[name] = gate(per_arm["reset"], per_arm["linked"])
    return {
        "primary": primary,
        "passed": all(all(p.values()) for p in primary.values()),
        "table": table,
    }
