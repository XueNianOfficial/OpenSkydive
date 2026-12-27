"""Image equality, ordered visit conflicts and empirical deterministic match counts."""

from collections import Counter, defaultdict
from itertools import combinations
from struct import pack

from ..effect_study.features import signature
from ..paired.evidence import require
from . import plan

LEVELS = (
    "coordinates",
    "final_rgb",
    "rgb",
    "jpeg",
    "grid",
    "pool",
    "features",
    "logits",
    "probabilities",
    "verdicts",
    "full",
)


def pooled(f):
    return pack("<29f", *f["scores"]), tuple(f["cells"])


def middle(row):
    first, second = row["requests"]
    v, b = first["V"], second["B"]
    return {
        **{kind: v[kind] == b[kind] for kind in ("rgb", "jpeg", "grid")},
        "pool": pooled(v) == pooled(b),
    }


def inputs(row):
    """An episode key omits oracle fields, order, clocks and all file names."""
    qs = row["requests"]
    if any(q["point"] is None or q["effect"] is None for q in qs):
        return None
    coordinates = (row["spec"]["goal"], *(tuple(q["point"]) for q in qs))
    frames = [q[role] for q in qs for role in ("B", "V")]
    calls = [q["effect"] for q in qs]
    values = {
        "coordinates": (),
        "final_rgb": frames[-1]["rgb"],
        **{k: tuple(f[k] for f in frames) for k in ("rgb", "jpeg", "grid")},
        "pool": tuple(map(pooled, frames)),
        "features": tuple(map(signature, calls)),
        "logits": tuple(pack("<3f", *c["logits"]) for c in calls),
        "probabilities": tuple(pack("<3f", *c["probabilities"]) for c in calls),
        "verdicts": tuple(c["verdict"] for c in calls),
    }
    # JPEG is a separate transport diagnostic. Decoded RGB is the Reader input.
    values["full"] = tuple(values[k] for k in LEVELS[2:-1] if k != "jpeg")
    return {k: (coordinates, v) for k, v in values.items()}


def entry(row, labels):
    return {
        "episode": row["spec"]["episode"],
        "complete": all(t["complete"] for t in labels),
        "visits": tuple(t["target_visit"] for t in labels),
        "inputs": inputs(row),
    }


def pair(a, b):
    known = a["inputs"] is not None and b["inputs"] is not None
    observed = None not in a["visits"] and None not in b["visits"]
    return {
        "episodes": [a["episode"], b["episode"]],
        "complete": a["complete"] and b["complete"],
        "same_sequence": a["visits"] == b["visits"] if observed else None,
        "same_count": sum(a["visits"]) == sum(b["visits"]) if observed else None,
        "same": {
            level: (a["inputs"][level] == b["inputs"][level] if known else None)
            for level in LEVELS
        },
    }


def partition(entries, level):
    """Condition on layout, target and wave; give incomplete records no inferred label."""
    classes = defaultdict(list)
    for item in entries:
        if item["complete"]:
            classes[item["inputs"][level]].append(item)
    sequence_max = count_max = 0
    groups = []
    for items in classes.values():
        labels = [item["visits"] for item in items]
        sequence_max += max(Counter(labels).values())
        count_max += max(Counter(map(sum, labels)).values())
        groups.append([item["episode"] for item in items])
    return {
        "classes": groups,
        "sequence_max": sequence_max,
        "count_max": count_max,
        "all_equal": len(groups) == 1 and len(groups[0]) == len(plan.WORDS),
    }


def group(key, records):
    wave, seed, goal = key
    require(set(records) == set(plan.WORDS), "missing control in comparison")
    entries = [records[word] for word in plan.WORDS]
    comparisons = [pair(a, b) for a, b in combinations(entries, 2)]
    levels = {k: partition(entries, k) for k in LEVELS}
    sequences = {item["visits"] for item in entries if item["complete"]}
    return {
        "wave": wave,
        "seed": seed,
        "goal": goal,
        "episodes": [e["episode"] for e in entries],
        "complete": sum(item["complete"] for item in entries),
        "distinct_visit_sequences": len(sequences),
        "matched": levels["rgb"]["all_equal"] and len(sequences) == 4,
        "pairs": comparisons,
        "levels": levels,
    }


def pair_counts(pairs):
    complete = [p for p in pairs if p["complete"]]
    return {
        "n": len(pairs),
        "complete": len(complete),
        "missing_inputs": sum(p["same"]["coordinates"] is None for p in pairs),
        "unknown_visit": sum(p["same_sequence"] is None for p in pairs),
        "different_sequences": sum(not p["same_sequence"] for p in complete),
        "different_counts": sum(not p["same_count"] for p in complete),
        "levels": {
            level: {
                "same": sum(p["same"][level] for p in complete),
                "sequence_conflicts": sum(
                    p["same"][level] and not p["same_sequence"] for p in complete
                ),
                "count_conflicts": sum(
                    p["same"][level] and not p["same_count"] for p in complete
                ),
            }
            for level in LEVELS
        },
    }


def aggregate(groups):
    return {
        "groups": len(groups),
        "complete_groups": sum(g["complete"] == 4 for g in groups),
        "matched_groups": sum(g["matched"] for g in groups),
        "episodes": 4 * len(groups),
        "complete_episodes": sum(g["complete"] for g in groups),
        "pairs": pair_counts([p for g in groups for p in g["pairs"]]),
        "levels": {
            k: {
                "all_equal": sum(g["levels"][k]["all_equal"] for g in groups),
                "classes": sum(len(g["levels"][k]["classes"]) for g in groups),
                "sequence_max": sum(g["levels"][k]["sequence_max"] for g in groups),
                "count_max": sum(g["levels"][k]["count_max"] for g in groups),
            }
            for k in LEVELS
        },
    }


def report(episodes, labels):
    groups, repeats = defaultdict(dict), defaultdict(dict)
    for row, observed in zip(episodes, labels, strict=True):
        s = row["spec"]
        wave, seed, goal, word = (s[k] for k in ("wave", "seed", "goal", "word"))
        item = entry(row, observed)
        current, rep = groups[wave, seed, goal], repeats[seed, goal, word]
        require(word not in current and wave not in rep, "duplicate comparison key")
        current[word] = rep[wave] = item
    require(len(groups) == 24 and len(repeats) == 48, "missing group")
    study = [group(key, records) for key, records in sorted(groups.items())]
    repeat = [
        {"seed": seed, "goal": goal, "word": word, **pair(records[1], records[2])}
        for (seed, goal, word), records in sorted(repeats.items())
    ]
    return {
        "groups": study,
        "repeat": repeat,
        "targets": {
            goal: {
                **aggregate([g for g in study if g["goal"] == goal]),
                "by_wave": {
                    str(wave): aggregate(
                        [g for g in study if g["wave"] == wave and g["goal"] == goal]
                    )
                    for wave in (1, 2)
                },
                "across_waves": {
                    word: pair_counts(
                        [r for r in repeat if r["word"] == word and r["goal"] == goal]
                    )
                    for word in plan.WORDS
                },
            }
            for goal in ("B", "C")
        },
    }
