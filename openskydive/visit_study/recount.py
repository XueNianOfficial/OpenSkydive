"""Read the public visit01 archive with the standard library alone.

Rebuild the primary comparison from the two event prefixes. Keep retrospective
unanimity, per-request evidence and preregistered match counts separate. None
of these offline diagnostics can authorize a live action.
"""

import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from struct import pack

PUBLIC = Path(__file__).resolve().parents[2] / "research/online/visit01.jsonl.gz"
SHA = "c26b895c3e1d9a75d4bb868333fa522d6ebd72d872157532e707b7aaf250e186"
ORDER = "ddd903c4cd2427a9f07e57bb3a333843b0194919a1a3a9eeb339fb5d36022274"
PREFIX_DESIGN = "dacc997d988cb71eab02674847a5b80502cd6797"
PREFIX_LEVELS = ("rgb", "model", "history", "jpeg")
PAIRS = {1: (("AA", "IA"), ("AI", "II")), 2: (("AA", "AI"), ("IA", "II"))}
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
    "final_window",
    "windows",
    "rgb_and_final_count",
)


def require(condition, why):
    if not condition:
        raise ValueError(why)


def stable(obj):
    return json.dumps(
        obj, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def read(path):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == SHA, "unrecognized public bytes")
    lines = gzip.decompress(data).splitlines(keepends=True)
    require(len(lines) == 97, "expected a header and 96 episodes")
    head = json.loads(lines[0])
    rows = list(map(json.loads, lines[1:]))
    specs = [r["spec"] for r in rows]
    require(
        sha256(stable(specs)).hexdigest() == ORDER
        and stable(specs) == stable(head["manifest"]["schedule"])
        and sha256(b"".join(lines[1:])).hexdigest()
        == head["exit"]["files"]["episodes.jsonl"],
        "different order or episode bytes",
    )
    return rows


def through(row, position):
    require(type(position) is int and position in (1, 2), "invalid position")
    requests = row["requests"][:position]
    require(len(requests) == position, "missing request record")
    return requests


def prefix_visits(row, position=2):
    """Validate through the requested position without using a later result."""
    s = row["spec"]
    goal = s["goal"]
    start = {
        "clicks": [],
        "log": [],
        "opens": [],
        "notes": {},
        "saves": [],
        "faults": {},
        "scene": {
            "seed": s["seed"],
            "flipped": s["flipped"],
            "page": 0,
            "note": "",
            "window": "B",
            "status": "ready",
            "tick": 0,
        },
    }
    visits = []
    for i, q in enumerate(through(row, position), 1):
        require(type(q["index"]) is int and q["index"] == i, "request order")
        for role, seq in (
            ("B", 4 * (s["episode"] - 1) + 2 * i - 1),
            ("V", 4 * (s["episode"] - 1) + 2 * i),
        ):
            f = q[role]
            require(
                stable([f["seq"], f["key"]]) == stable([seq, [s["episode"], i, role]]),
                "frame substitution",
            )
        if q["point"] is None or stable(q["pre"]) != stable(start):
            return None
        expected_call = [[s["episode"], i, "open"], [q["B"]["seq"], q["V"]["seq"]]]
        call = q["effect"]
        require(
            call is not None
            and stable([call["key"], call["seq"]]) == stable(expected_call)
            and stable(q["B"]["prediction"]) == stable(["open", q["point"]])
            and q["B"]["times"][-1] <= q["issue"] < q["sent"] <= q["V"]["times"][0],
            "unbound dispatch",
        )
        after = q["post"]
        if len(after["log"]) != i:
            return None
        event = after["log"][-1]
        outcome = event["outcome"]
        if outcome not in ("applied", "ignored"):
            return None
        added = outcome == "applied"
        before = start["scene"]
        updated = {
            **start,
            "clicks": [*start["clicks"], [*q["point"], 0, True]],
            "log": [
                *start["log"],
                {"window": before["window"], "event": goal, "outcome": outcome},
            ],
            "opens": start["opens"] + ([goal] if added else []),
            "scene": {
                **before,
                "window": goal if added else before["window"],
                "tick": i,
            },
        }
        if stable(updated) != stable(after):
            return None
        # Check the prescribed intervention only after reconstructing the event.
        if s["word"][i - 1] != ("A" if added else "I") or q["armed"] != (
            {} if added else {"open": "silent"}
        ):
            return None
        visits.append(added)
        start = updated
    return tuple(visits)


def prefix_inputs(row, position):
    """Compare only validated prefixes. Never include the current result in history."""
    qs = through(row, position)
    frames = [q[role] for q in qs for role in ("B", "V")]
    coords = row["spec"]["goal"], tuple(tuple(q["point"]) for q in qs)
    rgb = coords, tuple(f["rgb"] for f in frames)
    reader = tuple(
        (
            f["grid"],
            pack("<29f", *f["scores"]),
            tuple(f["cells"]),
            stable(f["prediction"]),
        )
        for f in frames
    )
    effect = tuple(
        (
            pack("<15f", *call["features"]),
            pack("<3f", *call["logits"]),
            pack("<3f", *call["probabilities"]),
            call["verdict"],
        )
        for call in (q["effect"] for q in qs)
    )
    model = rgb, reader, effect
    before, after = qs[-1]["pre"], qs[-1]["post"]
    history = stable(
        {
            "scenes": [q[k]["scene"] for q in qs for k in ("pre", "post")],
            "deliveries": after["clicks"],
            "prior_events": before["log"],
            "prior_visits": before["opens"],
            "current_hit": [after["log"][-1][k] for k in ("event", "window")],
        }
    )
    return {
        "rgb": rgb,
        "model": model,
        "history": (model, history),
        "jpeg": (coords, tuple(f["jpeg"] for f in frames)),
    }


def one_prefix(row, position):
    labels = prefix_visits(row, position)
    q = through(row, position)[-1]
    before = q["pre"]["scene"]
    return {
        "episode": row["spec"]["episode"],
        "ready": before["window"] == row["spec"]["goal"]
        and before["status"] == "ready",
        "issued": q["point"] is not None,
        "verdict": q["effect"]["verdict"] if q["effect"] else "missing",
        "eligible": labels is not None,
        "validated_visit": None if labels is None else labels[-1],
    }


def position_audit(groups, goal, position):
    """See VISIT_PREFIX at PREFIX_DESIGN. Each endpoint belongs to one pair."""
    pairs, missing, seen = [], [], set()
    complete_groups = 0
    totals = {
        level: dict.fromkeys(("classes", "forced_max", "unambiguous"), 0)
        for level in PREFIX_LEVELS
    }
    for (target, wave, seed, _), cases in sorted(groups.items()):
        if goal != target:
            continue
        sides = {w: one_prefix(row, position) for w, row in cases.items()}
        keys = {
            w: prefix_inputs(cases[w], position)
            for w, side in sides.items()
            if side["eligible"]
        }
        missing.extend(s["episode"] for s in sides.values() if not s["eligible"])
        for a, b in PAIRS[position]:
            left, right = sides[a], sides[b]
            complete = a in keys and b in keys
            if complete:
                require(
                    left["validated_visit"] is True
                    and right["validated_visit"] is False,
                    "inconsistent observed visit labels",
                )
            for side in (left, right):
                require(side["episode"] not in seen, "reused endpoint")
                seen.add(side["episode"])
            pairs.append(
                {
                    "wave": wave,
                    "seed": seed,
                    "paths": [a, b],
                    "sides": [left, right],
                    "complete": complete,
                    "same": {
                        k: keys[a][k] == keys[b][k] if complete else None
                        for k in PREFIX_LEVELS
                    },
                }
            )
        if len(keys) != 4:
            continue
        complete_groups += 1
        for level in PREFIX_LEVELS:
            classes = defaultdict(Counter)
            for word, key in keys.items():
                classes[key[level]][sides[word]["validated_visit"]] += 1
            dest = totals[level]
            dest["classes"] += len(classes)
            dest["forced_max"] += sum(max(c.values()) for c in classes.values())
            dest["unambiguous"] += sum(
                c.total() for c in classes.values() if len(c) == 1
            )
    require(len(seen) == 48 and len(pairs) == 24, "incomplete prefix pairing")
    n = sum(p["complete"] for p in pairs)
    counts = {}
    for k in PREFIX_LEVELS:
        conflicts = sum(p["same"][k] is True for p in pairs)
        counts[k] = {
            "conflicts": conflicts,
            "forced_upper": 2 * n - conflicts,
            "error_free_upper": 2 * n - 2 * conflicts,
        }
    return {
        "design": PREFIX_DESIGN,
        "position": position,
        "ineligible": sorted(missing),
        "pairs": pairs,
        "complete_pairs": n,
        "paired_items": 2 * n,
        "pair_bounds": counts,
        "complete_groups": complete_groups,
        "grouped_items": 4 * complete_groups,
        "exact": totals,
    }


def observations(row):
    a, b = row["requests"]
    frames = (a["B"], a["V"], b["B"], b["V"])
    coords = (row["spec"]["goal"], tuple(a["point"]), tuple(b["point"]))
    rgb = tuple(f["rgb"] for f in frames)
    values = {
        "coordinates": (),
        "final_rgb": rgb[-1],
        "rgb": rgb,
        "jpeg": tuple(f["jpeg"] for f in frames),
        "grid": tuple(f["grid"] for f in frames),
        "pool": tuple((pack("<29f", *f["scores"]), tuple(f["cells"])) for f in frames),
        "features": tuple(pack("<15f", *q["effect"]["features"]) for q in (a, b)),
        "logits": tuple(pack("<3f", *q["effect"]["logits"]) for q in (a, b)),
        "probabilities": tuple(
            pack("<3f", *q["effect"]["probabilities"]) for q in (a, b)
        ),
        "verdicts": tuple(q["effect"]["verdict"] for q in (a, b)),
        # The next three are privileged diagnostics, never evidence for the policy.
        "final_window": b["post"]["scene"]["window"],
        "windows": tuple(q["post"]["scene"]["window"] for q in (a, b)),
        "rgb_and_final_count": (rgb, len(b["post"]["opens"])),
    }
    values["full"] = tuple(
        values[k]
        for k in (
            "rgb",
            "grid",
            "pool",
            "features",
            "logits",
            "probabilities",
            "verdicts",
        )
    )
    return {k: (coords, v) for k, v in values.items()}


def bounds(classes, all_present):
    """Count matches with guessing, and uniform labels without guessing."""
    result = {
        "classes": len(classes),
        "sequence_max": 0,
        "count_max": 0,
        "all_equal": int(all_present and len(classes) == 1),
        "flag_denominator": 0,
        "known_first": 0,
        "known_second": 0,
        "known_sequence": 0,
        "known_count": 0,
    }
    for labels in classes:
        n = len(labels)
        sequences = Counter(labels)
        counts = Counter(map(sum, labels))
        result["sequence_max"] += max(sequences.values())
        result["count_max"] += max(counts.values())
        if all_present:
            # Missing paths could turn apparent unanimity into a conflict.
            result["flag_denominator"] += 2 * n
            result["known_first"] += n * int(len({v[0] for v in labels}) == 1)
            result["known_second"] += n * int(len({v[1] for v in labels}) == 1)
            result["known_sequence"] += n * int(len(sequences) == 1)
            result["known_count"] += n * int(len(counts) == 1)
    return result


def recount(rows):
    groups = defaultdict(dict)
    for row in rows:
        s = row["spec"]
        require(len(row["requests"]) == 2, "missing or extra request record")
        items = groups[s["goal"], s["wave"], s["seed"], s["flipped"]]
        require(s["word"] not in items, "duplicate path")
        items[s["word"]] = row
    require(len(groups) == 24, "missing comparison group")
    report = {}
    for goal in "BC":
        by_level = {k: Counter() for k in LEVELS}
        incomplete = []
        matched = present = total = 0
        for key, items in sorted(groups.items()):
            if key[0] != goal:
                continue
            total += 1
            require(set(items) == {"AA", "AI", "II", "IA"}, "missing path")
            samples = []
            for row in items.values():
                visits = prefix_visits(row)
                if visits is None:
                    incomplete.append(row["spec"]["episode"])
                else:
                    samples.append((observations(row), visits))
            complete = len(samples) == 4
            present += complete
            for level in LEVELS:
                categories = defaultdict(list)
                for values, labels in samples:
                    categories[values[level]].append(labels)
                by_level[level].update(bounds(categories.values(), complete))
                if level == "rgb" and complete and len(categories) == 1:
                    matched += int(len({v for _, v in samples}) == 4)
        require(total == 12, "wrong goals or layout count")
        report[goal] = {
            "groups": total,
            "complete_groups": present,
            "matched_groups": matched,
            "match_denominator": 4 * total - len(incomplete),
            "uniformity_episode_denominator": 4 * present,
            "incomplete_episodes": sorted(incomplete),
            "levels": by_level,
            "prefix": {str(i): position_audit(groups, goal, i) for i in (1, 2)},
        }
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=PUBLIC)
    print(json.dumps(recount(read(parser.parse_args().archive)), indent=2))
