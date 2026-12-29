"""Length-only split assignment, support counts and causal V2 rows."""

from __future__ import annotations

from collections import Counter, deque

from openskydive.desktop_data.common import box_for, digest

from . import FRACTIONS, HISTORY, SEED, require
from .images import Placement, canvas_label
from .selection import Task


def bucket(length: int) -> str:
    require(length > 0, "empty trajectory")
    if length <= 8:
        return "1-8"
    if length <= 16:
        return "9-16"
    if length <= 32:
        return "17-32"
    return "33+"


def assign(members: dict[str, list[str]], lengths: dict[str, int]) -> dict[str, str]:
    """No target, outcome or image content is consulted by the assignment objective."""
    weights = {}
    total = Counter()
    seen = set()
    for group, sources in members.items():
        require(sources and len(set(sources)) == len(sources) and not seen.intersection(sources),
                "ambiguous membership")
        seen.update(sources)
        weights[group] = Counter(bucket(lengths[s]) for s in sources)
        total.update(weights[group])
    assigned = {}
    counts = {s: Counter() for s in FRACTIONS}
    order = sorted(weights, key=lambda g: (
        -max(n / total[b] for b, n in weights[g].items()), digest(f"{SEED}|order|{g}")
    ))
    for group in order:
        amount = weights[group]

        def cost(split: str):
            # Increment in squared error divided by expected count. Drop constant terms.
            value = sum((n*n + 2*n*counts[split][b]) / (total[b] * FRACTIONS[split])
                        for b, n in sorted(amount.items()))
            return value, digest(f"{SEED}|tie|{group}|{split}")

        choice = min(FRACTIONS, key=cost)
        assigned[group] = choice
        counts[choice].update(amount)
    return assigned


def build_plan(members: dict[str, list[str]], placements: dict[str, Placement]) -> list[dict]:
    assignments = assign(members, {s: len(p.slots) for s, p in placements.items()})
    plan = []
    for group, sources in members.items():
        for source in sources:
            placement = placements[source]
            plan.append({
                "trajectory": source, "group": group, "split": assignments[group],
                "slots": list(placement.slots), "source_size": list(placement.size),
            })
    return sorted(plan, key=lambda x: digest(f"{SEED}|source|{x['trajectory']}"))


def partition_report(tasks: dict[str, Task], plan: list[dict]) -> dict:
    """Count a target at step j for horizon k exactly when j >= k. Never pad denominators."""
    report = {}
    for split in FRACTIONS:
        part = [p for p in plan if p["split"] == split]
        groups = {p["group"] for p in part}
        lengths = Counter()
        horizon = {
            k: {"targets": 0, "sources": 0, "groups": set(), "location_targets": 0,
                "location_sources": 0, "location_groups": set(), "instruction_targets": 0}
            for k in range(HISTORY + 1)
        }
        rows = 0
        for item in part:
            task = tasks[item["trajectory"]]
            n = len(task.steps)
            lengths[bucket(n)] += 1
            rows += n
            points = sum(s.label.xy is not None for s in task.steps)
            for k in range(min(n, HISTORY + 1)):
                stat = horizon[k]
                stat["targets"] += n - k
                stat["sources"] += 1
                stat["groups"].add(item["group"])
                stat["location_targets"] += points
                if points:
                    stat["location_sources"] += 1
                    stat["location_groups"].add(item["group"])
                if task.instruction:
                    stat["instruction_targets"] += n - k
                points -= int(task.steps[k].label.xy is not None)
        for stat in horizon.values():
            stat["groups"] = len(stat["groups"])
            stat["location_groups"] = len(stat["location_groups"])
        report[split] = {
            "groups": len(groups), "sources": len(part), "rows": rows, "length_buckets": dict(lengths),
            "available_history": {str(k): v for k, v in horizon.items()},
        }
    return report


def examples(tasks: dict[str, Task], plan: list[dict]):
    """No future counts or stop/outcome flags in observations. Current labels stay at top level."""
    index = 0
    for item in plan:
        task = tasks[item["trajectory"]]
        size = tuple(item["source_size"])
        history = deque(maxlen=HISTORY)
        for step, (event, slot) in enumerate(zip(task.steps, item["slots"], strict=True)):
            target = canvas_label(event.label, size)
            row = {
                "index": index, "id": digest(f"{task.source}:{step}"), "trajectory": task.source,
                "step": step, "previous_index": index - 1 if step else -1, "time_valid": False,
                "group": item["group"], "split": item["split"], "source_size": list(size),
                "box": list(box_for(*size)), "os": "Ubuntu", "apps": ["unknown"],
                "instruction": task.instruction, "instruction_valid": bool(task.instruction),
                "history": list(history), **target,
            }
            yield slot, row
            history.append(target)
            index += 1
