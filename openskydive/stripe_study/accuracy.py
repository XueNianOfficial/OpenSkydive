"""Compare full grids, locations, scores and downstream decisions on the fixed paths."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from math import isfinite
from re import fullmatch

import numpy as np
import torch

from ..duplex.device_overlap_audit import typed_equal
from ..overlap.disclosure import fields
from ..paired.evidence import require
from ..relay import APPS, CLASSES
from ..relay.model import read_grid
from . import downstream
from .design import ARMS

SIZE = CLASSES * 18 * 30
GRID_LIMIT = 1e-4


def number(x):
    return type(x) in (float, int) and isfinite(x)


def vector(v, width):
    require(
        type(v) is list and len(v) == width and all(number(x) for x in v),
        "invalid score vector",
    )


def differences(a, b):
    """The tolerance is relative to the reference b, including near zero."""
    delta = [abs(x - y) for x, y in zip(a, b, strict=True)]
    return max(delta), sum(
        d > 1e-5 + 1e-5 * abs(y) for d, y in zip(delta, b, strict=True)
    )


def check_call(call):
    fields(call, ("arm", "times", "workers", "grid", "scores", "cells"))
    vector(call["scores"], CLASSES - 1)
    require(
        type(call["grid"]) is str
        and fullmatch(r"[0-9a-f]{64}", call["grid"])
        and all(0 <= v <= 1 for v in call["scores"])
        and type(call["cells"]) is list
        and len(call["cells"]) == CLASSES - 1
        and all(type(k) is int and 0 <= k < 540 for k in call["cells"]),
        "invalid Reader evidence",
    )


def grid_pairs(calls):
    return sorted(
        {
            (calls["H"][key]["grid"], rec["grid"])
            for arm in ARMS
            for key, rec in calls[arm].items()
            if calls["H"][key]["grid"] != rec["grid"]
        }
    )


@torch.inference_mode()
def grids(folder, calls):
    """Hash every local FP32 grid, re-pool it, then derive the public errors."""
    stored = {}
    for rows in calls.values():
        for rec in rows.values():
            output = (rec["scores"], rec["cells"])
            require(
                stored.setdefault(rec["grid"], output) == output,
                "same grid, different pooled outputs",
            )
    require(
        {p.name for p in folder.iterdir()} == {k + ".f32" for k in stored},
        "grid file inventory",
    )

    @lru_cache(maxsize=32)
    def load(key):
        raw = (folder / (key + ".f32")).read_bytes()
        require(
            len(raw) == SIZE * 4 and sha256(raw).hexdigest() == key, "FP32 grid digest"
        )
        grid = np.frombuffer(raw, dtype="<f4").reshape(1, CLASSES, 18, 30)
        require(np.isfinite(grid).all(), "nonfinite grid")
        return grid

    for key, (scores, cells) in stored.items():
        # Reader returns channels-last grids. Recreate that layout after decoding
        # the canonical NCHW bytes so the same pooling kernel is used.
        x = torch.from_numpy(load(key).copy()).contiguous(
            memory_format=torch.channels_last
        )
        s, c = read_grid(x)
        require(
            c[0].tolist() == cells and s[0].tolist() == scores, "grid pooling mismatch"
        )
    rows = []
    for ref, key in grid_pairs(calls):
        delta = np.abs(load(key).astype(np.float64) - load(ref))
        rows.append(
            [
                ref,
                key,
                float(delta.max()),
                int(np.count_nonzero(delta)),
                int(np.count_nonzero(delta > GRID_LIMIT)),
            ]
        )
    return rows


def errors(calls, rows):
    """Identical digests imply zero error. Other differences require a projection."""
    require(type(rows) is list, "invalid error table")
    table = {}
    for pair, row in zip(grid_pairs(calls), rows, strict=True):
        require(
            type(row) is list and len(row) == 5 and tuple(row[:2]) == pair,
            "wrong grid pair",
        )
        peak, unequal, failed = row[2:]
        require(
            number(peak)
            and peak >= 0
            and type(unequal) is type(failed) is int
            and 0 <= failed <= unequal <= SIZE
            and (peak > 0) == (unequal > 0)
            and (peak > GRID_LIMIT) == (failed > 0),
            "inconsistent grid comparison",
        )
        table[pair] = row[2:]
    return table


def locations(rec):
    v = downstream.view(rec)
    return [downstream.locate(v, goal) for goal in APPS]


def compare_call(rec, ref, stats, locations_by_grid):
    if rec["grid"] == ref["grid"]:
        require(
            rec["scores"] == ref["scores"] and rec["cells"] == ref["cells"],
            "colliding grid outputs",
        )
        peak = unequal = bad = 0
    else:
        peak, unequal, bad = stats[ref["grid"], rec["grid"]]
    score, wrong = differences(rec["scores"], ref["scores"])
    cells = [
        i
        for i, (a, b) in enumerate(zip(rec["cells"], ref["cells"], strict=True))
        if a != b
    ]
    flags = sum(
        (x >= 0.5) != (y >= 0.5)
        for x, y in zip(rec["scores"], ref["scores"], strict=True)
    )
    locations_changed = sum(
        a != b
        for a, b in zip(
            locations_by_grid[rec["grid"]], locations_by_grid[ref["grid"]], strict=True
        )
    )
    return {
        "grid_max": peak,
        "score_max": score,
        "grid_changed": unequal,
        "grid_above_limit": bad,
        "score_above_limit": wrong,
        "cells_changed": len(cells),
        "flags_changed": flags,
        "visible_cells_changed": sum(ref["scores"][i] >= 0.5 for i in cells),
        "locations_changed": locations_changed,
    }


def impacts(calls, positions):
    """Describe distinct inputs from round zero, separate from the all-call gate."""
    outputs = {}
    for a in ARMS:
        changed = Counter()
        classes = {
            name: Counter(images=0, cells=0, flags=0, above_tolerance=0)
            for name in ("app", "page", "foreground", "state")
        }
        transitions = Counter()
        example = None
        for (r, key), rec in calls[a].items():
            if r != 0:
                continue
            ref = calls["H"][r, key]
            for group, start, end in (
                ("app", 0, 12),
                ("page", 12, 13),
                ("foreground", 13, 25),
                ("state", 25, 29),
            ):
                x, y = rec["scores"][start:end], ref["scores"][start:end]
                n = sum(rec["cells"][i] != ref["cells"][i] for i in range(start, end))
                f = sum((s >= 0.5) != (t >= 0.5) for s, t in zip(x, y, strict=True))
                _, err = differences(x, y)
                classes[group].update(
                    cells=n,
                    flags=f,
                    above_tolerance=err,
                    images=int(bool(n or f or err)),
                )
            before, after = positions[ref["grid"]], positions[rec["grid"]]
            if before != after:
                changed["images"] += 1
            for goal, p, q in zip(APPS, before, after, strict=True):
                if p == q:
                    continue
                op = p[0] if p else "abstain"
                new = q[0] if q else "abstain"
                transitions[op + "_to_" + new] += 1
                changed["locations"] += 1
                if example is None:
                    example = {"rgb": key, "target": goal, "H": p, "arm": q}
        outputs[a] = {
            "changed_location_images": changed["images"],
            "changed_locations": changed["locations"],
            "transitions": dict(transitions),
            "first_changed_location": example,
            "classes": {k: dict(c) for k, c in classes.items()},
        }
    return outputs


def reader(samples, calls, grid_rows):
    stats = errors(calls, grid_rows)
    positions = {}
    by_grid = {}
    for arm in ARMS:
        for item in calls[arm].values():
            k = item["grid"]
            pred = (item["scores"], item["cells"])
            require(by_grid.setdefault(k, pred) == pred, "grid output varies")
            if k not in positions:
                positions[k] = locations(item)
    results = {}
    for arm in ARMS:
        entries = {}
        stable = {}
        counts = Counter()
        failed = set()
        worst = None
        highest = -1
        for (r, key), rec in calls[arm].items():
            ref = calls["H"][r, key]
            cur = compare_call(rec, ref, stats, positions)
            cur["unstable"] = int(stable.setdefault(key, rec["grid"]) != rec["grid"])
            if arm == "H":
                old = samples[key]
                cur["historical_score_max"], cur["historical_score_failures"] = (
                    differences(rec["scores"], old["scores"])
                )
                cur["historical_scores_changed"] = sum(
                    a != b for a, b in zip(rec["scores"], old["scores"], strict=True)
                )
                cur["historical_cell_failures"] = sum(
                    a != b for a, b in zip(rec["cells"], old["cells"], strict=True)
                )
                cur["historical_flags_changed"] = sum(
                    (x >= 0.5) != (y >= 0.5)
                    for x, y in zip(rec["scores"], old["scores"], strict=True)
                )
            fail = any(
                v > 0
                for k, v in cur.items()
                if k != "grid_changed" and not k.endswith("_max")
            )
            if fail:
                failed.add(key)
            cur["failed_calls"] = int(fail)
            cur["same_grid_calls"] = int(rec["grid"] == ref["grid"])
            for name, val in cur.items():
                if name.endswith("_max"):
                    entries[name] = max(val, entries.get(name, 0))
                else:
                    counts[name] += val
            if cur["grid_max"] > highest:
                highest = cur["grid_max"]
                worst = [r, key]
        results[arm] = {
            "calls": len(calls[arm]),
            "failing_images": len(failed),
            "worst_grid": worst if highest > 0 else None,
            **entries,
            **counts,
        }
    return results, impacts(calls, positions)


def downstream_outputs(organized, predictions, models):
    return {
        arm: {
            s: downstream.replay(row, predictions[arm], models)
            for s, row in organized.items()
        }
        for arm in ARMS
    }


def compare_history(organized, replays):
    fields(replays, ARMS)
    controls = {s: downstream.historical(row) for s, row in organized.items()}
    results = {}
    for arm in ARMS:
        outcomes = replays[arm]
        fields(outcomes, controls)
        groups = {}
        for kind, count in downstream.COUNTS.items():
            n = bad = decisions = 0
            maximum = 0
            first = None
            for s, baseline in controls.items():
                fields(outcomes[s], downstream.COUNTS)
                require(type(outcomes[s][kind]) is list, "invalid event list")
                pairs = zip(outcomes[s][kind], baseline[kind], strict=True)
                for i, (actual, reference) in enumerate(pairs):
                    n += 1
                    if kind == "locate":
                        require(
                            actual is None
                            or (
                                type(actual) is list
                                and len(actual) == 2
                                and actual[0] in ("page", "open")
                                and type(actual[1]) is list
                                and len(actual[1]) == 2
                                and all(
                                    type(x) is int and 16 <= x < limit and x % 32 == 16
                                    for x, limit in zip(
                                        actual[1], (960, 576), strict=True
                                    )
                                )
                            ),
                            "invalid location",
                        )
                        changed = not typed_equal(actual, reference)
                        outside = False
                    else:
                        vector(actual, downstream.WIDTH[kind])
                        peak, violations = differences(actual, reference)
                        outside = bool(violations)
                        maximum = max(maximum, peak)
                        changed = actual.index(max(actual)) != reference.index(
                            max(reference)
                        )
                    bad += int(outside)
                    decisions += int(changed)
                    if (outside or changed) and first is None:
                        first = [s, i]
            require(n == count, "incomplete original history")
            groups[kind] = {
                "n": n,
                "changed": decisions,
                "numeric_failures": bad,
                "max_error": None if kind == "locate" else maximum,
                "first_failure": first,
            }
        results[arm] = groups
    return results
