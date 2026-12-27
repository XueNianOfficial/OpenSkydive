"""Original-host CPU replay from captured RGB and separate, reproducible public checks."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from math import isfinite
from re import fullmatch

import cv2
import numpy as np
import torch

from ..duplex.device_overlap_audit import typed_equal
from ..online.audit import foreground
from ..online.run import playback
from ..online.score import lookup
from ..overlap.disclosure import fields
from ..paired.evidence import require, run_path
from ..relay import APPS, CLASSES, HEIGHT, WIDTH
from ..relay.model import read_grid, shrink
from ..stripe_study import accuracy, downstream
from ..stripe_study.run import cpu_only, grid_bytes


def original_grid(folder, grid):
    require(fullmatch(r"[0-9a-f]{64}", grid), "invalid original grid key")
    raw = (folder / "grids" / (grid + ".f32")).read_bytes()
    require(
        len(raw) == accuracy.SIZE * 4 and sha256(raw).hexdigest() == grid,
        "wrong saved grid",
    )
    data = np.frombuffer(raw, dtype="<f4").reshape(1, CLASSES, 18, 30)
    require(np.isfinite(data).all(), "nonfinite original grid")
    return data


def predictions(row):
    return [o for o in row["readings"] if o["reason"] != "cache"]


def rgb_key(row, seq):
    f = row["captures"][seq - 1]
    require(f["seq"] == seq and fullmatch("[0-9a-f]{64}", f["rgb"]), "invalid RGB")
    return f["rgb"]


def stored_receipts(row):
    for action in row["actions"]:
        for c in action["checks"]:
            if "mismatch" in c:
                yield (
                    rgb_key(row, action["draft_seq"]),
                    rgb_key(row, c["seq"]),
                    c,
                )


def receipts(row, rgb, model):
    values = []
    for draft, saved, _ in stored_receipts(row):
        raw = []

        def tap(module, inputs, output, raw=raw):
            raw.append(float(output[0]))

        with model.register_forward_hook(tap):
            probability = model.changed(rgb(draft), rgb(saved))
        require(len(raw) == 1, "receipt replay did not call the model once")
        values.append([probability, raw[0]])
    return values


def policy_vectors(outputs):
    return {k: [v["logits"] for v in items] for k, items in outputs.items()}


@torch.inference_mode()
def generate(name, meta, rows, models):
    """Do not cache model inference. Recompute every non-cache call, including discards."""
    cpu_only()
    folder = run_path(name)
    grid_index = meta["postflight"]["grid_index"]
    views = {}
    errors = {}
    sessions = {}

    @lru_cache(maxsize=16)
    def rgb(key):
        frame = cv2.imread(str(folder / "images" / (key + ".png")), cv2.IMREAD_COLOR)
        require(frame is not None and frame.shape == (HEIGHT, WIDTH, 3), "missing RGB")
        image = np.ascontiguousarray(frame[:, :, ::-1])
        require(sha256(image).hexdigest() == key, "different original pixels")
        return image

    images = sorted({f["rgb"] for row in rows for f in row["captures"]})
    require(
        all(fullmatch("[0-9a-f]{64}", key) for key in images)
        and {p.name for p in (folder / "images").iterdir()}
        == {k + ".png" for k in images},
        "different RGB inventory",
    )
    for key in images:
        rgb(key)

    @lru_cache(maxsize=64)
    def original(key):
        values = original_grid(folder, key)
        x = torch.from_numpy(values.copy()).contiguous(
            memory_format=torch.channels_last
        )
        scores, cells = read_grid(x)
        return values, scores[0].tolist(), cells[0].tolist()

    for row in rows:
        run = row["run"]
        sequence = []
        ref = {}
        by_source = {}
        for o, key in zip(predictions(row), grid_index[run], strict=True):
            data, pooled, cells = original(key)
            require(pooled == o["scores"] and cells == o["cells"], "unbound pooling")
            source = rgb_key(row, o["seq"])
            x = torch.from_numpy(shrink(rgb(source))).unsqueeze(0)
            logits = models.vision.reader(x)
            scores, indices = read_grid(logits)
            signature = sha256(grid_bytes(logits)).hexdigest()
            sequence.append(signature)
            record = {"scores": scores[0].tolist(), "cells": indices[0].tolist()}
            require(views.setdefault(signature, record) == record, "pooling changed")
            ref[o["seq"]] = record
            by_source[o["seq"]] = downstream.view(record)
            if key != signature and (signature, key) not in errors:
                delta = np.abs(logits.numpy().astype(np.float64) - data)
                errors[signature, key] = [
                    signature,
                    key,
                    float(delta.max()),
                    int(np.count_nonzero(delta)),
                    int(np.count_nonzero(delta > accuracy.GRID_LIMIT)),
                ]
        # The fixed-path helper indexes predictions by capture key. Use the actual
        # source sequence here so repeated images retain distinct recomputations.
        replay = {
            **row,
            "readings": [{**o, **ref.get(o["seq"], {})} for o in row["readings"]],
            "captures": [{**f, "rgb": f["seq"]} for f in row["captures"]],
        }
        sessions[run] = {
            "sequence": sequence,
            "downstream": downstream.replay(replay, by_source, models),
            "receipt": receipts(row, rgb, models.vision.receipt),
            "shadow": policy_vectors(playback(replay, models.nets)),
        }
    cpu_only()
    return {"sessions": sessions, "views": views, "grid_errors": list(errors.values())}


def grid_errors(errors):
    table = {}
    for ref, key, peak, unequal, bad in errors:
        require(
            ref != key
            and fullmatch("[0-9a-f]{64}", ref)
            and fullmatch("[0-9a-f]{64}", key)
            and (ref, key) not in table
            and type(peak) is float
            and isfinite(peak)
            and peak >= 0
            and type(unequal) is type(bad) is int
            and 0 <= bad <= unequal <= accuracy.SIZE
            and (peak > 0) == (unequal > 0)
            and (peak > accuracy.GRID_LIMIT) == (bad > 0),
            "invalid full-frame error projection",
        )
        table[ref, key] = [peak, unequal, bad]
    return table


def check_view(key, record):
    fields(record, ("scores", "cells"))
    require(
        fullmatch("[0-9a-f]{64}", key)
        and len(record["cells"]) == CLASSES - 1
        and all(type(i) is int and 0 <= i < 540 for i in record["cells"])
        and all(0 <= v <= 1 for v in record["scores"]),
        "invalid full-frame reference",
    )
    accuracy.vector(record["scores"], CLASSES - 1)


def peak_argmax(vector):
    return vector.index(max(vector))


def vectors(counts, actual, ref, width):
    for v, baseline in zip(actual, ref, strict=True):
        accuracy.vector(v, width)
        accuracy.vector(baseline, width)
        diff, bad = accuracy.differences(v, baseline)
        counts["vectors"] += 1
        counts["above_limit"] += int(bad > 0)
        counts["argmax_changes"] += peak_argmax(v) != peak_argmax(baseline)
        counts["flag_changes"] += sum(
            (a >= 0.5) != (b >= 0.5) for a, b in zip(v, baseline, strict=True)
        )
        counts["peak"] = max(counts["peak"], diff)


def compare_models(row, ref, views, counts):
    baseline = ref["downstream"]
    historical = downstream.historical(row)
    fields(baseline, tuple(historical))
    for key, width in downstream.WIDTH.items():
        vectors(counts[key], historical[key], baseline[key], width)
    flags = counts["actual_locations"]
    for actual, replay in zip(historical["locate"], baseline["locate"], strict=True):
        flags["items"] += 1
        flags["changed"] += not typed_equal(actual, replay)
    # Saves use a foreground class, not View.locate. The lookup control also
    # depends on that class. Reconstruct both from the reference Reader outputs.
    pooled = {
        o["seq"]: views[k]
        for o, k in zip(predictions(row), ref["sequence"], strict=True)
    }
    restored = [{**o, **pooled.get(o["seq"], {})} for o in row["readings"]]
    by_seq = {o["seq"]: o for o in restored}
    for t in row["transactions"]:
        goal = foreground(by_seq, t["seq"])
        key = "save_goals" if t["ordinal"] is not None else "blocked_goals"
        counts[key]["items"] += 1
        counts[key]["changed"] += t["goal"] != goal
        d = t["delivery"]
        if d and "worker_start" in d:
            key = "committed" if d["result"] == "committed" else "discarded"
            counts["candidate"][key] += 1
    expected = lookup(row)
    observed = lookup({**row, "readings": restored})
    require(expected.keys() == observed.keys(), "different lookup events")
    counts["dictionary"]["items"] += len(expected)
    counts["dictionary"]["changed"] += sum(expected[k] != observed[k] for k in expected)
    for (_, _, c), (p, logit) in zip(stored_receipts(row), ref["receipt"], strict=True):
        require(
            type(p) is float
            and type(logit) is float
            and 0 <= p <= 1
            and isfinite(logit)
            and abs(float(torch.tensor(logit).sigmoid()) - p) <= 1e-6,
            "invalid receipt replay",
        )
        vectors(counts["receipt"], [[c["mismatch"]]], [[p]], 1)
        if "comparison" in c:
            vectors(
                counts["interrupted_logit"], [[c["comparison"]["logit"]]], [[logit]], 1
            )
    historical = policy_vectors(row["shadow"])
    fields(ref["shadow"], tuple(historical))
    for kind, values in historical.items():
        vectors(counts["shadow_" + kind], values, ref["shadow"][kind], 13)


def compare_batch(meta, rows, reference, counts, grouped):
    """Check every prediction in recorded order, including repeated pixels and close."""
    fields(reference, ("sessions", "views", "grid_errors"))
    views = reference["views"]
    errors = grid_errors(reference["grid_errors"])
    for key, record in views.items():
        check_view(key, record)
    require(
        list(reference["sessions"]) == [r["run"] for r in rows],
        "incomplete model replay",
    )
    needed, used = set(), set()
    calls = counts["reader"]
    for row in rows:
        run = row["run"]
        session = reference["sessions"][run]
        fields(session, ("sequence", "downstream", "receipt", "shadow"))
        keys = meta["postflight"]["grid_index"][run]
        for o, key, baseline in zip(
            predictions(row), keys, session["sequence"], strict=True
        ):
            image = rgb_key(row, o["seq"])
            used.add(baseline)
            if baseline != key:
                needed.add((baseline, key))
            actual = {"grid": key, "scores": o["scores"], "cells": o["cells"]}
            ref = {"grid": baseline, **views[baseline]}
            locations = {k["grid"]: accuracy.locations(k) for k in (actual, ref)}
            delta = accuracy.compare_call(actual, ref, errors, locations)
            calls["predictions"] += 1
            calls["grid_byte_matches"] += baseline == key
            calls["goal_checks"] += len(APPS)
            calls["score_checks"] += CLASSES - 1
            for k, v in delta.items():
                if k.endswith("_max"):
                    calls[k] = max(calls[k], v)
                else:
                    calls[k] += v
            grouped[image].add((key, baseline))
        compare_models(row, session, views, counts)
    require(
        views.keys() == used and errors.keys() == needed, "wrong reference coverage"
    )


def equivalent(counts):
    failed = {
        "grid_above_limit",
        "score_above_limit",
        "cells_changed",
        "flags_changed",
        "locations_changed",
        "above_limit",
        "argmax_changes",
        "flag_changes",
        "changed",
    }
    require(
        {"reader", "actual_locations", "receipt", *downstream.WIDTH} <= counts.keys()
        and counts["candidate"]["vectors"]
        == counts["candidate"]["committed"] + counts["candidate"]["discarded"],
        "missing original-model replay",
    )
    return not any(stats.get(k, 0) for stats in counts.values() for k in failed)


def summarize(batches, references, design):
    result = {}
    groups = {}
    for arm in ("H", "P4"):
        counts = defaultdict(Counter)
        grouped = defaultdict(set)
        for name, (meta, rows, _) in batches.items():
            if design[name][2] == arm:
                compare_batch(meta, rows, references[name], counts, grouped)
        result[arm] = {
            "equivalent": equivalent(counts),
            "counts": {k: dict(v) for k, v in counts.items()},
            "distinct_rgb": len(grouped),
            "different_grids_for_rgb": {
                key: sorted(map(list, v)) for key, v in grouped.items() if len(v) > 1
            },
        }
        groups[arm] = grouped
    common = groups["H"].keys() & groups["P4"].keys()
    result["rgb_overlap"] = {
        "both": len(common),
        "H_only": len(groups["H"]) - len(common),
        "P4_only": len(groups["P4"]) - len(common),
        "different_grids": sorted(
            key for key in common if groups["H"][key] != groups["P4"][key]
        ),
    }
    return result
