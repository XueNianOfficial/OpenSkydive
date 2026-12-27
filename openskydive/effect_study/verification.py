"""Public cross-checks on the fixed frame identities, original outputs and new vectors."""

from collections import Counter
from math import exp, fsum
from struct import pack, unpack

from ..duplex.device_overlap_audit import typed_equal
from ..overlap.disclosure import fields
from ..page_study import reference
from ..paired.evidence import require
from ..relay import APPS, CLASSES
from ..relay.model import RESULTS
from ..stripe_study import accuracy
from . import features, inputs


def reader_records(rows, images):
    by_key = {}
    by_grid = {}
    locations = {}
    for expected, r in zip(inputs.gallery(rows), images, strict=True):
        fields(r, ("rgb", "grid", "scores", "cells"))
        key = r["grid"]
        view = {"scores": r["scores"], "cells": r["cells"]}
        reference.check_view(key, view)
        fp32(r["scores"], CLASSES - 1)
        require(
            r["rgb"] == expected and typed_equal(by_grid.setdefault(key, view), view),
            "reordered Reader or inconsistent pool",
        )
        by_key[expected] = r
        locations[expected] = dict(zip(APPS, accuracy.locations(view), strict=True))
    return by_key, locations


def compare_readers(batches, readers, differences):
    errors = reference.grid_errors(differences)
    require(len(errors) == len(differences), "ambiguous grid comparison")
    counts = Counter()
    seen, used, sites = set(), set(), {}
    for _, rgb, key, original in inputs.forwards(batches, readers):
        ref = {"grid": key, "scores": original["scores"], "cells": original["cells"]}
        rec = readers[rgb]
        seen.add(rgb)
        if rec["grid"] != key:
            used.add((key, rec["grid"]))
        for x in (rec, ref):
            if x["grid"] not in sites:
                sites[x["grid"]] = accuracy.locations(x)
        diff = accuracy.compare_call(rec, ref, errors, sites)
        counts["comparisons"] += 1
        counts["grid_byte_matches"] += rec["grid"] == key
        counts["score_checks"] += CLASSES - 1
        counts["location_checks"] += len(APPS)
        for k, value in diff.items():
            if k.endswith("_max"):
                counts[k] = max(counts[k], value)
            else:
                counts[k] += value
    require(used == errors.keys(), "unbound grid differences")
    require(
        not any(
            counts[k]
            for k in (
                "grid_above_limit",
                "score_above_limit",
                "cells_changed",
                "flags_changed",
                "locations_changed",
            )
        ),
        "Reader comparison failed",
    )
    counts.update(
        distinct_rgb=len(readers),
        with_original=len(seen),
        without_original=len(readers) - len(seen),
        distinct_grids=len({x["grid"] for x in readers.values()}),
    )
    return dict(counts)


def fp32(values, width):
    accuracy.vector(values, width)
    require(
        all(type(x) is float for x in values)
        and all(abs(x) <= 3.4028234663852886e38 for x in values)
        and tuple(values) == unpack(f"<{width}f", pack(f"<{width}f", *values)),
        "missing FP32 vector",
    )


def vector(call):
    """Original FP32 probability from the recorded logits, checked independently in double."""
    logits, p = call["logits"], call["probabilities"]
    for values in (logits, p):
        fp32(values, len(RESULTS))
    peak = max(logits)
    numerators = [exp(x - peak) for x in logits]
    expected = [x / fsum(numerators) for x in numerators]
    err, bad = accuracy.differences(p, expected)
    require(
        not bad
        and min(p) >= 0
        and max(p) <= 1
        and abs(fsum(p) - 1) < 1e-5
        and RESULTS[logits.index(peak)] == call["verdict"]
        and all((a >= 0.5) == (b >= 0.5) for a, b in zip(p, expected, strict=True)),
        "Effect softmax or verdict",
    )
    return err


def compare_effects(rows, outputs, locations, readers):
    combinations = {}
    projections = {}
    counts = Counter(softmax_max=0.0, original_probability_max=0.0)
    for a, r in zip(rows, outputs, strict=True):
        fields(r, ("identity", "calls"))
        require(
            typed_equal(r["identity"], inputs.identity(a)), "incorrect action identity"
        )
        for (role, b, v), call in zip(inputs.cases(a), r["calls"], strict=True):
            fields(
                call,
                (
                    "pair",
                    "seq",
                    "features",
                    "logits",
                    "probabilities",
                    "verdict",
                    "locate",
                ),
            )
            expected = locations[b["rgb"]][a["goal"]]
            require(
                call["pair"] == role
                and typed_equal(call["seq"], [b["seq"], v["seq"]])
                and typed_equal(call["locate"], expected),
                "incorrect pair binding",
            )
            if role in ("BV", "BB", "BX"):
                require(
                    typed_equal(expected, [a["kind"], a["input"]]),
                    "incorrect original localization",
                )
            counts["softmax_max"] = max(counts["softmax_max"], vector(call))
            fp32(call["features"], 15)
            signature = features.signature(call)
            require(
                signature
                == features.projection(
                    readers[b["rgb"]]["scores"],
                    readers[v["rgb"]]["scores"],
                    a["goal"],
                    a["kind"],
                ),
                "changed affine layer input",
            )
            key = inputs.combination(a, b, v)
            actual = [call[k] for k in ("logits", "probabilities", "verdict", "locate")]
            require(
                typed_equal(combinations.setdefault(key, actual), actual)
                and typed_equal(
                    projections.setdefault(signature, actual[:3]), actual[:3]
                ),
                "inconsistent predictions for repeated inputs",
            )
            if role == "BV":
                p, ref = call["probabilities"], a["original_probabilities"]
                peak, bad = accuracy.differences(p, ref)
                require(
                    call["verdict"] == "accept"
                    and not bad
                    and all(
                        (x >= 0.5) == (y >= 0.5) for x, y in zip(p, ref, strict=True)
                    ),
                    "failed to reproduce online check",
                )
                counts["original_probability_max"] = max(
                    counts["original_probability_max"], peak
                )
                counts["identical_probabilities"] += typed_equal(p, ref)
            counts[role] += 1
            counts["calls"] += 1
    counts["unique_inputs"] = len(combinations)
    counts["unique_affine_inputs"] = len(projections)
    require(
        counts["BX"] == sum(len(a["images"]) for a in rows)
        and all(counts[role] == len(rows) for role in ("BV", *inputs.CONTROLS)),
        "incorrect role totals",
    )
    return dict(counts)


def check(batches, rows, images, outputs, differences):
    readers, locations = reader_records(rows, images)
    return {
        "reader": compare_readers(batches, readers, differences),
        "effect": compare_effects(rows, outputs, locations, readers),
    }
