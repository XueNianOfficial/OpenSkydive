"""Original-host independent FP64 calculations. These are not online measurements."""

from collections import Counter

import numpy as np
import torch

from ..page_study.reference import original_grid
from ..paired.evidence import digest, require, run_path
from ..relay import APPS
from ..stripe_study import accuracy
from . import inputs


def softmax(x, axis=-1):
    """Recompute the probabilities independently of the FP32 Torch operators."""
    exp = np.exp(x - x.max(axis=axis, keepdims=True))
    return exp / exp.sum(axis=axis, keepdims=True)


def pool(grid):
    """Normalize all 30 classes, then drop background and pool over the 18×30 sites."""
    scores = softmax(grid[0].astype(np.float64), 0)[1:].reshape(29, -1)
    return scores.max(axis=1), scores.argmax(axis=1)


def compare_grids(folder, batches, images):
    directory = folder / "grids"
    readers = {r["rgb"]: r for r in images}
    expected = {r["grid"] + ".f32" for r in images}
    require(
        {p.name for p in directory.iterdir()} == expected, "different grid inventory"
    )
    grids = {}
    scores = Counter(max_abs=0.0)
    for r in images:
        key = r["grid"]
        if key not in grids:
            grids[key] = original_grid(folder, key)
        p, c = pool(grids[key])
        scores["items"] += len(c)
        scores["max_abs"] = max(scores["max_abs"], float(np.abs(p - r["scores"]).max()))
        scores["changed_cells"] += int(np.count_nonzero(c != r["cells"]))
        scores["changed_flags"] += int(
            np.count_nonzero((p >= 0.5) != (np.asarray(r["scores"]) >= 0.5))
        )
    diff = {}
    for batch, rgb, old, _ in inputs.forwards(batches, readers):
        new = readers[rgb]["grid"]
        if old != new and (old, new) not in diff:
            delta = np.abs(
                grids[new].astype(np.float64) - original_grid(run_path(batch), old)
            )
            diff[old, new] = [
                old,
                new,
                float(delta.max()),
                int(np.count_nonzero(delta)),
                int(np.count_nonzero(delta > accuracy.GRID_LIMIT)),
            ]
    return list(diff.values()), dict(scores)


def layers():
    """Read only the three trained affine layers. Do not use Effect.forward."""
    require(digest(inputs.CHECKPOINT) == inputs.WEIGHT, "different observer")
    state = torch.load(inputs.CHECKPOINT, map_location="cpu", weights_only=True)[
        "effect"
    ]
    return [
        (
            state[f"net.{i}.weight"].numpy().astype(np.float64),
            state[f"net.{i}.bias"].numpy().astype(np.float64),
        )
        for i in (0, 2, 4)
    ]


def forward(linears, b, v, goal, kind):
    indices = [goal, goal + 13, 25, 26, 27, 28]
    x = np.array(
        [
            *[b[i] for i in indices],
            *[v[i] for i in indices],
            float(kind == "page"),
            float(kind == "open"),
            0.0,
        ],
        dtype=np.float64,
    )
    require(kind in ("open", "page") and len(linears) == 3, "wrong Effect model")
    for i, (w, bias) in enumerate(linears):
        x = w @ x + bias
        if i < 2:
            x = x / (1 + np.exp(-x))
    return x, softmax(x)


def effects(rows, images, outputs):
    weights = layers()
    views = {r["rgb"]: r["scores"] for r in images}
    counts = Counter(logit_max=0.0, probability_max=0.0)
    for a, result in zip(rows, outputs, strict=True):
        for (_, b, v), call in zip(inputs.cases(a), result["calls"], strict=True):
            logits, p = forward(
                weights,
                views[b["rgb"]],
                views[v["rgb"]],
                APPS.index(a["goal"]),
                a["kind"],
            )
            counts["calls"] += 1
            counts["logit_max"] = max(
                counts["logit_max"], float(np.abs(logits - call["logits"]).max())
            )
            counts["probability_max"] = max(
                counts["probability_max"],
                float(np.abs(p - call["probabilities"]).max()),
            )
            counts["changed_verdicts"] += int(
                ("accept", "wait", "retry")[int(logits.argmax())] != call["verdict"]
            )
            counts["changed_flags"] += int(
                np.count_nonzero(
                    (p >= 0.5) != (np.asarray(call["probabilities"]) >= 0.5)
                )
            )
    return dict(counts)


def verify(folder, batches, rows, images, outputs):
    differences, scores = compare_grids(folder, batches, images)
    return {
        "differences": differences,
        "pool": scores,
        "effect": effects(rows, images, outputs),
    }
