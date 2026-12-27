"""Private byte checks and independent FP64 evaluation. No browser is opened here."""

from base64 import b64encode
from hashlib import sha256
from struct import pack

import numpy as np

from ..duplex.device_overlap_audit import typed_equal
from ..effect_study import features, inference, numerics
from ..paired.evidence import require
from ..relay import APPS, HEIGHT, WIDTH
from ..studio.capture import decode
from . import journal, validation, vision


def read(folder, kind, key):
    file = journal.path(folder, kind, key)
    require(file.is_file() and not file.is_symlink(), "missing original file")
    data = file.read_bytes()
    require(sha256(data).hexdigest() == key, "different binary bytes")
    return data


def pixels(folder, frame):
    raw = read(folder, "rgb", frame["rgb"])
    jpeg = read(folder, "jpeg", frame["jpeg"])
    require(jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9", "incomplete JPEG")
    rgb = decode(b64encode(jpeg).decode("ascii"))
    require(
        rgb.shape == (HEIGHT, WIDTH, 3)
        and rgb.dtype == np.uint8
        and rgb.tobytes() == raw,
        "changed JPEG decoding",
    )
    return rgb


def compare_scores(expected, actual):
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    difference = np.abs(expected - actual)
    require(
        expected.shape == actual.shape
        and np.all(np.isfinite(difference))
        and np.all(difference <= 1e-5 + 1e-5 * np.abs(expected))
        and np.array_equal(expected >= 0.5, actual >= 0.5),
        "different scores or threshold flags",
    )
    return float(difference.max())


def pool(grid, frame, goal):
    require(len(grid) == 64800, "wrong grid size")
    values = np.frombuffer(grid, dtype="<f4").reshape(1, 30, 18, 30)
    require(np.all(np.isfinite(values)), "nonfinite grid")
    scores, cells = numerics.pool(values)
    error = compare_scores(frame["scores"], scores)
    require(
        typed_equal(cells.tolist(), frame["cells"])
        and typed_equal(
            validation.locate(scores.tolist(), cells.tolist(), goal),
            frame["prediction"],
        ),
        "different cells or FP64 location",
    )
    return error


def check_effect(layers, q, goal):
    call = q["effect"]
    b, v = q["B"]["scores"], q["V"]["scores"]
    require(
        features.projection(b, v, goal, "open") == features.signature(call),
        "different first-layer input",
    )
    logits, probs = numerics.forward(layers, b, v, APPS.index(goal), "open")
    logit_error = float(np.abs(logits - call["logits"]).max())
    require(
        logit_error <= 1e-4
        and ("accept", "wait", "retry")[int(logits.argmax())] == call["verdict"],
        "different FP64 Effect decision or logits",
    )
    return logit_error, compare_scores(call["probabilities"], probs)


def replay_frame(reader, rgb, goal, raw, recorded):
    view, grid, result, _ = vision.process(reader, rgb, goal, lambda: 0)
    require(
        grid == raw
        and typed_equal(result, {k: recorded[k] for k in result})
        and pack("<29f", *result["scores"]) == pack("<29f", *recorded["scores"]),
        "changed CPU Reader output",
    )
    return view


def replay_effect(judge, views, goal, recorded):
    result = vision.compare(judge, *views, goal)
    require(
        typed_equal(result, {k: recorded[k] for k in result})
        and all(
            pack(f"<{n}f", *recorded[k]) == pack(f"<{n}f", *result[k])
            for k, n in (("features", 15), ("logits", 3), ("probabilities", 3))
        ),
        "changed CPU Effect output",
    )


def verify(folder, episodes, *, replay=False):
    """Check every occurrence, including frames whose content is stored just once."""
    journal.verify(folder, episodes)
    models = inference.models() if replay else None
    layers = numerics.layers()
    names = {kind: set() for kind in journal.SUFFIX}
    counts = {
        "frames": 0,
        "scores": 0,
        "effect": 0,
        "score_max": 0.0,
        "logit_max": 0.0,
        "probability_max": 0.0,
    }
    for row in episodes:
        goal = row["spec"]["goal"]
        for q in row["requests"]:
            views = []
            for tag in ("B", "V"):
                f = q[tag]
                for kind, files in names.items():
                    files.add(journal.path(folder, kind, f[kind]).name)
                rgb = pixels(folder, f)
                grid = read(folder, "grid", f["grid"])
                counts["score_max"] = max(counts["score_max"], pool(grid, f, goal))
                counts["frames"] += 1
                counts["scores"] += 29
                if models is not None:
                    views.append(replay_frame(models[0], rgb, goal, grid, f))
            if q["effect"] is not None:
                lg, p = check_effect(layers, q, goal)
                counts["effect"] += 1
                counts["logit_max"] = max(counts["logit_max"], lg)
                counts["probability_max"] = max(counts["probability_max"], p)
                if models is not None:
                    replay_effect(models[1], views, goal, q["effect"])
    for kind, files in names.items():
        require(
            files == {p.name for p in (folder / kind).iterdir()},
            "unexpected private binary inventory",
        )
    return {**counts, "files": {k: len(v) for k, v in names.items()}}
