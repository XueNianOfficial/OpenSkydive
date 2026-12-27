"""Bind offline calls to the complete, previously scored reader-page archive."""

from collections import Counter, defaultdict
from hashlib import sha256
from re import fullmatch

import cv2
import numpy as np

from ..page_study import archive as page
from ..page_study import reference
from ..paired.evidence import digest, require, run_path
from ..relay import HEIGHT, OUT, WIDTH
from . import boundary

NAME = "effect01"
FORMAT = "openskydive.effect_boundary.v1"
RAW = "8ab7abd53565174033b478ae4c2422c1576959c2ffe452b0ffc9788ae4dd9cd7"
REPORT = "e0e98c745bc10968f9b517bfa8fa7bac4a1f99740b8be029cc6ba9b397067490"
SOURCE = "7f50eb9832deb067872645bfc5d7372cb3ab0be2"
WEIGHT = "21bd8fc18b235bebf09edc70d2e63f7548423c772d7d16a0e6fbaa5d78a853e1"
CHECKPOINT = OUT / "observer.pt"
CONTROLS = ("BB", "VV", "VB")


def pixels(name, key):
    require(
        name in page.plan.DESIGN and fullmatch(r"[a-f0-9]{64}", key),
        "unexpected RGB identity",
    )
    file = run_path(name) / "images" / f"{key}.png"
    bgr = cv2.imread(str(file), cv2.IMREAD_COLOR)
    require(bgr is not None and bgr.shape == (HEIGHT, WIDTH, 3), "missing full frame")
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    require(rgb.dtype == np.uint8 and sha256(rgb).hexdigest() == key, "wrong RGB bytes")
    return rgb


def gallery(rows):
    """Include both the pictured RGB and any different source behind a cache hit."""
    needs = defaultdict(set)
    for a in rows:
        for f in (a["before"], a["verified"], *a["images"]):
            needs[f["rgb"]].add(a["batch"])
            o = f["view"]
            if o is not None:
                needs[o["source_rgb"]].add(a["batch"])
    return {k: sorted(v) for k, v in sorted(needs.items())}


def forwards(batches, requested):
    """All original uncached calls on any referenced RGB, independent of its role."""
    for name, (meta, sessions, _) in batches.items():
        for r in sessions:
            keys = meta["postflight"]["grid_index"][r["run"]]
            for o, key in zip(reference.predictions(r), keys, strict=True):
                rgb = reference.rgb_key(r, o["seq"])
                if rgb in requested:
                    yield name, rgb, key, o


def cases(a):
    """Retain separate BV and BX calls when they legitimately share a frame."""
    b, v = a["before"], a["verified"]
    yield "BV", b, v
    for x in a["images"]:
        yield "BX", b, x
    yield "BB", b, b
    yield "VV", v, v
    yield "VB", v, b


def identity(a):
    return [a["batch"], a["key"][2], a["action"]]


def combination(a, before, after):
    """RGB-based identity; the classifier's actual input is counted separately."""
    return (before["rgb"], after["rgb"], a["goal"], a["kind"])


def bind(*, git=False):
    require(page.RAW_SHA == RAW and page.REPORT_SHA == REPORT, "wrong page input")
    batches, result = page.study(git=git)
    require(
        all(result["model_checks"][arm]["equivalent"] for arm in page.plan.ARMS),
        "historical model mismatch",
    )
    rows = boundary.actions(batches)
    require(
        len({tuple(identity(a)) for a in rows}) == len(rows),
        "duplicate historical action",
    )
    for arm in page.plan.ARMS:
        counts = Counter(a["kind"] for a in rows if a["arm"] == arm)
        require(counts == {"page": 164, "open": 528}, "incomplete arm")
    return batches, rows


def originals(batches, rows):
    """Read only. Every referenced local copy must match the public digest."""
    require(digest(CHECKPOINT) == WEIGHT, "different observer checkpoint")
    keys = gallery(rows)
    for k, names in keys.items():
        for name in names:
            pixels(name, k)
    grids = {(name, key) for name, _, key, _ in forwards(batches, keys)}
    for name, key in sorted(grids):
        reference.original_grid(run_path(name), key)
    return {
        "distinct_rgb": len(keys),
        "rgb_files": sum(map(len, keys.values())),
        "grid_files": len(grids),
    }
