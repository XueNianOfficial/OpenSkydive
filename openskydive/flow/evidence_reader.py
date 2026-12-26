"""Index frozen CPU Reader predictions on in-memory Relay scenes.

Set bits 0..3 enable A..D launchers. A cleared bit removes a tile or leaves
a washed-out, disabled tile. Its namesake window can remain open on the right.
Only rendering uses the hit map. No input is dispatched.
"""

import argparse
import hashlib
import io
import json
import random
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import torch

from ..recall import load_reader, observe
from ..relay import APPS, BUTTONS, HEIGHT, WIDTH
from ..relay import OUT as RELAY
from ..relay.desk import render, sample
from . import OUT

TARGETS = "ABCD"
# Opacity in quarters. All three conditions have the same availability labels.
OPACITY = {"opaque": 4, "disabled": 2, "unseen_disabled": 1}
LAYOUT_SEED = 93641
LAYOUTS = 32
MASKS = 16
BACKDROP = np.array([246, 249, 253], dtype=np.uint16)


def layout_seeds():
    """Reject only by page-zero inventory, independently of model predictions."""
    rng = random.Random(LAYOUT_SEED)
    seeds = []
    while len(seeds) < LAYOUTS:
        seed = rng.randrange(10_000_000, 100_000_000)
        page = random.Random(seed).sample(APPS, len(APPS))[:6]
        if seed not in seeds and set(TARGETS).issubset(page):
            seeds.append(seed)
    return seeds


def overlay(rgb, hit, mask, condition):
    """Modify only unavailable tiles. The Relay tile spans both endpoints."""
    if type(mask) is not int or not 0 <= mask < MASKS or condition not in OPACITY:
        raise ValueError("invalid mask or condition")
    if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
        raise ValueError("expected a full RGB scene")
    frame = rgb.copy()
    alpha = OPACITY[condition]
    for i, key in enumerate(TARGETS):
        if mask & (1 << i):
            continue
        x, y = hit[key]
        tile = frame[y - 38 : y + 39, x - 38 : x + 39]
        if tile.shape[:2] != (77, 77):
            raise ValueError("launcher outside frame")
        tile[:] = ((4 - alpha) * tile.astype(np.uint16) + alpha * BACKDROP + 2) // 4
    return frame


def scenes(seed, window):
    scene = replace(sample(seed), page=0, flipped=False, window=window)
    rgb, hit, _ = render(scene)
    if not set(TARGETS).issubset(hit):
        raise ValueError("incomplete launcher layout")
    for mask in range(MASKS):
        for condition in OPACITY:
            yield condition, mask, overlay(rgb, hit, mask, condition)


@torch.inference_mode()
def predict(reader, rgb):
    """Relay's full-field resize, class softmax and spatial maximum."""
    scores, cells = observe(reader, rgb)
    if BUTTONS[:4] != TARGETS:
        raise ValueError("unexpected launcher vocabulary")
    return scores[:4].tolist(), cells[:4].tolist()


def diagnostics(scores, windows):
    """Offline scoring only. An open window is not a launcher."""
    a = np.asarray(scores)
    if a.shape != (len(windows), MASKS, 4) or not np.isfinite(a).all():
        raise ValueError("invalid score bank")
    if np.any((a < 0) | (a > 1)):
        raise ValueError("scores outside probability range")
    expected = (np.arange(MASKS)[:, None] & (1 << np.arange(4))) != 0
    expected = np.broadcast_to(expected, a.shape)
    positive = a >= 0.5
    same = np.array([[w == k for k in TARGETS] for w in windows])[:, None, :]
    fp = positive & ~expected
    return {
        "threshold": 0.5,
        "frames": len(windows) * MASKS,
        "exact_masks": int((positive == expected).all(-1).sum()),
        "available": int(expected.sum()),
        "unavailable": int((~expected).sum()),
        "false_positive": int(fp.sum()),
        "false_negative": int((expected & ~positive).sum()),
        "same_window_unavailable": int((same & ~expected).sum()),
        "same_window_false_positive": int((same & fp).sum()),
    }


def build(path):
    """Use one checkpoint and one RGB frame per inference."""
    seeds = layout_seeds()
    windows = [TARGETS[i % 4] for i in range(len(seeds))]
    raw = Path(path).read_bytes()
    reader = load_reader(io.BytesIO(raw))
    banks = {key: {"scores": [], "cells": []} for key in OPACITY}
    fingerprints = {key: hashlib.sha256() for key in OPACITY}
    timings = {key: [] for key in OPACITY}
    for i, (seed, window) in enumerate(zip(seeds, windows, strict=True)):
        for bank in banks.values():
            bank["scores"].append([])
            bank["cells"].append([])
        for key, mask, rgb in scenes(seed, window):
            bank = banks[key]
            if mask != len(bank["scores"][-1]):
                raise ValueError("out-of-order scene")
            fingerprints[key].update(rgb)
            if i == 0 and mask == 0:
                predict(reader, rgb)
            start = perf_counter_ns()
            scores, cells = predict(reader, rgb)
            timings[key].append((perf_counter_ns() - start) / 1e6)
            bank["scores"][-1].append(scores)
            bank["cells"][-1].append(cells)
    for key, bank in banks.items():
        bank["rgb_sha256"] = fingerprints[key].hexdigest()
        bank["diagnostics"] = diagnostics(bank["scores"], windows)
        bank["predict_ms_p50_p95"] = np.percentile(timings[key], [50, 95]).tolist()
    return {
        "format": "openskydive.flow.reader_bank.v1",
        "targets": TARGETS,
        "mask_semantics": "Set bit i enables launcher targets[i], A is bit 0.",
        "disabled_overlay_opacity": {k: v / 4 for k, v in OPACITY.items()},
        "layout_seed": LAYOUT_SEED,
        "seeds": seeds,
        "windows": windows,
        "reader_sha256": hashlib.sha256(raw).hexdigest(),
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "timing": "CPU batch 1, resize through score/cell lists, one warmup per condition.",
        "banks": banks,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, default=RELAY / "observer.pt")
    parser.add_argument("--output", type=Path, default=OUT / "reader_bank.json")
    args = parser.parse_args(argv)
    if args.reader.resolve() == args.output.resolve():
        parser.error("choose an output separate from the checkpoint")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    report = build(args.reader)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf8",
    )
    for key, bank in report["banks"].items():
        print(key, bank["diagnostics"], bank["predict_ms_p50_p95"])


if __name__ == "__main__":
    main()
