"""Paired photometric and opacity challenges for a frozen CPU Relay Reader.

Only the renderer sees the availability masks. The Reader receives full RGB
frames. No screenshot or local feature cache is written to disk.
"""

import argparse
import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import torch

from . import OUT, affordance_bank, affordance_shift
from . import evidence_reader as reader

BASE = affordance_shift.BASE
STYLES = ("global", "local", "light")
OPACITY = {"global": 0.25, "local": 0.25, "light": 0.125}
TRANSFORMS = {
    "global": "round(0.79 * rgb + 33) on the entire 25% overlay frame",
    "local": "round(0.79 * rgb + 33) on the left half of the 25% overlay frame",
    "light": "12.5% disabled overlay, round half up, no translation",
}
LUT = np.rint(0.79 * np.arange(256) + 33).astype(np.uint8)


def frames(seed, window, reference=None):
    """Yield (style, mask, full RGB) in mask-major order on one fixed scene."""
    scene = replace(reader.sample(seed), page=0, flipped=False, window=window)
    rgb, hit, _ = reader.render(scene)
    for mask in range(reader.MASKS):
        base = reader.overlay(rgb, hit, mask, "unseen_disabled")
        if reference is not None:
            reference.update(base)
        transformed = cv2.LUT(base, LUT)
        half = reader.WIDTH // 2
        base[:, :half] = transformed[:, :half]
        yield "global", mask, transformed
        yield "local", mask, base
        # Outside the unavailable tiles, the two images are byte-identical.
        opaque = reader.overlay(rgb, hit, mask, "opaque")
        light = (7 * rgb.astype(np.uint16) + opaque + 4) // 8
        yield "light", mask, light.astype(np.uint8)


def load(path):
    """Reconstruct crops at each condition's own cells and verify RGB hashes."""
    record = json.loads(Path(path).read_bytes())
    affordance_shift.check_layout(record)
    if (
        record["disabled_overlay_opacity"] != OPACITY
        or record["transforms"] != TRANSFORMS
    ):
        raise ValueError("unexpected reconfirmation parameters")
    return affordance_bank.replay(record, STYLES, frames)


def build(reader_path, bank_path=BASE):
    baseline = Path(bank_path).read_bytes()
    source = json.loads(baseline)
    affordance_shift.check_layout(source)
    weights = Path(reader_path).read_bytes()
    if hashlib.sha256(weights).hexdigest() != source["reader_sha256"]:
        raise ValueError("different Reader checkpoint")
    net = reader.load_reader(io.BytesIO(weights))
    prior = source["banks"]["unseen_disabled"]
    reference = hashlib.sha256()
    shape = (reader.LAYOUTS, reader.MASKS, 4)
    scores = {k: np.empty(shape, dtype=np.float32) for k in STYLES}
    cells = {k: np.empty(shape, dtype=np.int64) for k in STYLES}
    hashes = {k: hashlib.sha256() for k in STYLES}
    timings = {k: [] for k in STYLES}
    order = [(key, n) for n in range(reader.MASKS) for key in STYLES]
    for i, pair in enumerate(zip(source["seeds"], source["windows"], strict=True)):
        rendered = frames(*pair, reference=reference)
        for expected, (key, n, rgb) in zip(order, rendered, strict=True):
            if expected != (key, n):
                raise ValueError("unexpected rendering order")
            hashes[key].update(rgb)
            if i == n == 0:
                reader.predict(net, rgb)
            start = perf_counter_ns()
            values, locations = reader.predict(net, rgb)
            timings[key].append((perf_counter_ns() - start) / 1e6)
            scores[key][i, n] = values
            cells[key][i, n] = locations
    if reference.hexdigest() != prior["rgb_sha256"]:
        raise ValueError("original 25% overlay RGB digest mismatch")
    banks = {}
    for key in STYLES:
        banks[key] = {
            "scores": scores[key].tolist(),
            "cells": cells[key].tolist(),
            "rgb_sha256": hashes[key].hexdigest(),
            "predict_ms_p50_p95": np.percentile(timings[key], [50, 95]).tolist(),
            "diagnostics": reader.diagnostics(scores[key], source["windows"]),
            "changed_cells_vs_25pct": int(
                np.count_nonzero(cells[key] != prior["cells"])
            ),
        }
    identity = (
        "format",
        "targets",
        "mask_semantics",
        "layout_seed",
        "seeds",
        "windows",
        "reader_sha256",
    )
    normalized = baseline.replace(b"\r\n", b"\n")
    return {
        **{k: source[k] for k in identity},
        "source_bank_sha256": hashlib.sha256(normalized).hexdigest(),
        "disabled_overlay_opacity": OPACITY.copy(),
        "transforms": TRANSFORMS.copy(),
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "timing": "CPU batch 1, resize through score/cell lists, one warmup per condition.",
        "banks": banks,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, default=reader.RELAY / "observer.pt")
    parser.add_argument("--bank", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=OUT / "reconfirm_bank.json")
    args = parser.parse_args(argv)
    if args.output.resolve() in (args.reader.resolve(), args.bank.resolve()):
        parser.error("output would overwrite an input")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    report = build(args.reader, args.bank)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf8",
    )
    for key, bank in report["banks"].items():
        print(key, bank["diagnostics"], bank["predict_ms_p50_p95"])


if __name__ == "__main__":
    main()
