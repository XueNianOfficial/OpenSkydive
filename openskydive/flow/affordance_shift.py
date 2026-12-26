"""Two held-out appearance shifts on the frozen Relay evaluation layouts.

Only full RGB goes into the Reader. Export prediction metadata, never images.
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

from . import OUT
from . import affordance_bank as local
from . import evidence_reader as reader

BASE = Path(__file__).resolve().parents[2] / "research" / "flow" / "reader_bank.json"
OPACITY = {"drift": 0.25, "faint": 0.125}
LUT = np.rint(0.88 * np.arange(256) + 24).astype(np.uint8)


def faint(rgb, hit, mask):
    """Round the 1/8 overlay half-up, then shift every pixel right 5 and down 3."""
    frame = rgb.copy()
    for i, key in enumerate(reader.TARGETS):
        if mask & (1 << i):
            continue
        x, y = hit[key]
        tile = frame[y - 38 : y + 39, x - 38 : x + 39]
        if tile.shape != (77, 77, 3):
            raise ValueError("launcher outside frame")
        tile[:] = (7 * tile.astype(np.uint16) + reader.BACKDROP + 4) // 8
    return cv2.copyMakeBorder(frame[:-3, :-5], 3, 0, 5, 0, cv2.BORDER_REPLICATE)


def scenes(seed, window, reference=None):
    scene = replace(reader.sample(seed), page=0, flipped=False, window=window)
    rgb, hit, _ = reader.render(scene)
    for mask in range(reader.MASKS):
        original = reader.overlay(rgb, hit, mask, "unseen_disabled")
        if reference is not None:
            reference.update(original)
        yield "drift", mask, cv2.LUT(original, LUT)
        yield "faint", mask, faint(rgb, hit, mask)


def check_layout(record):
    if (
        record["format"] != "openskydive.flow.reader_bank.v1"
        or record["targets"] != reader.TARGETS
        or record["layout_seed"] != reader.LAYOUT_SEED
        or record["seeds"] != reader.layout_seeds()
        or record["windows"] != list(reader.TARGETS) * (reader.LAYOUTS // 4)
    ):
        raise ValueError("layout differs from frozen Reader study")


def load(path):
    """Re-render, recrop at the new predicted cells and verify both RGB digests."""
    record = json.loads(Path(path).read_bytes())
    check_layout(record)
    if record["disabled_overlay_opacity"] != OPACITY:
        raise ValueError("unexpected shift parameters")
    return local.replay(record, OPACITY, scenes)


def build(reader_path, bank_path=BASE):
    baseline = Path(bank_path).read_bytes()
    original = json.loads(baseline)
    check_layout(original)
    raw = Path(reader_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != original["reader_sha256"]:
        raise ValueError("different Reader checkpoint")
    net = reader.load_reader(io.BytesIO(raw))
    banks = {key: {"scores": [], "cells": []} for key in OPACITY}
    fingerprints = {key: hashlib.sha256() for key in OPACITY}
    timings = {key: [] for key in OPACITY}
    reference = hashlib.sha256()
    seeds, windows = original["seeds"], original["windows"]
    for i, (seed, window) in enumerate(zip(seeds, windows, strict=True)):
        for bank in banks.values():
            bank["scores"].append([])
            bank["cells"].append([])
        for key, mask, rgb in scenes(seed, window, reference):
            bank = banks[key]
            if mask != len(bank["scores"][-1]):
                raise ValueError("unexpected frame order")
            fingerprints[key].update(rgb)
            if i == 0 and mask == 0:
                reader.predict(net, rgb)
            start = perf_counter_ns()
            scores, cells = reader.predict(net, rgb)
            timings[key].append((perf_counter_ns() - start) / 1e6)
            bank["scores"][-1].append(scores)
            bank["cells"][-1].append(cells)
    if reference.hexdigest() != original["banks"]["unseen_disabled"]["rgb_sha256"]:
        raise ValueError("original 25% overlay RGB digest mismatch")
    for key, bank in banks.items():
        bank["rgb_sha256"] = fingerprints[key].hexdigest()
        bank["diagnostics"] = reader.diagnostics(bank["scores"], windows)
        bank["predict_ms_p50_p95"] = np.percentile(timings[key], [50, 95]).tolist()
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
        **{k: original[k] for k in identity},
        "source_bank_sha256": hashlib.sha256(normalized).hexdigest(),
        "disabled_overlay_opacity": OPACITY.copy(),
        "transforms": {
            "drift": "round(0.88 * rgb + 24) after 25% disabled overlay",
            "faint": "12.5% disabled overlay, then shift (+5,+3), replicate edges",
        },
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "timing": "CPU batch 1, resize through score/cell lists, one warmup per condition.",
        "banks": banks,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, default=reader.RELAY / "observer.pt")
    parser.add_argument("--bank", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=OUT / "shift.json")
    args = parser.parse_args(argv)
    if args.output.resolve() in (args.reader.resolve(), args.bank.resolve()):
        parser.error("output would overwrite an input")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    result = build(args.reader, args.bank)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf8",
    )
    for key, bank in result["banks"].items():
        print(key, bank["diagnostics"], bank["predict_ms_p50_p95"])


if __name__ == "__main__":
    main()
