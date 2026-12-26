"""Sparse reference equivalence and held-out launcher layouts on synthetic RGB."""

import argparse
import io
import random
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import cv2
import torch

from . import activation as act
from . import evidence_reader as reader
from . import probe_motion as motion
from . import probe_rgb as sensor
from . import sparse_anchor as anchor

ARCHIVE = sensor.ev.DATA / "band_replay.json.gz"
PIN = "8df4228d93c491fb73dbd6cba108da64ceea5a335c879055acde67398b6addbd"
SHIFTS = ((0, 0), (21, -17), (-13, -14), (43, 23), (-41, -24))
SIDES = ("left", "right")
LAYOUTS = 32


def seeds():
    """First 32 qualifying inventories, before any rendering or observation."""
    result = []
    seed = 110000000
    while len(result) < LAYOUTS:
        apps = random.Random(seed).sample(reader.APPS, len(reader.APPS))
        if set(reader.TARGETS).issubset(apps[:6]):
            result.append(seed)
        seed += 1
    return result


def render(seed, window, flipped):
    return reader.render(
        replace(reader.sample(seed), page=0, window=window, flipped=flipped)
    )[:2]


def current(pre, hit, mask, flipped):
    """Both orientations receive the same lighting on the launcher half."""
    frame = reader.overlay(pre, hit, mask, "unseen_disabled")
    mid = sensor.WIDTH // 2
    region = slice(mid, None) if flipped else slice(None, mid)
    frame[:, region] = cv2.LUT(frame[:, region], sensor.reconfirm_bank.LUT)
    return frame


def verify_history(record, models, fingerprint, history):
    """Recompute the previous paired arm, including failures and both spans."""
    if history["seeds"] != list(models) or history["arms"][-1] != "paired":
        raise ValueError("different baseline heads")
    traces = {k: iter(v) for k, v in history["traces"].items()}
    checked = Counter()
    digest = sha256()
    for i, layout in enumerate(zip(record["seeds"], record["windows"], strict=True)):
        cells = record["banks"]["opaque"]["cells"][i][-1]
        memory = anchor.encode(render(*layout, False)[0], cells)
        heads = [m[0][i // 16] for m in models.values()]
        for style, mask, frame in sensor.reconfirm_bank.frames(*layout):
            if style != "local":
                continue
            digest.update(frame)
            for name, shift in history["shifts"].items():
                if name == "lost" and mask != 0:
                    continue
                rgb = motion.translate(frame, shift)
                for j in range(4):
                    offset, bits, spans = anchor.predict(memory, j, rgb, heads)
                    ri, rm, rj, old_offset, old_bits, old_spans = next(traces[name])
                    expected = None if old_bits is None else old_bits[-1]
                    prior = None if old_spans is None else [old_spans[1], old_spans[-1]]
                    if (
                        (i, mask, j) != (ri, rm, rj)
                        or act.encode(offset) != act.encode(old_offset)
                        or bits != expected
                        or spans != prior
                    ):
                        raise ValueError(f"history mismatch at {name} {i} {mask} {j}")
                    checked["abstain" if offset is None else "returned"] += 1
    if digest.hexdigest() != fingerprint or any(
        next(t, None) is not None for t in traces.values()
    ):
        raise ValueError("incomplete or different history")
    if checked != {"returned": 24576, "abstain": 2176}:
        raise ValueError("unexpected history coverage")
    return dict(checked)


def load_reader(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("different frozen Reader")
    return reader.load_reader(io.BytesIO(raw))


def initial(layouts, net, saved):
    """Detect both sides independently, once per all-visible pre-roll."""
    entries = []
    for i, seed in enumerate(layouts):
        window = reader.TARGETS[i % 4]
        cells = {}
        for flipped, side in enumerate(SIDES):
            pre, _ = render(seed, window, bool(flipped))
            if net is not None:
                _, detected = reader.predict(net, pre)
            else:
                detected = saved[i]["cells"][side]
            if len(detected) != 4 or any(
                type(c) is not int or not 0 <= c < sensor.bank.CELL_COUNT
                for c in detected
            ):
                raise ValueError("invalid initial cells")
            cells[side] = detected
        entries.append({"seed": seed, "window": window, "cells": cells})
    if saved is not None and entries != saved:
        raise ValueError("different pre-roll predictions")
    return entries


def evaluate(entries, models):
    heads = {
        f"{seed}/{i}": head
        for seed, (pair, _) in models.items()
        for i, head in enumerate(pair)
    }
    totals = {
        key: {side: [Counter() for _ in SHIFTS] for side in SIDES} for key in heads
    }
    stale = {key: {side: Counter() for side in SIDES} for key in heads}
    digest = sha256()
    traces = []
    for i, entry in enumerate(entries):
        seed, window, cells = entry["seed"], entry["window"], entry["cells"]
        frames = [render(seed, window, bool(f)) for f in range(2)]
        memories = [
            anchor.encode(frames[f][0], cells[side]) for f, side in enumerate(SIDES)
        ]
        for f, side in enumerate(SIDES):
            pre, hit = frames[f]
            digest.update(pre)
            for mask in range(16):
                frame = current(pre, hit, mask, bool(f))
                digest.update(frame)
                for idx, shift in enumerate(SHIFTS):
                    rgb = motion.translate(frame, shift)
                    for j in range(4):
                        # No geometry or simulator state enters the packed predictor.
                        observation = anchor.predict(
                            memories[f], j, rgb, heads.values()
                        )
                        old = (
                            anchor.predict(memories[1 - f], j, rgb, heads.values())
                            if idx == 0
                            else None
                        )
                        traces.append([i, f, mask, idx, j, observation, old])
                        offset, bits, _ = observation
                        point = sensor.center(cells[side][j])
                        truth = bool(mask & (1 << j))
                        target = hit[reader.TARGETS[j]]
                        for k, key in enumerate(heads):
                            motion.score(
                                totals[key][side][idx],
                                offset,
                                None if bits is None else bits[k],
                                shift,
                                point,
                                target,
                                truth,
                                False,
                            )
                            if old is not None:
                                motion.score(
                                    stale[key][side],
                                    old[0],
                                    None if old[1] is None else old[1][k],
                                    None,
                                    None,
                                    None,
                                    None,
                                    True,
                                )
    return {
        "heads": list(heads),
        "rgb": digest.hexdigest(),
        "traces": traces,
        "totals": totals,
        "stale": stale,
        "gate": gate(totals, stale),
    }


def gate(totals, stale):
    if len(totals) != 6 or totals.keys() != stale.keys():
        raise ValueError("incomplete heads")
    decisions = {}
    for key, groups in totals.items():
        if set(groups) != set(SIDES) or stale[key].keys() != groups.keys():
            raise ValueError("incomplete sides")
        decisions[key] = {}
        for side, rows in groups.items():
            old = Counter(stale[key][side])
            folded = sum((Counter(row) for row in rows), Counter())
            n = LAYOUTS * 16 * 4
            if (
                len(rows) != len(SHIFTS)
                or any(row["total"] != n for row in rows)
                or old["total"] != n
                or folded["returned"] + folded["abstain"] != n * len(rows)
                or old["returned"] + old["abstain"] != n
            ):
                raise ValueError("incomplete coverage")
            decisions[key][side] = {
                "joint": 100 * folded["joint"] >= 99 * folded["total"],
                "safe": folded["unsafe"] == 0,
                "stale": old["enabled"] == 0,
            }
    return decisions


@torch.inference_mode()
def measure(record, models, fingerprint, previous, path, saved):
    layouts = seeds()
    if set(layouts) & set(record["seeds"]):
        raise ValueError("training layout reused")
    header = {
        "schema": 1,
        "parent": PIN,
        "reader": record["reader_sha256"],
        "bytes": anchor.SIZE,
        "shifts": SHIFTS,
    }
    net = load_reader(path, header["reader"]) if path is not None else None
    if net is None and saved is None:
        raise ValueError("new evaluation requires the actual Reader")
    entries = initial(layouts, net, saved["entries"] if saved is not None else None)
    history = verify_history(record, models, fingerprint, previous)
    report = {
        **header,
        "history": history,
        "entries": entries,
        **evaluate(entries, models),
    }
    if saved is not None and act.encode(saved) != act.encode(report):
        raise ValueError("sparse replay mismatch")
    return report


def run(path, saved=None):
    if sha256(ARCHIVE.read_bytes()).hexdigest() != PIN:
        raise ValueError("different predecessor")
    record, models, _, _, fingerprint = sensor.prepare()
    return measure(record, models, fingerprint, act.load(ARCHIVE), path, saved)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    target = cli.add_mutually_exclusive_group(required=True)
    target.add_argument("--verify", type=Path)
    target.add_argument("--output", type=Path)
    cli.add_argument("--reader", type=Path)
    args = cli.parse_args()
    if args.output and args.reader is None:
        cli.error("--output requires --reader")
    result = run(args.reader, act.load(args.verify) if args.verify else None)
    if args.output:
        act.save(args.output, result)
    print(result["history"], result["bytes"])
    for k in result["heads"]:
        for side in SIDES:
            print(
                k,
                side,
                dict(sum(result["totals"][k][side], Counter())),
                dict(result["stale"][k][side]),
                result["gate"][k][side],
            )


if __name__ == "__main__":
    main()
