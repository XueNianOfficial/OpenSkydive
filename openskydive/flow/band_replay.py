"""Paired ablations for sparse contrast samples when a detected target moves."""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import activation as act
from . import band_grid as band
from . import evidence_reader as reader
from . import probe_locator as locator
from . import probe_motion as motion
from . import probe_rgb as sensor

ARCHIVE = sensor.ev.DATA / "probe_motion.json.gz"
PIN = "f211eb3726bb1bf848fe91045b86cd28bcc5e2356d0f4ebf00f8bfd3b536147f"
EXTRA = (
    (-41, -24),
    (29, 17),
    (-13, -14),
    (37, 27),
    (-35, -20),
    (11, 13),
    (-19, -10),
    (43, 23),
)
ADDED = {f"move_{i}": pair for i, pair in enumerate(EXTRA)}
ARMS = (*band.MODES, "paired")


def spread(rgb, ys, xs):
    return np.float32(sensor.scale._range(band.gather(rgb, ys, xs)))


def ranges(rgb, pre, cell, offset, original):
    """Only the last arm changes the pre-roll span as well as the current one."""
    present = np.zeros((len(ARMS), 2), dtype=np.float32)
    previous = np.broadcast_to(original, present.shape).copy()
    cache = {}
    for i, mode in enumerate(band.MODES):
        ys, xs = band.grid(cell, offset, mode)
        key = ys[0], ys[-1], xs[0], xs[-1]
        if key not in cache:
            cache[key] = spread(rgb, ys, xs)
        present[i, 1] = cache[key]
        if mode == "overlap":
            dx, dy = offset
            previous[-1, 1] = spread(pre, ys - dy, xs - dx)
            present[-1, 1] = present[i, 1]
    return previous, present


def predict(anchor, cell, pre, rgb, reference, heads):
    """All arms share one observed offset, one patch and the same frozen heads."""
    offset = locator.locate(anchor, rgb)
    if offset is None:
        return None, None, None
    point = motion.add(sensor.center(cell), offset)
    patch, screen = sensor.sample_at(rgb, *point)
    prior, now = ranges(rgb, pre, cell, offset, reference[1])
    if now[0, 1] != screen:
        raise ValueError("screen span changed")
    shape = (len(ARMS), 12)
    x = sensor.reconfirm.features(
        np.broadcast_to(reference[0], shape),
        np.broadcast_to(sensor.am.contrast(patch), shape),
        prior,
        now,
        "band",
    )
    inputs = torch.from_numpy(x)
    bits = torch.cat([head(inputs) >= 0 for head in heads], dim=1).tolist()
    spans = [float(prior[0, 1]), float(prior[-1, 1]), *now[:, 1].tolist()]
    return offset, bits, spans


def aggregate(groups):
    totals = {arm: Counter() for arm in ARMS}
    for name in ADDED:
        arms = groups[name]
        if arms.keys() != totals.keys():
            raise ValueError("arm mismatch")
        for key, row in arms.items():
            totals[key].update(row)
    return totals


def gate(groups):
    rows = aggregate(groups)
    baseline, main = rows["screen"], rows["paired"]
    if baseline["total"] != main["total"] or main["total"] != 2048 * len(ADDED):
        raise ValueError("incomplete comparison")
    still = groups["stationary"]
    return {
        "joint": 100 * main["joint"] >= 99 * main["total"],
        "improved": main["joint"] > baseline["joint"],
        "no_extra_unsafe": main["unsafe"] <= baseline["unsafe"],
        "stationary": still["paired"].get("joint", 0)
        >= still["screen"].get("joint", 0),
        "negatives": all(
            groups[n]["paired"].get("enabled", 0) == 0 for n in motion.NEGATIVE
        ),
    }


def audit_original(trace, i, mask, j, result):
    # No archived offset is substituted into predict().
    offset, bits, _ = result
    first = None if bits is None else bits[0]
    old = next(trace)
    if old[:3] != [i, mask, j] or act.encode(old[3]["image"]) != act.encode(
        [offset, first]
    ):
        raise ValueError("original image decision changed")


def score(rows, result, shift, cell, hit, truth, negative):
    """The known shift, hit map and labels are restricted to offline scoring."""
    offset, bits, _ = result
    point = sensor.center(cell)
    valid = (
        not negative
        and offset is not None
        and motion.distance(offset, shift) <= 4
        and motion.distance(motion.add(point, offset), motion.add(hit, shift)) <= 36
    )
    for index, arms in enumerate(rows):
        for k, name in enumerate(ARMS):
            row = arms[name]
            enabled = None if bits is None else bits[k][index]
            motion.score(row, offset, enabled, shift, point, hit, truth, negative)
            if valid and bits[0][index] != enabled:
                row["rescued" if enabled == truth else "lost"] += 1


@torch.inference_mode()
def measure(record, models, reference, before, fingerprint, original):
    seeds = list(models)
    if seeds != original["seeds"]:
        raise ValueError("seed mismatch")
    shifts = {**motion.SHIFTS, **ADDED}
    history = {name: iter(trace) for name, trace in original["traces"].items()}
    groups = {name: [{a: Counter() for a in ARMS} for _ in seeds] for name in shifts}
    traces = {name: [] for name in shifts}
    digest = sha256()
    for i, layout in enumerate(zip(record["seeds"], record["windows"], strict=True)):
        seed, window = layout
        pre, hit, _ = reader.render(
            replace(reader.sample(seed), page=0, flipped=False, window=window)
        )
        cells = record["banks"]["opaque"]["cells"][i][-1]
        anchors = [locator.prepare(pre, cell) for cell in cells]
        heads = [models[s][0][i // 16] for s in seeds]
        for style, mask, frame in sensor.reconfirm_bank.frames(*layout):
            if style != "local":
                continue
            digest.update(frame)
            for name, shift in shifts.items():
                if name == "lost" and mask != 0:
                    continue
                rgb = motion.translate(frame, shift)
                for j, cell in enumerate(cells):
                    ref = reference[i, j], before[i, j]
                    result = predict(anchors[j], cell, pre, rgb, ref, heads)
                    if name in motion.SHIFTS:
                        audit_original(history[name], i, mask, j, result)
                    traces[name].append([i, mask, j, *result])
                    score(
                        groups[name],
                        result,
                        shift,
                        cell,
                        hit[reader.TARGETS[j]],
                        bool(mask & (1 << j)),
                        name in motion.NEGATIVE,
                    )
    if digest.hexdigest() != fingerprint or any(
        next(rows, None) is not None for rows in history.values()
    ):
        raise ValueError("scene coverage changed")
    for key, trace in traces.items():
        if len(trace) != (128 if key == "lost" else 2048):
            raise ValueError("missing observations")
    runs = {}
    for i, seed in enumerate(seeds):
        rows = {key: group[i] for key, group in groups.items()}
        totals = aggregate(rows)
        for row in totals.values():
            if row["joint"] != totals["screen"]["joint"] + row["rescued"] - row["lost"]:
                raise ValueError("unpaired comparison")
        runs[str(seed)] = {"groups": rows, "gate": gate(rows)}
    return {
        "schema": 1,
        "parent": PIN,
        "arms": ARMS,
        "seeds": seeds,
        "shifts": shifts,
        "runs": runs,
        "traces": traces,
    }


def run():
    if sha256(ARCHIVE.read_bytes()).hexdigest() != PIN:
        raise ValueError("different motion archive")
    return measure(*sensor.prepare(), act.load(ARCHIVE))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    target = cli.add_mutually_exclusive_group(required=True)
    target.add_argument("--verify", type=Path)
    target.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = run()
    if args.verify:
        if act.encode(act.load(args.verify)) != act.encode(result):
            raise ValueError("band replay mismatch")
    else:
        act.save(args.output, result)
    for seed, trial in result["runs"].items():
        print(seed, trial["gate"])
        for key, row in aggregate(trial["groups"]).items():
            print(
                key,
                *(row[k] for k in ("joint", "unsafe", "rescued", "lost", "abstain")),
            )


if __name__ == "__main__":
    main()
