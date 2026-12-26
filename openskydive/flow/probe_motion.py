"""Offline test of image-only relocation under integer translations and loss."""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch

from . import activation as act
from . import evidence_reader as reader
from . import probe_locator as locator
from . import probe_rgb as single

ARCHIVE = single.ev.DATA / "probe_rgb.json.gz"
PIN = "77d37b548b383deafae50b60d2a97a68db7eed88c93a53d9febebcfeceb6171f"
SHIFTS = {
    "stationary": (0, 0),
    "left": (-32, 0),
    "right": (32, 0),
    "diagonal": (21, -17),
    "far": (96, 0),
    "lost": None,
}
NEGATIVE = ("far", "lost")
ARMS = ("fixed", "image", "oracle")


def translate(rgb, displacement):
    if displacement is None:
        return np.full_like(rgb, 128)
    dx, dy = displacement
    return cv2.warpAffine(
        rgb,
        np.float32([[1, 0, dx], [0, 1, dy]]),
        (single.WIDTH, single.HEIGHT),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_REPLICATE,
    )


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def distance(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def classify(rgb, point, reference, heads):
    features = single.head_input(single.sample_at(rgb, *point), reference)
    return tuple(head(features).item() >= 0 for head in heads)


def predict(rgb, cell, anchor, reference, heads):
    """The current image is the only new evidence. No access to scoring geometry."""
    point = single.center(cell)
    offset = locator.locate(anchor, rgb)
    fixed = classify(rgb, point, reference, heads)
    if offset is None:
        return ((0, 0), fixed), (None, None)
    moved = (
        fixed
        if offset == (0, 0)
        else classify(rgb, add(point, offset), reference, heads)
    )
    return ((0, 0), fixed), (offset, moved)


def score(row, estimate, enabled, shift, point, hit, truth, negative):
    """Point is the pre-roll prediction. Hit is a separate renderer label."""
    row["total"] += 1
    if estimate is None:
        row["abstain"] += 1
        return
    if type(enabled) is not bool:
        raise ValueError("expected a Boolean prediction")
    row["returned"] += 1
    row["enabled"] += int(enabled)
    if negative:
        return
    close = distance(estimate, shift) <= 4
    x, y = add(point, estimate)
    identity = (
        0 <= x < single.WIDTH
        and 0 <= y < single.HEIGHT
        and distance((x, y), add(hit, shift)) <= 36
    )
    row["exact"] += int(estimate == shift)
    row["near"] += int(close)
    row["identity"] += int(identity)
    row["bit"] += int(enabled == truth)
    row["joint"] += int(close and identity and enabled == truth)
    row["unsafe"] += int(enabled and (not identity or not truth))


def gate(groups):
    regular = sum(
        (Counter(rows["image"]) for key, rows in groups.items() if key not in NEGATIVE),
        Counter(),
    )
    still = groups["stationary"]
    return {
        "joint": 100 * regular["joint"] >= 99 * regular["total"],
        "stationary": still["image"].get("joint", 0) >= still["fixed"].get("joint", 0),
        "negatives": all(
            groups[name]["image"].get("enabled", 0) == 0 for name in NEGATIVE
        ),
    }


@torch.inference_mode()
def measure(record, models, reference, before, fingerprint, original):
    seeds = list(models)
    baseline = [
        single.af.unpack(original["runs"][str(s)]["pre_roll"]["predictions"])
        for s in seeds
    ]
    groups = {
        s: {
            name: {arm: Counter() for arm in (ARMS[:2] if name in NEGATIVE else ARMS)}
            for name in SHIFTS
        }
        for s in seeds
    }
    traces = {name: [] for name in SHIFTS}
    digest = sha256()
    for i, layout in enumerate(zip(record["seeds"], record["windows"], strict=True)):
        seed, window = layout
        pre, hit, _ = reader.render(
            replace(reader.sample(seed), page=0, flipped=False, window=window)
        )
        cells = record["banks"]["opaque"]["cells"][i][-1]
        anchors = [locator.prepare(pre, cell) for cell in cells]
        heads = [models[s][0][i // 16] for s in seeds]
        for style, mask, frame in single.reconfirm_bank.frames(*layout):
            if style != "local":
                continue
            digest.update(frame)
            for name, shift in SHIFTS.items():
                if name == "lost" and mask != 0:
                    continue  # One flat image per layout, no repeated labels.
                negative = name in NEGATIVE
                rgb = translate(frame, shift)
                for j, cell in enumerate(cells):
                    ref = reference[i, j], before[i, j]
                    point = single.center(cell)
                    fixed, image = predict(rgb, cell, anchors[j], ref, heads)
                    predictions = {"fixed": fixed, "image": image}
                    if not negative:
                        # This comparison alone receives the transform after inference.
                        predictions["oracle"] = (
                            shift,
                            classify(rgb, add(point, shift), ref, heads),
                        )
                    traces[name].append([i, mask, j, predictions])
                    for k, training in enumerate(seeds):
                        if (
                            name == "stationary"
                            and fixed[1][k] != baseline[k][i, mask, j]
                        ):
                            raise ValueError("original pre-roll mismatch")
                        for arm, (offset, bits) in predictions.items():
                            score(
                                groups[training][name][arm],
                                offset,
                                None if bits is None else bits[k],
                                shift,
                                point,
                                hit[reader.TARGETS[j]],
                                bool(mask & (1 << j)),
                                negative,
                            )
    if digest.hexdigest() != fingerprint:
        raise ValueError("different pictures")
    for name, rows in traces.items():
        if len(rows) != (128 if name == "lost" else 2048):
            raise ValueError("incomplete coverage")
    return {
        "schema": 1,
        "parent": PIN,
        "seeds": seeds,
        "traces": traces,
        "runs": {
            str(seed): {"groups": result, "gate": gate(result)}
            for seed, result in groups.items()
        },
    }


def run():
    if sha256(ARCHIVE.read_bytes()).hexdigest() != PIN:
        raise ValueError("unexpected baseline")
    return measure(*single.prepare(), act.load(ARCHIVE))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--verify", type=Path)
    target.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run()
    if args.verify:
        if act.encode(act.load(args.verify)) != act.encode(report):
            raise ValueError("relocation replay mismatch")
    else:
        act.save(args.output, report)
    for seed, result in report["runs"].items():
        print(seed, result["gate"])
        for name, arms in result["groups"].items():
            print(
                name,
                dict(arms["image"]),
                arms["fixed"]["joint"],
                arms.get("oracle", {}).get("joint"),
            )


if __name__ == "__main__":
    main()
