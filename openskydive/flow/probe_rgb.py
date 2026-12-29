"""Single-target CPU checks on local RGB after an all-visible pre-roll.

Only the offline reproduction uses current Reader locations. The timed probe
receives the resident RGB frame, one pre-roll cell, its reference and a head.
No capture, transport, initial detection or action is timed.
"""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import torch

from ..relay import HEIGHT, STRIDE, WIDTH
from . import activation as act
from . import affordance as af
from . import affordance_bank as bank
from . import affordance_model as am
from . import evidence as ev
from . import reconfirm, reconfirm_bank
from . import reconfirm_scale as scale

PIN = "67e2ba372be5d4d97cf1d901e2b79e9f1dd89ee704f661b88c90df6797f00a91"


def center(cell):
    if type(cell) is not int or not 0 <= cell < bank.CELL_COUNT:
        raise ValueError("invalid pre-roll cell")
    row, col = divmod(cell, bank.COLS)
    return col * STRIDE + STRIDE // 2, row * STRIDE + STRIDE // 2


def sample(rgb, cell):
    return sample_at(rgb, *center(cell))


def sample_at(rgb, x, y):
    """One 96² patch and its sparse full-height band at an integer pixel."""
    if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
        raise ValueError("expected full RGB bytes")
    if (
        type(x) is not int
        or type(y) is not int
        or not (0 <= x < WIDTH and 0 <= y < HEIGHT)
    ):
        raise ValueError("invalid pixel")
    left, right = x - bank.HALF, x + bank.HALF
    top, bottom = y - bank.HALF, y + bank.HALF
    crop = rgb[max(0, top) : bottom, max(0, left) : right]
    if crop.shape[:2] != (96, 96):
        crop = cv2.copyMakeBorder(
            crop,
            max(0, -top),
            max(0, bottom - HEIGHT),
            max(0, -left),
            max(0, right - WIDTH),
            cv2.BORDER_REPLICATE,
        )
    pooled = cv2.resize(
        crop.astype(np.float32), (bank.SIDE, bank.SIDE), interpolation=cv2.INTER_AREA
    )
    patch = pooled.transpose(2, 0, 1) / np.float32(255)
    left, right = max(0, x - scale.RADIUS), min(WIDTH, x + scale.RADIUS)
    band = rgb[:: scale.STEP, left : right : scale.STEP]
    return patch, np.float32(scale._range(band))


def read_bit(rgb, cell, reference, head):
    return head(head_input(sample(rgb, cell), reference)).item() >= 0


def head_input(measurement, reference):
    patch, span = measurement
    anchor, before = reference
    # reconfirm.features indexes [screen, band]. Only the latter is used.
    x = reconfirm.features(
        anchor, am.contrast(patch), before, np.array([0, span], np.float32), "band"
    )
    return torch.from_numpy(x)


def shifted(cell):
    """Move the current crop one column right, or left at the right edge."""
    return cell + (1 if cell % bank.COLS < bank.COLS - 1 else -1)


def _fit(data, trials, reference, before):
    """Refit on the opposite half, then require every original local/band bit."""
    patches = {k: data[k][0] for k in am.TRAIN_STYLES}
    current, spans = data["local"]
    now = am.contrast(current)
    ref = np.broadcast_to(reference[:, None], now.shape)
    features = torch.from_numpy(
        reconfirm.features(ref, now, before[:, None], spans, "band")
    )
    models = {}
    for trial in trials:
        seed = trial["seed"]
        expected = af.unpack(trial["results"]["local"]["band"]["bits"])
        heads = []
        for i in range(2):
            train = slice(16 * (1 - i), 16 * (2 - i))
            test = slice(16 * i, 16 * (1 + i))
            _, fitted = am.fit_fold(patches, seed, train)
            head = fitted["paired"].requires_grad_(False)
            original = head(features[test]).squeeze(-1).numpy() >= 0
            if not np.array_equal(original, expected[test]):
                raise ValueError(f"local/band reproduction failed for {seed}, fold {i}")
            heads.append(head)
        models[seed] = heads, expected
    return models


def timing(times, size):
    if len(times) != size or any(type(t) is not int or t <= 0 for t in times):
        raise ValueError("incomplete RGB sweep")
    ms = np.percentile(times, [50, 95, 99, 100]) / 1e6
    return {
        "elapsed_ns": times,
        "rgb_ready_to_bit_ms": dict(
            zip(("p50", "p95", "p99", "max"), ms.tolist(), strict=True)
        ),
        "over_4ms": sum(t > 4000000 for t in times),
    }


def _summary(predicted, expected, times):
    correct = int(np.count_nonzero(predicted == ev.MASKS))
    return {
        "bits": predicted.size,
        "correct": correct,
        "accuracy": correct / predicted.size,
        "false_visible": int(np.count_nonzero(predicted & ~ev.MASKS)),
        "false_absent": int(np.count_nonzero(~predicted & ev.MASKS)),
        "disagreements": int(np.count_nonzero(predicted != expected)),
        "predictions": af.pack(predicted),
        **timing(times, expected.size),
    }


@torch.inference_mode()
def _measure(record, models, reference, before, fingerprint):
    cells = [layout[-1] for layout in record["banks"]["opaque"]["cells"]]
    arms = ("pre_roll", "shift_one_column")
    outputs = {
        (seed, arm): (np.empty((32, 16, 4), dtype=bool), [])
        for seed in models
        for arm in arms
    }
    digest = sha256()
    for i, layout in enumerate(zip(record["seeds"], record["windows"], strict=True)):
        for style, mask, rgb in reconfirm_bank.frames(*layout):
            if style != "local":
                continue
            digest.update(rgb)
            for j, cell in enumerate(cells[i]):
                ref = reference[i, j], before[i, j]
                for seed, (heads, _) in models.items():
                    head = heads[i // 16]
                    # Alternate the first arm to share cache effects.
                    for arm in arms if (i + j) % 2 else arms[::-1]:
                        pos = cell if arm == arms[0] else shifted(cell)
                        values, times = outputs[seed, arm]
                        if i % 16 == 0 and mask == 0 and j == 0:
                            read_bit(rgb, pos, ref, head)
                        start = perf_counter_ns()
                        bit = read_bit(rgb, pos, ref, head)
                        times.append(perf_counter_ns() - start)
                        values[i, mask, j] = bit
    if digest.hexdigest() != fingerprint:
        raise ValueError("local RGB mismatch")
    report = {}
    for seed, (_, expected) in models.items():
        report[str(seed)] = {"verified_original_bits": expected.size}
        for arm in arms:
            values, times = outputs[seed, arm]
            report[str(seed)][arm] = _summary(values, expected, times)
    return {"schema": 1, "parent": PIN, "rgb": fingerprint, "runs": report}


def prepare():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    raw = (ev.DATA / "reconfirm.json.gz").read_bytes()
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("wrong reference archive")
    archive = json.loads(gzip.decompress(raw))
    if [r["seed"] for r in archive["runs"]] != [5191, 5192, 5193]:
        raise ValueError("unexpected training seeds")
    paths = (af.ORIGINAL, reconfirm.SHIFT, ev.DATA / "reconfirm_bank.json")
    if archive["banks"] != [ev.digest(p) for p in paths]:
        raise ValueError("bank identity mismatch")
    data = scale.load(*paths)
    # The explicitly provided all-on reference is frame 15 in the opaque bank.
    frames, spans = data["opaque"]
    reference, before = am.contrast(frames[:, -1]), spans[:, -1]
    models = _fit(data, archive["runs"], reference, before)
    record = json.loads(af.ORIGINAL.read_bytes())
    fingerprint = json.loads(paths[-1].read_bytes())["banks"]["local"]["rgb_sha256"]
    return record, models, reference, before, fingerprint


def run():
    return _measure(*prepare())


def verify(saved):
    """Recompute predictions and audit stored durations without matching wall time."""
    fresh = run()
    for seed, trial in fresh["runs"].items():
        for arm in ("pre_roll", "shift_one_column"):
            expected = trial[arm]
            row = saved["runs"][seed][arm]
            expected.update(timing(row["elapsed_ns"], expected["bits"]))
    if act.encode(saved) != act.encode(fresh):
        raise ValueError("RGB archive mismatch")
    return saved


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    target = cli.add_mutually_exclusive_group()
    target.add_argument("--verify", type=Path)
    target.add_argument("--output", type=Path)
    args = cli.parse_args()
    report = verify(act.load(args.verify)) if args.verify else run()
    if args.output:
        act.save(args.output, report)
    for seed, trial in report["runs"].items():
        for arm in ("pre_roll", "shift_one_column"):
            print(
                seed,
                arm,
                {
                    k: v
                    for k, v in trial[arm].items()
                    if k not in ("elapsed_ns", "predictions")
                },
            )


if __name__ == "__main__":
    main()
