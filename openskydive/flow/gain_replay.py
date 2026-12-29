"""Paired photometric controls on sparse, motion-aligned reference samples."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random

import cv2
import numpy as np
import torch

from . import activation as act
from . import pair_gain, sparse_anchor
from . import probe_motion as motion
from . import probe_rgb as sensor
from . import sparse_replay as prior

ARCHIVE = sensor.ev.DATA / "sparse_replay.json.gz"
PIN = "32436f1a35b351005cba8e0d1a7d9c8535b1a79451dfb5a07f79f9c25c27e315"
ARMS = ("unit", "paired", "outside", "narrow", "edges", "shuffled")
LIGHTS = ("unchanged", "half", "whole")
SHIFTS = ((21, -17), (-41, -24))
LUT = np.rint(np.arange(256) * 0.71 + 41).astype(np.uint8)


def fixtures():
    result = []
    seed = 120000000
    while len(result) < 16:
        apps = Random(seed).sample(prior.reader.APPS, 12)
        if set(prior.reader.TARGETS).issubset(apps[:6]):
            result.append(seed)
        seed += 1
    return result


def lights(pre, hit, mask, flipped):
    """For the two altered frames only the opposite half changes."""
    frame = prior.reader.overlay(pre, hit, mask, "unseen_disabled")
    full = cv2.LUT(frame, LUT)
    half = frame.copy()
    section = slice(480, None) if flipped else slice(None, 480)
    half[:, section] = full[:, section]
    return frame, half, full


def estimate(samples):
    p, q = samples.prior, samples.current
    ys, xs = samples.rows, samples.cols
    x, y = samples.center
    outside = ((ys < y - 48) | (ys >= y + 48))[:, None] | (
        (xs < x - 48) | (xs >= x + 48)
    )[None, :]
    narrow = (xs >= x - 64) & (xs < x + 64)
    old = np.ones((len(ARMS), 2), np.float32)
    new = old.copy()
    for i, (a, b) in enumerate(
        ((p, q), (p[outside], q[outside]), (p[:, narrow], q[:, narrow])), 1
    ):
        old[i, 1] = sensor.scale._range(a)
        new[i, 1] = sensor.scale._range(b)
    flat = q.reshape(-1, 3)
    shuffled = np.roll(flat, len(flat) // 2 + 1, axis=0).reshape(q.shape)
    estimates = []
    for i, data in enumerate((q, shuffled), 4):
        g, n = pair_gain.estimate(p, data, ys, xs, samples.center)
        estimates.append((g, n))
        if g is None:
            old[i, 1], new[i, 1] = old[1, 1], new[1, 1]
        else:
            new[i, 1] = g
    return old, new, estimates


def predict(payload, index, rgb, heads):
    samples = sparse_anchor.observe(payload, index, rgb)
    if samples is None:
        return None, None, None
    old, new, estimates = estimate(samples)
    dims = (len(ARMS), 12)
    x = sensor.reconfirm.features(
        np.broadcast_to(samples.reference, dims),
        np.broadcast_to(sensor.am.contrast(samples.patch), dims),
        old,
        new,
        "band",
    )
    inputs = torch.from_numpy(x)
    bits = torch.cat([head(inputs) >= 0 for head in heads], dim=1).tolist()
    diagnostics = [float(old[1, 1]), float(new[1, 1]), *estimates]
    return samples.offset, bits, diagnostics


def score(rows, result, cell, shift, target, truth):
    offset, bits, diagnostics = result
    point = sensor.center(cell)
    for k, row in enumerate(rows):
        for n, arm in enumerate(ARMS):
            c = row[arm]
            bit = bits[n][k] if bits is not None else None
            previous_unsafe = c["unsafe"]
            motion.score(c, offset, bit, shift, point, target, truth, False)
            if diagnostics is None:
                continue
            if arm in ("edges", "shuffled"):
                c["fallback"] += int(diagnostics[n - 2][0] is None)
            if bits[1][k] != bit:
                c["fixed_bit" if bit == truth else "lost_bit"] += 1
            if arm == "edges" and not bits[1][k] and c["unsafe"] > previous_unsafe:
                c["new_unsafe"] += 1


def group(count):
    return [{arm: Counter() for arm in ARMS} for _ in range(count)]


def gate(groups):
    pooled = {arm: Counter() for arm in ARMS}
    accurate = safe = True
    if set(groups) != {f"{side}/{light}" for side in prior.SIDES for light in LIGHTS}:
        raise ValueError("missing lighting group")
    for rows in groups.values():
        if rows.keys() != pooled.keys():
            raise ValueError("wrong arms")
        for arm, c in rows.items():
            if c["total"] != 2048 or c.get("returned", 0) + c.get("abstain", 0) != 2048:
                raise ValueError("incomplete cases")
            pooled[arm].update(c)
        proposed = rows["edges"]
        accurate &= 100 * proposed.get("joint", 0) >= 99 * proposed["total"]
        safe &= proposed.get("new_unsafe", 0) == 0
    return {
        "accuracy": accurate,
        "safety": safe,
        "better": pooled["edges"]["joint"] > pooled["paired"]["joint"],
        "beats_controls": all(
            pooled["edges"]["joint"] > pooled[k]["joint"]
            for k in ("outside", "shuffled")
        ),
    }


def replay(models, previous):
    log = iter(previous["traces"])
    results = {side: group(len(models)) for side in prior.SIDES}
    digest = sha256()
    traces = []
    for i, entry in enumerate(previous["entries"]):
        views = [
            prior.render(entry["seed"], entry["window"], bool(f)) for f in range(2)
        ]
        memories = [
            sparse_anchor.encode(views[f][0], entry["cells"][side])
            for f, side in enumerate(prior.SIDES)
        ]
        for f, side in enumerate(prior.SIDES):
            pre, hit = views[f]
            digest.update(pre)
            for mask in range(16):
                frame = prior.current(pre, hit, mask, bool(f))
                digest.update(frame)
                for k, shift in enumerate(prior.SHIFTS):
                    rgb = motion.translate(frame, shift)
                    for j in range(4):
                        result = predict(memories[f], j, rgb, models)
                        offset, bits, diag = result
                        control = (
                            (offset, bits[1], diag[:2])
                            if offset is not None
                            else result
                        )
                        old = (
                            sparse_anchor.predict(memories[1 - f], j, rgb, models)
                            if not k
                            else None
                        )
                        if act.encode([i, f, mask, k, j, control, old]) != act.encode(
                            next(log)
                        ):
                            raise ValueError("previous observation changed")
                        score(
                            results[side],
                            result,
                            entry["cells"][side][j],
                            shift,
                            hit[prior.reader.TARGETS[j]],
                            bool(mask & (1 << j)),
                        )
                        traces.append([i, f, mask, k, j, *result])
    if next(log, None) is not None or digest.hexdigest() != previous["rgb"]:
        raise ValueError("history mismatch")
    return results, traces


def held_out(models, entries):
    groups = {
        f"{side}/{key}": group(len(models)) for side in prior.SIDES for key in LIGHTS
    }
    traces = []
    digest = sha256()
    for i, entry in enumerate(entries):
        for f, side in enumerate(prior.SIDES):
            pre, hit = prior.render(entry["seed"], entry["window"], bool(f))
            digest.update(pre)
            cells = entry["cells"][side]
            memory = sparse_anchor.encode(pre, cells)
            for mask in range(16):
                for light, frame in zip(
                    LIGHTS, lights(pre, hit, mask, bool(f)), strict=True
                ):
                    digest.update(frame)
                    for k, shift in enumerate(SHIFTS):
                        rgb = motion.translate(frame, shift)
                        for j, cell in enumerate(cells):
                            result = predict(memory, j, rgb, models)
                            score(
                                groups[f"{side}/{light}"],
                                result,
                                cell,
                                shift,
                                hit[prior.reader.TARGETS[j]],
                                bool(mask & (1 << j)),
                            )
                            traces.append([i, f, mask, light, k, j, *result])
    return groups, traces, digest.hexdigest()


@torch.inference_mode()
def measure(models, previous, path, saved):
    heads = {
        f"{s}/{i}": head
        for s, (pair, _) in models.items()
        for i, head in enumerate(pair)
    }
    if list(heads) != previous["heads"]:
        raise ValueError("head mismatch")
    net = prior.load_reader(path, previous["reader"]) if path else None
    if net is None and saved is None:
        raise ValueError("expected Reader")
    entries = prior.initial(
        fixtures(), net, saved["entries"] if saved is not None else None
    )
    old, baseline = replay(heads.values(), previous)
    new, traces, digest = held_out(heads.values(), entries)
    trials = {}
    for h, name in enumerate(heads):
        cells = {k: g[h] for k, g in new.items()}
        trials[name] = {
            "history": {k: g[h] for k, g in old.items()},
            "groups": cells,
            "gate": gate(cells),
        }
    report = {
        "schema": 1,
        "parent": PIN,
        "arms": ARMS,
        "heads": list(heads),
        "reader": previous["reader"],
        "shifts": SHIFTS,
        "entries": entries,
        "rgb": digest,
        "baseline": baseline,
        "traces": traces,
        "runs": trials,
    }
    if saved is not None and act.encode(saved) != act.encode(report):
        raise ValueError("gain verification failed")
    return report


def run(path, saved=None):
    if sha256(ARCHIVE.read_bytes()).hexdigest() != PIN:
        raise ValueError("different sparse baseline")
    models = sensor.prepare()[1]
    return measure(models, act.load(ARCHIVE), path, saved)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    target = cli.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path)
    target.add_argument("--verify", type=Path)
    cli.add_argument("--reader", type=Path)
    args = cli.parse_args()
    if args.output and not args.reader:
        cli.error("new runs require --reader")
    report = run(args.reader, act.load(args.verify) if args.verify else None)
    if args.output:
        act.save(args.output, report)
    for name, trial in report["runs"].items():
        print(name, trial["gate"])
        for part in ("history", "groups"):
            print(
                part,
                {a: sum(c[a]["joint"] for c in trial[part].values()) for a in ARMS},
            )


if __name__ == "__main__":
    main()
