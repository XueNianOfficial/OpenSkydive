"""Score immutable final and halfway checkpoints on the two development populations only."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from openskydive.desktop_data.common import file_digest
from openskydive.desktop_policy.data import transfer
from openskydive.desktop_policy.dev import change_metrics, intervene
from openskydive.desktop_policy.loss import change_target
from .checkpoints import development, load_model
from .metrics import action_metrics, comparisons, hits, slices, swap_indices
from .protocol import EVAL_BATCH, HALF, MODES, RUNS, SPLITS, STEPS, require, run_name, save


def save_array(path, items):
    with path.open("xb") as f:
        np.savez(f, **items)
    return dict(sha256=file_digest(path), bytes=path.stat().st_size)


def action_batch(net, part, rows, alternate, modes, device):
    x = transfer(part.observe(rows), device)
    result = {}
    for mode in modes:
        if mode == "swap":
            swapped = torch.as_tensor(part.tokens[alternate[rows]], device=device, dtype=torch.long)
            feed = dict(x, tokens=swapped)
        else:
            feed = intervene(x, mode)
        out = net(**feed)
        logits, xy = out["action"].cpu().numpy(), out["xy"].cpu().numpy()
        require(np.isfinite(logits).all() and np.isfinite(xy).all(), "nonfinite prediction")
        result[mode] = logits.argmax(1), xy
    return result


def video_batch(net, part, rows, device):
    x = transfer(part.observe(rows), device)
    out = net(**x)["change"]
    # No future image or target interval is available to the forward pass.
    next_rgb = torch.as_tensor(part.labels(rows)["next_rgb"], device=device)
    truth = change_target(x["rgb"], next_rgb)
    return out.cpu().numpy(), truth.cpu().numpy()


@torch.inference_mode()
def evaluate_actions(net, part, alternate, modes, device, check):
    require(part.split == "dev" and part.name in SPLITS, "action development split required")
    rows = part.eligible
    require(np.array_equal(rows, np.arange(len(part))), "incomplete development rows")
    arrays = {"indices": part.indices, "swapped_from_indices": part.indices[alternate]}
    for mode in modes:
        arrays[mode + "_action"] = np.full(len(part), -1, dtype=np.int64)
        arrays[mode + "_xy"] = np.full((len(part), 2), np.nan, dtype=np.float32)
    for offset in range(0, len(rows), EVAL_BATCH):
        idx = rows[offset:offset+EVAL_BATCH]
        result = action_batch(net, part, idx, alternate, modes, device)
        for mode, (action, xy) in result.items():
            arrays[mode + "_action"][idx] = action
            arrays[mode + "_xy"][idx] = xy
        if offset % (20 * EVAL_BATCH) == 0:
            check()
    masks = slices(part, alternate)
    scores = {}
    for mode in modes:
        action, xy = arrays[mode + "_action"], arrays[mode + "_xy"]
        scores[mode] = {key: action_metrics(part, action, xy, mask) for key, mask in masks.items()}
    joint = hits(part, arrays["raw_action"], arrays["raw_xy"])[-1]
    return scores, arrays, joint


@torch.inference_mode()
def evaluate_video(net, part, device, check):
    require(part.split == "dev" and part.name == "video", "video development split required")
    rows = part.eligible
    require(len(rows) > 0, "no valid video triples")
    expected = np.empty((len(rows), 14, 24), dtype=np.float32)
    estimate = np.empty_like(expected)
    for offset in range(0, len(rows), EVAL_BATCH):
        chunk = slice(offset, offset + EVAL_BATCH)
        estimate[chunk], expected[chunk] = video_batch(net, part, rows[chunk], device)
        if offset % (20 * EVAL_BATCH) == 0:
            check()
    require(np.isfinite(estimate).all(), "nonfinite change prediction")
    past, future = part.dt[rows], part.dt[part.nxt[rows]]
    score = change_metrics(expected, estimate, past, future)
    score["interval_ms"] = {k: dict(zip(("min", "p50", "p95", "max"),
                                        np.percentile(t, [0, 50, 95, 100]).tolist(), strict=True))
                            for k, t in (("past", past), ("future_scoring_only", future))}
    return score, {"indices": part.indices[rows], "change": estimate,
                   "past_ms": past, "future_scoring_only_ms": future}


def evaluate_stage(stage, root, training):
    path = stage.path.parent / "train"
    data = development(root, path, training)
    substitutes = {k: swap_indices(data[k]) for k in SPLITS}
    results = {}
    joint = {k: {} for k in SPLITS}
    device = stage.budget.device
    for seed, arm in RUNS:
        key = run_name(seed, arm)
        results[key] = {}
        for step in (HALF, STEPS):
            start = perf_counter()
            stage.budget.reset()
            folder = stage.path / key / str(step)
            folder.mkdir(parents=True, exist_ok=False)
            net = load_model(path, training, seed, arm, step, device)
            scores, files = {}, {}
            for k in SPLITS:
                modes = MODES if step == STEPS else ("raw",)
                scores[k], arrays, outcomes = evaluate_actions(net, data[k], substitutes[k], modes,
                                                               device, stage.budget.check)
                files[k] = save_array(folder / (k + ".npz"), arrays)
                if step == STEPS:
                    joint[k][seed, arm] = outcomes
            if step == STEPS:
                scores["video"], arrays = evaluate_video(net, data["video"], device, stage.budget.check)
                files["video"] = save_array(folder / "video.npz", arrays)
            del net, arrays
            score_hash = save(folder / "scores.json", scores)
            checkpoint = training["summary"]["arms"][key]["checkpoints"][str(step)]["sha256"]
            results[key][str(step)] = dict(checkpoint=checkpoint, scores=score_hash, files=files,
                                           elapsed_seconds=perf_counter()-start, resources=stage.budget.check(),
                                           bytes=sum(f.stat().st_size for f in folder.iterdir()))
            print("evaluated", key, step, flush=True)
    contrasts = comparisons(data, joint)
    save(stage.path / "contrasts.json", contrasts)
    return dict(models=results, contrasts=contrasts, populations={k: p.stats() for k, p in data.items()},
                io={k: p.io for k, p in data.items()})
