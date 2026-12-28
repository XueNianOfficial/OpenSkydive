"""Offline diagnostics on the development partition exclusively."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .data import sha256, transfer
from .loss import change_target
from .model import CLASSES, load_policy
from .train import read_partition, save, verify_data

AGENT = ("raw", "no_images", "shuffle_instruction", "no_actions", "no_prev", "no_history", "stale")
VIDEO = ("raw", "no_prev", "swap_pair", "copy_current", "fixed_dt", "no_dt")


def average(x, chosen):
    return float(np.asarray(x)[chosen].mean()) if chosen.any() else None


def action_metrics(actual, point, xy, predicted, chosen_xy, subset):
    n = len(CLASSES)
    table = np.bincount((actual[subset] * n + predicted[subset]), minlength=n*n).reshape(n, n)
    columns, rows, tp = table.sum(0), table.sum(1), table.diagonal()
    supported = rows > 0
    recall = tp / rows.clip(min=1)
    f1 = 2 * tp / (rows + columns).clip(min=1)
    ok = actual == predicted
    eligible = subset & point
    err = chosen_xy.astype(np.float64) - xy.astype(np.float64)
    l2 = np.linalg.norm(err, axis=1)
    result = dict(n=int(subset.sum()), points=int(eligible.sum()), accuracy=average(ok, subset),
                  balanced_accuracy=average(recall, supported), macro_f1=average(f1, supported),
                  xy_mae=average(np.abs(err).mean(1), eligible),
                  confusion=table.tolist(), label_order=list(CLASSES))
    for threshold, suffix in ((.05, "05"), (.10, "10")):
        hit = l2 <= threshold
        result["hit" + suffix] = average(hit, eligible)
        result["joint" + suffix] = average(hit & ok, eligible)
    return result


def change_metrics(actual, estimate, past_dt, future_dt):
    """Fractional credit at the truth cutoff, averaged over tied predictions."""
    truth = actual.astype(np.float64).reshape(len(actual), -1)
    pred = estimate.astype(np.float64).reshape(len(estimate), -1)
    mae = np.abs(truth-pred).mean(1)
    active = truth.mean(1) >= 2./255.
    cut = np.partition(truth, -34, axis=1)[:, -34, None]
    higher, tied = truth > cut, truth == cut
    weight = (34.-higher.sum(1, keepdims=True))/tied.sum(1, keepdims=True)
    membership = higher + tied * weight
    winning = pred == pred.max(1, keepdims=True)
    credit = (membership * winning).sum(1) / winning.sum(1)

    def counts(selected):
        return dict(n=int(selected.sum()), mae=average(mae, selected),
                    top34=average(credit, selected))

    result = dict(all=counts(np.ones(len(truth), dtype=bool)), nonstatic=counts(active),
                  static=counts(~active))
    for name, gaps in (("past", past_dt), ("future_for_scoring_only", future_dt)):
        for band, mask in (("short", gaps < 750.), ("regular", gaps >= 750.)):
            result[name + "_" + band] = counts(mask)
            result[name + "_" + band + "_nonstatic"] = counts(mask & active)
    return result


def shuffle_instructions(data, seed=77291):
    """Rotate distinct visible UTF-8 sequences, preserving all blank strings."""
    known = data.tokens[:, 0] != 0
    indices = np.arange(len(data))
    valid_rows = indices[known]
    if len(valid_rows) == 0:
        return indices
    _, starts, inverse = np.unique(data.tokens[known], axis=0, return_index=True, return_inverse=True)
    # The same visible input always receives the same substitute.
    perm = np.random.default_rng(seed).permutation(len(starts))
    mapping = np.empty_like(perm)
    mapping[perm] = np.roll(perm, 1)
    indices[known] = valid_rows[starts[mapping[inverse]]]
    return indices


def intervene(x, mode, alternate=None):
    """Only input-side interventions. The scoring labels never enter this function."""
    if mode == "raw":
        return x
    feed = x.copy()
    if mode == "no_images":
        for k in ("rgb", "prev_rgb"):
            feed[k] = torch.zeros_like(x[k])
    elif mode == "shuffle_instruction":
        feed["tokens"] = alternate
    elif mode in ("no_actions", "no_prev", "no_history"):
        if mode in ("no_actions", "no_history"):
            feed["history"] = torch.zeros_like(x["history"])
        if mode in ("no_prev", "no_history"):
            for key in ("prev_valid", "prev_rgb", "dt_ms"):
                feed[key] = torch.zeros_like(x[key])
    elif mode == "stale":
        feed["rgb"] = torch.where(x["prev_valid"][:, None, None, None], x["prev_rgb"], x["rgb"])
    elif mode == "swap_pair":
        feed["rgb"], feed["prev_rgb"] = x["prev_rgb"], x["rgb"]
    elif mode == "copy_current":
        feed["prev_rgb"] = x["rgb"]
    elif mode == "fixed_dt":
        feed["dt_ms"] = torch.full_like(x["dt_ms"], 1000.)
    elif mode == "no_dt":
        feed["dt_ms"] = torch.zeros_like(x["dt_ms"])
    else:
        raise ValueError("unknown input intervention")
    return feed


def agent_report(data, action, xy):
    history = (data.history[:, :, 0] > 0).any(1)
    prior = data.prev >= 0
    masks = dict(all=np.ones(len(data), dtype=bool), adjacent=prior, no_adjacent=~prior,
                 historical=history, no_historical=~history, with_text=data.tokens[:, 0] != 0,
                 no_text=data.tokens[:, 0] == 0)
    return {k: action_metrics(data.action, data.point, data.xy, action, xy, mask)
            for k, mask in masks.items()}


def agent_baselines(train, dev):
    majority = int(np.bincount(train.action, minlength=len(CLASSES)).argmax())
    default = np.full(len(dev), majority, dtype=np.int64)
    center = np.full((len(dev), 2), .5)
    last = dev.history[:, -1]
    action = np.where(last[:, 0] > 0, last[:, 0].astype(np.int64) - 1, default)
    position = np.where(last[:, 3:4] > 0, last[:, 1:3], center)
    return dict(majority_center=agent_report(dev, default, center),
                last_action_or_majority_center=agent_report(dev, action, position))


@torch.inference_mode()
def agent_eval(net, data, device, batch=32, modes=AGENT):
    if data.split != "dev" or not data.labeled:
        raise ValueError("agent development split required")
    substitute = shuffle_instructions(data)
    predictions = {m: (np.empty(len(data), dtype=np.int64),
                       np.empty((len(data), 2), dtype=np.float32)) for m in modes}
    for offset in range(0, len(data), batch):
        idx = data.eligible[offset:offset+batch]
        x = transfer(data.observe(idx), device)
        alt = torch.as_tensor(data.tokens[substitute[idx]], device=device, dtype=torch.long)
        for mode in modes:
            out = net(**intervene(x, mode, alt))
            predictions[mode][0][idx] = out["action"].argmax(1).cpu().numpy()
            predictions[mode][1][idx] = out["xy"].cpu().numpy()
    scores = {m: agent_report(data, *values) for m, values in predictions.items()}
    changed = int(np.any(data.tokens != data.tokens[substitute], axis=1).sum())
    return dict(scores=scores, substitution_count=changed), predictions


@torch.inference_mode()
def video_eval(net, data, device, batch=32, modes=VIDEO):
    if data.split != "dev" or data.labeled:
        raise ValueError("video development split required")
    rows = data.eligible
    truth = np.empty((len(rows), 14, 24), dtype=np.float32)
    predictions = {m: np.empty_like(truth) for m in (*modes, "carry_change", "zero")}
    for offset in range(0, len(rows), batch):
        pos = slice(offset, offset+batch)
        idx = rows[pos]
        x = transfer(data.observe(idx), device)
        for mode in modes:
            out = net(**intervene(x, mode))
            predictions[mode][pos] = out["change"].cpu().numpy()
        predictions["carry_change"][pos] = change_target(x["prev_rgb"], x["rgb"]).cpu().numpy()
        predictions["zero"][pos] = 0.
        future = torch.as_tensor(data.labels(idx)["next_rgb"], device=device)
        truth[pos] = change_target(x["rgb"], future).cpu().numpy()
    past, next_gap = data.dt[rows], data.dt[data.nxt[rows]]
    scores = {m: change_metrics(truth, values, past, next_gap)
              for m, values in predictions.items()}
    return dict(scores=scores), predictions


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--raw-only", action="store_true")
    cfg = ap.parse_args()
    if cfg.batch <= 0:
        ap.error("positive batch required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    if cfg.device == "cuda:0":
        free, capacity = torch.cuda.mem_get_info(0)
        if free < 24 * 1024**3:
            raise RuntimeError("insufficient GPU memory")
        torch.cuda.set_per_process_memory_fraction(22*1024**3/capacity, 0)
    verify_data(cfg.root)
    agent = read_partition(cfg.root, "agentnet", "dev")
    video = read_partition(cfg.root, "video", "dev")
    train = read_partition(cfg.root, "agentnet", "train")
    baseline = agent_baselines(train, agent)
    del train
    net = load_policy(cfg.checkpoint, cfg.device)
    cfg.out.mkdir(parents=True, exist_ok=False)
    scores, actions = agent_eval(net, agent, cfg.device, cfg.batch, ("raw",) if cfg.raw_only else AGENT)
    motion, maps = video_eval(net, video, cfg.device, cfg.batch, ("raw",) if cfg.raw_only else VIDEO)
    archive = cfg.out / "predictions.npz"
    with archive.open("xb") as f:
        np.savez_compressed(f, agent_indices=agent.indices, video_indices=video.indices[video.eligible],
                            **{m+"_action": v[0] for m, v in actions.items()},
                            **{m+"_xy": v[1] for m, v in actions.items()},
                            **{m+"_change": z for m, z in maps.items()})
    record = dict(checkpoint=sha256(cfg.checkpoint), outputs=sha256(archive), split="dev",
                  agent=agent.stats(), video=video.stats(), actions=scores,
                  baselines=baseline, forecasts=motion, device=cfg.device,
                  batch=cfg.batch, script=sha256(Path(__file__)))
    save(cfg.out/"scores.json", record)
    print(net.size, scores["scores"]["raw"]["all"]["accuracy"],
          scores["scores"]["raw"]["all"]["hit05"], motion["scores"]["raw"]["nonstatic"])


if __name__ == "__main__":
    main()
