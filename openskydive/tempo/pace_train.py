"""Fit pace policies on the public training deck only, in a single CPU process."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .pace import (
    FITTED, FORMAT, HISTORY, LAYERS, SURVIVAL, TABLE_SHAPE, WINDOW,
    evaluate, features, load_pace, utility,
)
from .pace_rollout import INTENT_MASS, MASKS, WEIGHTS, collect, load_frozen
from .scene import BRANCHES, RATES, RECEIPTS, SIZES

OUT = Path("artifacts/tempo/pace")
SEEDS = (95131, 95137, 95141)
EPOCHS = 640
LR = .015


def grouped(obs, counts, targets, weights):
    """Weighted sufficient statistics for repeated identical observations."""
    swap, issued, seen = obs.astype(np.int64).T
    key = (((swap*11 + issued+5)*11 + seen+5)*(HISTORY+1) + counts)
    size = int(np.prod(TABLE_SHAPE[1:-2]))
    mass = np.bincount(key, weights=weights, minlength=size)
    sums = np.column_stack([np.bincount(key, weights=weights*y, minlength=size)
                            for y in targets.reshape(-1, 6).T])
    return mass, sums


def tabulate(obs, counts, targets, weights):
    """Exact cell means, backing off to the same observation without history."""
    mass, sums = grouped(obs, counts, targets, weights)
    mass = mass.reshape(-1, HISTORY+1, 1)
    sums = sums.reshape(-1, HISTORY+1, 6)
    pooled = sums.sum(1, keepdims=True) / np.maximum(mass.sum(1, keepdims=True), 1e-12)
    means = np.where(mass > 0, sums / np.maximum(mass, 1e-12), pooled)
    return means.reshape(TABLE_SHAPE[1:]).astype(np.float32)


def fit_mlp(seed, tick, policy, obs, counts, targets, weights, epochs):
    """A paired outcome model. Both choices share two nonlinear hidden layers."""
    if policy == "no_history":
        counts = np.zeros_like(counts)
    mass, sums = grouped(obs, counts, targets, weights)
    keep = np.flatnonzero(mass)
    s, i, v, k = np.unravel_index(keep, TABLE_SHAPE[1:-2])
    bins = np.column_stack((s, i-5, v-5))
    x = torch.from_numpy(features(bins, k, policy == "learned"))
    y = torch.from_numpy((sums[keep] / mass[keep, None]).astype(np.float32)).reshape(-1, 2, 3)
    w = torch.from_numpy((mass[keep] / mass.sum()).astype(np.float32))
    q = torch.tensor([.5, -.5, .5*SURVIVAL[tick]], dtype=torch.float32)
    torch.manual_seed(seed + 101*tick)
    linear = [nn.Linear(a, b) for a, b in zip(LAYERS[:-1], LAYERS[1:], strict=True)]
    net = nn.Sequential(linear[0], nn.Tanh(), linear[1], nn.Tanh(), linear[2])
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        error = net(x).reshape(-1, 2, 3) - y
        delta = (error[:, 1]-error[:, 0]) @ q
        loss = w @ (error.square().mean((1, 2)) + 2*delta.square())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
    result = {}
    for j, layer in enumerate(linear):
        result[f"{policy}.w{j}"] = layer.weight.detach().numpy().copy()
        result[f"{policy}.b{j}"] = layer.bias.detach().numpy().copy()
    return result


def fit_policy(data, policy, seed, epochs):
    """Backward induction. Future choices use that same fitted actor, never the
    best realized mask per example. The two current alternatives share a prefix.
    """
    n = len(data["obs"])
    bands = len(RATES)
    scene = np.repeat(np.arange(n), bands)
    counts = data["history"].sum(-1).reshape(-1)
    swap = np.array([s for _, _, s in BRANCHES])[scene % len(BRANCHES)]
    rates = np.tile(RATES, n)
    weights = np.where(swap, rates, 1-rates)
    success, elapsed = data["success"], data["elapsed"]
    revised = (data["revised"].astype(np.float64) @ INTENT_MASS).mean(axis=-1)
    suffix = np.broadcast_to(np.arange(MASKS), (len(scene), MASKS))
    bundle = {}
    for t in reversed(range(WINDOW)):
        k = 1 << t
        choices = np.stack((suffix[:, :k], suffix[:, k:]), -1)
        # Condition on no message having arrived at the decision. A receipt at
        # this tick already belongs to the language interlock, not the veto.
        legal = np.asarray(RECEIPTS) > t
        if legal.mean() != SURVIVAL[t]:
            raise ValueError("Unregistered receipt schedule")
        r = revised[:, :, legal].mean(-1)
        y = np.stack([arr[scene[:, None, None], choices]
                      for arr in (success, elapsed, r)], -1).reshape(-1, 2, 3)
        obs = data["obs"][scene, :k, t].reshape(-1, 3)
        active = data["eligible"][scene, :k, t].reshape(-1)
        h = np.repeat(counts, k)
        w = np.repeat(weights, k)
        batch = obs[active], h[active], y[active], w[active]
        if policy == "table":
            fitted = {"table": tabulate(*batch)}
        else:
            fitted = fit_mlp(seed, t, policy, *batch, epochs)
        for key, value in fitted.items():
            if key not in bundle:
                bundle[key] = np.zeros((WINDOW, *value.shape), np.float32)
            bundle[key][t] = value
        values = utility(evaluate(bundle, policy, t, obs, h), t)
        veto = (active & (values[:, 1] > values[:, 0])).reshape(len(scene), k)
        suffix = np.where(veto, choices[..., 1], choices[..., 0])
    return bundle


def fit_all(data, out, seeds, epochs):
    started = perf_counter()
    table = fit_policy(data, "table", 0, epochs)
    report = {"table_seconds": perf_counter()-started, "models": []}
    for seed in seeds:
        start = perf_counter()
        bundle = dict(table, seed=np.array(seed), format=np.array(FORMAT))
        for policy in FITTED:
            bundle.update(fit_policy(data, policy, seed, epochs))
        path = out / f"{seed}.npz"
        np.savez_compressed(path, **bundle)
        load_pace(path)
        report["models"].append(dict(
            seed=seed, seconds=perf_counter()-start, bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ))
        print(json.dumps(report["models"][-1]), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Two training scenes, one short fit")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = OUT/"smoke" if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    n = 2 if args.smoke else SIZES["train"]
    seeds = SEEDS[:1] if args.smoke else SEEDS
    epochs = 20 if args.smoke else EPOCHS
    start = perf_counter()
    data = collect(n, "train", *load_frozen())
    report = {
        "format": FORMAT, "smoke": args.smoke, "split": "train", "count": n,
        "masks": MASKS, "epochs": epochs, "lr": LR, "torch": torch.__version__,
        "numpy": np.__version__, "device": "cpu", "threads": torch.get_num_threads(),
        "seconds_collect": perf_counter()-start,
        "weights": {str(path.as_posix()): sha for path, sha in WEIGHTS.items()},
        "shapes": {k: list(v.shape) for k, v in data.items()},
    }
    report.update(fit_all(data, out, seeds, epochs))
    report["seconds_total"] = perf_counter()-start
    (out/"training.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
