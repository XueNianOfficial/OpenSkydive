"""CPU-only, matched streams across memory variants. Training labels never enter inference."""

import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..relay import APPS
from ..relay import OUT as RELAY
from ..relay.desk import render, sample
from . import KINDS, OUT, WAIT, Policy, load_reader, observe, vector


@torch.inference_mode()
def bank(reader, start, count):
    rows = []
    for seed in range(start, start + count):
        base = sample(seed)
        rows.append(
            torch.stack(
                [
                    observe(reader, render(replace(base, window=app))[0])[0]
                    for app in APPS
                ]
            )
        )
    return torch.stack(rows)


def targets(windows, events):
    """Reference simulator. Writing a bookmark never changes which role was requested."""
    batch, length = windows.shape
    labels = np.full_like(windows, WAIT)
    memory = np.full((batch, 2), WAIT)
    role = np.zeros(batch, dtype=int)
    paused = np.ones(batch, dtype=bool)
    index = np.arange(batch)
    active = np.zeros(batch, dtype=bool)
    for t in range(length):
        e = events[:, t]
        for i in (0, 1):
            write = e == i + 1
            memory[write, i] = windows[write, t]
            role[e == i + 3] = i
        choose = (e == 3) | (e == 4)
        paused[choose & ~active] = False
        active |= choose
        paused[e == 5] = True
        paused[e == 6] = False
        labels[:, t] = np.where(paused | ~active, WAIT, memory[index, role])
    return labels


def batch(rng, features, n=32, length=20):
    # Vary event placement, write order, selected role and interruptions.
    windows = rng.integers(WAIT, size=(n, length))
    layout = rng.integers(len(features), size=(n, 1))
    events = rng.choice(7, (n, length), p=[0.60, 0.09, 0.09, 0.07, 0.07, 0.04, 0.04])
    events[:, :3] = np.stack(
        [rng.integers(1, 3, n), np.zeros(n, int), rng.integers(3, 5, n)], 1
    )
    events[:, 1] = 3 - events[:, 0]
    x = vector(features[layout, windows], torch.from_numpy(events))
    return x, torch.from_numpy(targets(windows, events))


def fit(kind, features, steps, seed, *, factory=Policy):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = factory(kind)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0003)
    trace = []
    start = time.perf_counter()
    for step in range(1, steps + 1):
        x, y = batch(rng, features)
        logits, _ = net(x)
        loss = F.cross_entropy(logits.transpose(1, 2), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == steps:
            trace.append(
                [step, round(loss.item(), 5), round(time.perf_counter() - start, 2)]
            )
            print(kind, trace[-1], flush=True)
    return net, trace


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reader", type=Path, default=RELAY / "observer.pt")
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--seed", type=int, default=6126)
    args = p.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    reader = load_reader(args.reader)
    features = bank(reader, 88000, 20).clone()
    meta = {
        "reader": digest(args.reader),
        "steps": args.steps,
        "seed": args.seed,
        "variants": {},
    }
    for kind in KINDS:
        net, trace = fit(kind, features, args.steps, args.seed)
        path = OUT / f"{kind}.pt"
        torch.save(net.state_dict(), path)
        meta["variants"][kind] = {
            "parameters": sum(p.numel() for p in net.parameters()),
            "trace": trace,
            "sha256": digest(path),
        }
        (OUT / "train.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    main()
