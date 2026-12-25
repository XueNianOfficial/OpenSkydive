"""Train only on synthetic workstations. Keep validation seeds separate from browser trials."""

import json
import random

import numpy as np
import torch
from torch.nn import functional as F

from . import CLASSES, OUT, ROOT
from .desk import render, sample
from .model import Effect, Reader, read_grid, shrink


def examples(start, count):
    xs, ys = [], []
    for i in range(start, start + count):
        rgb, _, y = render(sample(i))
        xs.append(shrink(rgb))
        ys.append(y)
    return (
        torch.from_numpy(np.stack(xs)).cuda(),
        torch.from_numpy(np.stack(ys)).long().cuda(),
    )


def transitions(y, n, seed):
    """Supervise intent-specific postconditions, including plausible wrong windows."""
    rng = random.Random(seed)
    labels = y.cpu().flatten(1).tolist()
    pairs = []
    for _ in range(n):
        before, after = rng.randrange(len(y)), rng.randrange(len(y))
        kind = rng.randrange(3)
        labels_after = labels[after]
        state = max(labels_after) - 26
        active = next(a - 14 for a in labels_after if 14 <= a <= 25)
        goal = active if kind and rng.random() < 0.64 else rng.randrange(12)
        if state == 1:
            answer = 1
        elif state == 2:
            answer = 2
        elif kind == 0:
            answer = 0 if goal + 1 in labels_after else 2
        else:
            answer = 0 if active == goal and state == (0 if kind == 1 else 3) else 2
        pairs.append((before, after, goal, kind, answer))
    return torch.tensor(pairs, device=y.device).T


@torch.no_grad()
def infer(model, x):
    return torch.cat([model(batch) for batch in x.split(32)])


@torch.no_grad()
def stats(logits, y):
    pred = logits.argmax(1)
    return {
        "objects": int((y > 0).sum()),
        "miss": int(((pred != y) & (y > 0)).sum()),
        "extra": int(((pred != 0) & (y == 0)).sum()),
    }


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(514)
    x, y = examples(1000, 1440)
    vx, vy = examples(7000, 192)
    torch.save((x.cpu(), y.cpu(), vx.cpu(), vy.cpu()), OUT / "renders.pt")
    net = Reader().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True)
    steps = 1400
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    weights = torch.ones(CLASSES, device="cuda")
    weights[0] = 0.04
    for step in range(1, steps + 1):
        ids = torch.randint(0, len(x), (24,), device="cuda")
        xx = x[ids].float() + torch.randn_like(x[ids], dtype=torch.float32) * 3
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(net(xx), y[ids], weight=weights)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 200 == 0:
            net.eval()
            print(step, float(loss.detach()), stats(infer(net, vx), vy), flush=True)
            net.train()
    net.eval()
    dev = infer(net, vx)
    scores = read_grid(infer(net, x)).values
    vscores = read_grid(dev).values
    a, b, g, k, target = transitions(y, 32000, 711)
    judge = Effect().cuda()
    opt = torch.optim.AdamW(judge.parameters(), lr=0.006, fused=True)
    for step in range(850):
        ids = torch.randint(0, len(a), (256,), device="cuda")
        inputs = scores[torch.stack([a[ids], b[ids]])]
        inputs = (inputs + 0.055 * torch.randn_like(inputs)).clamp(0, 1)
        logits = judge(*inputs, g[ids], k[ids])
        loss = F.cross_entropy(logits, target[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    judge.eval()
    with torch.no_grad():
        a, b, g, k, target = transitions(vy, 4096, 712)
        pred = judge(vscores[a], vscores[b], g, k).argmax(1)
        table = torch.bincount(3 * target + pred, minlength=9).view(3, 3)
        report = {
            "seed": 514,
            "train_images": len(x),
            "dev_images": len(vx),
            "train_pairs": 32000,
            "dev_pairs": len(a),
            "detector": stats(dev, vy),
            "effect_confusion": table.tolist(),
            "effect_accuracy": float((pred == target).float().mean()),
        }
    print(report)
    torch.save(
        {"reader": net.cpu().state_dict(), "effect": judge.cpu().state_dict()},
        OUT / "observer.pt",
    )
    (ROOT / "research" / "relay_training.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
