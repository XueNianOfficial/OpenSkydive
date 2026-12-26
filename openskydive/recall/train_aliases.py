"""Train variable-name memory on synthetic foregrounds, CPU only."""

import argparse
import json
from time import perf_counter

import torch
from torch.nn import functional as F

from . import OUT, WAIT
from .aliases import FIRST, LAST, VARIANTS, AliasMemory
from .train import digest

SEEDS = (7161, 7162, 7163)


def names(n, count, *, generator, test, style):
    """Stratify by position parity. Each split covers the full symbol vocabulary."""
    if len(FIRST) != 32 or len(LAST) != 32 or not 1 <= count <= 16:
        raise ValueError("expected 1 to 16 names from 32x32 vocabulary")
    if style == "random":
        ids = torch.rand(n, 512, generator=generator).argsort()[:, :count]
        a, b = ids // 16, ids % 16
    elif style in ("prefix", "suffix"):
        a = torch.randint(32, (n, 1), generator=generator).expand(-1, count)
        b = torch.rand(n, 16, generator=generator).argsort()[:, :count]
    else:
        raise ValueError("unknown style")
    b = b * 2 + (a + int(test)) % 2
    return torch.stack((b, a) if style == "suffix" else (a, b), dim=-1)


def batch(generator, style, n=32, count=6):
    symbols = names(n, count + 2, generator=generator, test=False, style=style)
    initial = symbols[:, :count]
    updates = torch.randint(count, (n, 4), generator=generator)
    writes = torch.cat((initial, initial[torch.arange(n)[:, None], updates]), 1)
    valid = torch.ones(writes.shape[:2], dtype=torch.bool)
    valid[:, count:] = torch.rand(n, 4, generator=generator) > 0.25
    apps = torch.randint(WAIT, valid.shape, generator=generator)
    targets = torch.full((n, count + 2), WAIT)
    targets[:, :count] = apps[:, :count]
    for j in range(4):
        idx = valid[:, count + j]
        targets[idx, updates[idx, j]] = apps[idx, count + j]
    return writes, F.one_hot(apps, WAIT).float(), valid, symbols, targets


def fit(kind, seed, width, steps):
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = AliasMemory(kind, width)
    opt = torch.optim.AdamW(model.parameters(), lr=0.025)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.001)
    history = []
    for i in range(steps):
        args = batch(generator, ("random", "prefix", "suffix")[i % 3])
        logits = model(*args[:-1])
        loss = F.cross_entropy(logits.transpose(1, 2), args[-1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        decay.step()
        if (i + 1) % 100 == 0 or i + 1 == steps:
            history.append([i + 1, round(loss.item(), 6)])
    return model, history


def train(width, steps):
    out = OUT / f"aliases-{width}"
    out.mkdir(parents=True, exist_ok=True)
    report = {"width": width, "steps": steps, "models": {}}
    for seed in SEEDS:
        report["models"][str(seed)] = {}
        for kind in VARIANTS:
            start = perf_counter()
            model, history = fit(kind, seed, width, steps)
            path = out / f"{seed}-{kind}.pt"
            torch.save(model.state_dict(), path)
            report["models"][str(seed)][kind] = {
                "history": history,
                "weights": digest(path),
                "params": sum(p.numel() for p in model.parameters()),
                "threshold": model.null.item(),
                "state_fp32_bytes": model.size * WAIT * 4,
            }
            print(
                width,
                seed,
                kind,
                history[-1],
                round(perf_counter() - start, 2),
                flush=True,
            )
    (out / "train.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.width, args.steps)
