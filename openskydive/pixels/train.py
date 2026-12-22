"""Train by simulation supervision, evaluate perception on fresh artwork."""

import itertools
import json

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from .display import samples
from .net import OUT, PixelModel


def dataset(count, seed, jitter, device):
    pictures, labels = zip(*samples(count, seed, jitter))
    return torch.from_numpy(np.stack(pictures)).to(device), torch.tensor(
        labels, device=device
    )


def decisions(device):
    rows = []
    for target, place, cargo in itertools.product(range(2), range(1, 5), range(1, 5)):
        goal = 2 if cargo == target + 2 else target
        act = 4 if cargo == 4 else (3 if place == goal + 2 else goal)
        rows.append((target, place, cargo, act))
    return torch.tensor(rows, device=device).T


def main():
    torch.set_num_threads(2)
    torch.manual_seed(3201)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    model = PixelModel().to(device)
    train, labels = dataset(12288, 172, 11, device)
    test, truth = dataset(2048, 921, 17, device)
    a, b, c, task = decisions(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for step in range(700):
        ix = torch.randint(len(labels), (128,), device=device)
        y = labels[ix]
        place, cargo, exits = model.perceive(train[ix])
        loss = F.cross_entropy(place, y[:, 0]) + F.cross_entropy(cargo, y[:, 1])
        loss += F.binary_cross_entropy_with_logits(exits, y[:, 2:].float()) * 3
        loss += F.cross_entropy(model.subgoal(a, b, c), task)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 200 == 0:
            print(step, float(loss.detach()), flush=True)
    model.eval()
    with torch.no_grad():
        place, cargo, exits = model.perceive(test)
        correct = (
            torch.cat(
                [
                    place.argmax(-1, keepdim=True),
                    cargo.argmax(-1, keepdim=True),
                    (exits > 0).long(),
                ],
                -1,
            )
            == truth
        )
        results = {
            "train": len(train),
            "test": len(test),
            "steps": step + 1,
            "device": device,
            "parameters": sum(p.numel() for p in model.parameters()),
            "fields": correct.float().mean(0).tolist(),
            "exact": int(correct.all(-1).sum()),
            "task_fit": int((model.subgoal(a, b, c).argmax(1) == task).sum()),
        }
    print(results)
    save_file(model.state_dict(), OUT / "pixel.safetensors")
    (OUT / "training.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
