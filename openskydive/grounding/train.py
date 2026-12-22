"""Fit dense spatial classifiers using privileged rectangles on training layouts only."""

import json
from collections import Counter

import numpy as np
import torch
from PIL import Image

from . import OUT, ROLES
from .net import STEP, Grounder, heatmaps, predict

H, W = 688, 864


def dataset(part):
    folder = OUT / part
    meta = json.loads((folder / "labels.json").read_text())
    images = torch.full(
        (len(meta), H + 16, W + 16, 3), 245, dtype=torch.uint8, device="cuda"
    )
    xy = torch.full((len(meta), len(ROLES), 5, 2), -1000, dtype=torch.long)
    for i, row in enumerate(meta):
        with Image.open(folder / row["name"]) as im:
            a = torch.from_numpy(np.array(im.convert("RGB")))
        images[i, 8 : 8 + a.shape[0], 8 : 8 + a.shape[1]] = a
        for name, boxes in row["targets"].items():
            for k, (x, y, w, h) in enumerate(boxes[:5]):
                xy[i, ROLES.index(name), k] = torch.tensor([x + w // 2, y + h // 2])
    return meta, images, xy.cuda()


def objective(scores, xy):
    # Each visible instance gets a target. Background-only channels get a null class.
    b, c, h, w = scores.shape
    valid = xy[..., 0] >= 0
    centers = xy // STEP
    ids = centers[..., 1] * w + centers[..., 0]
    scores = scores.flatten(2)
    background = scores.new_full((b, c, 1), 9.0)
    logits = torch.cat([scores, background], -1).log_softmax(-1)
    token = logits.gather(-1, ids.clamp(min=0, max=h * w - 1))
    pos = -(token * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    return torch.where(valid.any(-1), pos, -0.12 * logits[:, :, -1]).sum(1).mean()


@torch.inference_mode()
def check(model, part="check", verbose=True):
    meta, images, _ = dataset(part)
    counts = Counter()
    misses = Counter()
    examples = []
    model.eval()
    for start in range(0, len(meta), 8):
        logits = model(images[start : start + 8, 8 : 8 + H, 8 : 8 + W]).cpu()
        for planes, row in zip(logits, meta[start : start + 8]):
            if row["kind"] == "desk":
                i = start + meta[start : start + 8].index(row)
                planes = heatmaps(
                    model, images[i : i + 1, 8 : 8 + H, 8 : 8 + W], "desk"
                )[0].cpu()
            for name, boxes in row["targets"].items():
                for box in boxes:
                    x, y, w, h = box
                    px, py, value = predict(
                        planes,
                        name,
                        y + h // 2 if len(boxes) > 1 or name == "lot" else None,
                    )
                    counts[name] += 1
                    if not (x <= px < x + w and y <= py < y + h):
                        misses[name] += 1
                        examples.append([row["name"], name, box, [px, py, value]])
    print(part, sum(counts.values()), "misses", dict(misses), flush=True)
    if verbose:
        print(examples[:10], flush=True)
    return {
        "part": part,
        "counts": dict(counts),
        "misses": dict(misses),
        "examples": examples,
    }


def main():
    torch.manual_seed(905)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    meta, images, labels = dataset("train")
    model = Grounder().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, fused=True)
    steps = 920
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.003, total_steps=steps, pct_start=0.09
    )
    print("train", len(meta), flush=True)
    for step in range(steps):
        idx = torch.randint(len(meta), (8,), device="cuda")
        x, y = step % 4, (step // 4) % 4
        batch = images[idx, 8 - y : 8 - y + H, 8 - x : 8 - x + W]
        targets = labels[idx] + labels.new_tensor((x, y))
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(batch)
        loss = objective(z, targets)
        loss.backward()
        opt.step()
        schedule.step()
        if (step + 1) % 100 == 0:
            print(step + 1, round(loss.item(), 3), flush=True)
    torch.save(model.state_dict(), OUT / "pointer.pt")
    report = check(model)
    (OUT / "validation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
