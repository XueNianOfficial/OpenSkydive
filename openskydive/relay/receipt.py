"""Detect changes to the visible draft across a save without reading characters."""

import json
import random
from dataclasses import replace

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import HEIGHT, OUT, ROOT, WIDTH
from .desk import render, sample


def gray(rgb):
    return cv2.resize(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
        (WIDTH // 4, HEIGHT // 4),
        interpolation=cv2.INTER_AREA,
    )


class Receipt(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        c = 3
        for d in (12, 24, 32, 48):
            layers.extend(
                [nn.Conv2d(c, d, 3, 2, 1, bias=False), nn.BatchNorm2d(d), nn.SiLU()]
            )
            c = d
        self.net = nn.Sequential(*layers, nn.Conv2d(c, 1, 1), nn.AdaptiveMaxPool2d(1))

    def forward(self, x):
        x = x.float() / 255
        delta = (x[:, 0:1] - x[:, 1:2]).abs()
        return self.net(torch.cat((x, delta), 1)).flatten()

    @torch.inference_mode()
    def changed(self, before, after):
        x = torch.from_numpy(np.stack([gray(before), gray(after)]))
        return float(self(x[None]).sigmoid()[0])

    @classmethod
    def load(cls):
        model = cls()
        model.load_state_dict(
            torch.load(OUT / "receipt.pt", map_location="cpu", weights_only=True)
        )
        return model.eval()


def data(start, n):
    pairs = []
    labels = []
    rng = random.Random(start)
    chars = "0123456789ABCDEF工程日报出差提醒整理任务备忘联系会务组进度"

    def screen(s):
        rgb = render(s)[0]
        buf = cv2.imencode(
            ".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, rng.randint(85, 99)]
        )[1]
        return gray(cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1])

    for seed in range(start, start + n):
        text = "".join(rng.choices(chars, k=rng.randint(3, 14)))
        scene = replace(sample(seed), note=text, status="ready")
        change = seed % 2 == 1
        if change:
            j = rng.randrange(len(text))
            text = rng.choice(
                [
                    text[:-1],
                    text[:j] + rng.choice(chars.replace(text[j], "")) + text[j + 1 :],
                    "".join(rng.choices(chars, k=6)),
                ]
            )
        result = replace(scene, note=text, status="saved", tick=scene.tick + 1)
        pairs.append(np.stack([screen(scene), screen(result)]))
        labels.append(change)
    return torch.from_numpy(np.stack(pairs)).cuda(), torch.tensor(
        labels, device="cuda"
    ).float()


def main():
    torch.set_num_threads(1)
    torch.manual_seed(988)
    OUT.mkdir(exist_ok=True, parents=True)
    x, y = data(8500, 800)
    dev, truth = data(9600, 160)
    net = Receipt().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 700)
    for _ in range(700):
        ix = torch.randint(0, len(x), (32,), device="cuda")
        loss = F.binary_cross_entropy_with_logits(net(x[ix]), y[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
    net.eval()
    with torch.no_grad():
        pred = torch.cat([net(b) for b in dev.split(32)]) > 0
        table = torch.bincount(2 * truth.long() + pred.long(), minlength=4).view(2, 2)
    report = {
        "training": len(x),
        "validation": len(dev),
        "unchanged_changed": table.tolist(),
    }
    torch.save(net.cpu().state_dict(), OUT / "receipt.pt")
    (ROOT / "research" / "relay_receipt.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(report)


if __name__ == "__main__":
    main()
