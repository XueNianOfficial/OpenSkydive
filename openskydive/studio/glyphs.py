"""Render training-only character examples. No font access at inference."""

import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

from . import OUT
from .vision import ALPHABET, Glyph, normalize


def main():
    torch.set_num_threads(2)
    torch.manual_seed(120)
    rng = random.Random(53)
    fonts = Path(os.environ["WINDIR"]) / "Fonts"
    samples = []
    labels = []
    for size in range(17, 29):
        f = ImageFont.truetype(str(fonts / "consolab.ttf"), size)
        for i, c in enumerate(ALPHABET):
            for _ in range(12):
                im = Image.new("L", (48, 48))
                ImageDraw.Draw(im).text(
                    (8 + rng.random(), 5 + rng.random()), c, font=f, fill=255
                )
                ink = np.asarray(im)
                ink = cv2.GaussianBlur(ink, (3, 3), rng.uniform(0.1, 0.7))
                samples.append(
                    normalize((ink > rng.randrange(85, 180)).astype(np.uint8) * 255)
                )
                labels.append(i)
    x = torch.from_numpy(np.stack(samples)).cuda()[:, None]
    y = torch.tensor(labels, device="cuda")
    net = Glyph().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True)
    for i in range(420):
        ix = torch.randint(len(x), (256,), device="cuda")
        loss = F.cross_entropy(net(x[ix]), y[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    OUT.mkdir(exist_ok=True, parents=True)
    print("glyph training loss", loss.item())
    torch.save(net.cpu().state_dict(), OUT / "glyph.pt")


if __name__ == "__main__":
    main()
