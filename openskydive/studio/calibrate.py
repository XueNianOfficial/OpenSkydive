"""Fine tune a single glyph classifier on rendered, compressed training frames."""

import asyncio

import numpy as np
import torch
from torch.nn import functional as F

from . import OUT
from .arena import board, reset, scene
from .capture import now
from .vision import ALPHABET, Discover, propose


async def main():
    torch.set_num_threads(2)
    torch.manual_seed(120)
    x = []
    y = []
    async with board() as (page, feed):
        for seed in range(1000, 1160):
            cards = scene(seed, 12)
            await reset(page, cards, "CALIBRATION")
            frame = await feed.get(after=now())
            for (u, v, w, h), _, glyphs in propose(frame.rgb):
                nearest = min(
                    cards,
                    key=lambda c: (
                        abs(c["x"] - u - w / 2) + abs(c["y"] + 60 - v - h / 2)
                    ),
                )
                if len(nearest["label"]) == len(glyphs):
                    x.extend(glyphs)
                    y.extend(ALPHABET.index(c) for c in nearest["label"])
    values = torch.from_numpy(np.stack(x))[:, None].cuda()
    labels = torch.tensor(y, device="cuda")
    net = Discover().net.train().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0008, fused=True)
    for i in range(280):
        ix = torch.randint(len(x), (192,), device="cuda")
        loss = F.cross_entropy(net(values[ix]), labels[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    print(len(x), "glyphs", loss.item())
    torch.save(net.cpu().state_dict(), OUT / "glyph.pt")


if __name__ == "__main__":
    asyncio.run(main())
