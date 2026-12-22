"""Cache the teacher features on training-only desktop renders."""

import numpy as np
import torch

from . import CODES, OUT
from .screens import training
from .semantic import Qwen


def main():
    torch.set_num_threads(3)
    encoder = Qwen()
    tiles = []
    for start in range(0, 640, 8):
        frames, centers = zip(*(training(i) for i in range(start, start + 8)))
        z = encoder.images([im.copy() for im in frames])
        if not start:
            print(z.shape)
        xy = torch.tensor([[c.get(k, (-1, -1)) for k in CODES + ">"] for c in centers])
        tiles.append((torch.from_numpy(np.stack(frames)), z.half().cpu(), xy))
        if start % 128 == 0:
            print(start, flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    torch.save([torch.cat(v) for v in zip(*tiles)], OUT / "train.pt")


if __name__ == "__main__":
    main()
