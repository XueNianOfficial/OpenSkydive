"""Cache frozen visual features on the pre-action frames."""

import json

import numpy as np
import torch
from PIL import Image

from ..encode import Encoder
from ..pilot import OUT as PREVIOUS
from ..pilot.vision import Panels, augment, encode
from . import ACTIONS, OUT


class Windows(Panels):
    def __init__(self):
        # Only title-bar icons for panel registration, never digit or text templates.
        with np.load(OUT / "icons.npz") as saved:
            self.templates = dict(saved)


def read_frame(path, i):
    with Image.open(path / f"{i:03d}.png") as im:
        return np.array(im.convert("RGB"))


def main():
    with np.load(PREVIOUS / "font.npz") as saved:
        np.savez(
            OUT / "icons.npz",
            **{k: saved[k] for k in ("mail", "desk", "files", "stock")},
        )
    torch.set_num_threads(3)
    model = Encoder()
    eye = Windows()
    for part in ["train", "dev"]:
        records = []
        for p in sorted((OUT / part).glob("*/actions.json")):
            actions = json.loads(p.read_text())
            features = []
            for offset in range(0, len(actions), 12):
                frames = [
                    read_frame(p.parent, i)
                    for i in range(offset, min(offset + 12, len(actions)))
                ]
                batch = encode(model, [eye.view(frame) for frame in frames])
                features.append(augment(batch, frames).cpu())
            y = torch.tensor([ACTIONS.index(k) for k, v in actions])
            # Auxiliary gate supervision is confined to training, inferred from object visibility in demos.
            writes = torch.tensor(
                [
                    [
                        i == 0 or actions[i - 1][0] == "mail",
                        k == "lot",
                        i > 0 and actions[i - 1][0] == "read",
                    ]
                    for i, (k, _) in enumerate(actions)
                ]
            ).float()
            records.append((p.parent.name, torch.cat(features), y, writes))
            print(part, p.parent.name, len(y), flush=True)
        torch.save(records, OUT / f"{part}.pt")


if __name__ == "__main__":
    main()
