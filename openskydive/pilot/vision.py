"""Pure screenshot transforms and frozen local Qwen vision features."""

import numpy as np
from PIL import Image

from . import OUT


class Unreadable(ValueError):
    pass


class Panels:
    def __init__(self):
        with np.load(OUT / "font.npz") as saved:
            self.templates = dict(saved)

    def locate(self, frame, app):
        icon = self.templates[app]
        roi = frame[65:245, :1050]
        # Match four color samples, then verify the entire icon.
        mask = np.ones((roi.shape[0] - 28, roi.shape[1] - 29), bool)
        for j, i, c in ((3, 6, 0), (6, 3, 1), (24, 19, 2), (15, 25, 0)):
            v = roi[j : j + len(mask), i : i + mask.shape[1], c].astype(np.int16)
            mask &= abs(v - int(icon[j, i, c])) <= 5
        ys, xs = np.nonzero(mask)
        if len(ys):
            errors = np.array(
                [
                    abs(roi[y : y + 28, x : x + 29].astype(np.int16) - icon).mean()
                    for y, x in zip(ys, xs)
                ]
            )
            best = errors.argmin()
            if errors[best] < 5:
                return int(xs[best]) - 20, int(ys[best]) + 65 - 13
        raise Unreadable("missing window: " + app)

    def view(self, frame):
        screen = Image.fromarray(frame)
        canvas = Image.new("RGB", (384, 384), "white")
        canvas.paste(screen.crop((0, 54, 1440, 886)).resize((384, 192)), (0, 0))
        canvas.paste(screen.crop((455, 280, 985, 660)).resize((384, 96)), (0, 192))
        try:
            x, y = self.locate(frame, "mail")
            canvas.paste(
                screen.crop((x + 18, y + 58, x + 228, y + 158)).resize((192, 96)),
                (0, 288),
            )
        except Unreadable:
            pass
        canvas.paste(screen.crop((604, 712, 836, 804)).resize((192, 96)), (192, 288))
        return canvas


def meter(frame):
    # Retain the four-pixel status line lost when resizing for Qwen.
    line = frame[782:786, 664:776].astype(np.int16)
    distance = np.minimum(
        abs(line - [21, 46, 71]).sum(-1), abs(line - [70, 224, 197]).sum(-1)
    )
    return np.pad(
        np.where(distance <= 4, 1.0, -1.0).flatten(), (0, 2560 - distance.size)
    ).astype("float32")


def augment(tokens, frames):
    import torch

    line = torch.from_numpy(np.stack([meter(frame) for frame in frames])).to(
        tokens.device
    )
    return torch.cat([tokens.float(), line[:, None]], 1)


def encode(backbone, images):
    import torch

    z = backbone.images(images)
    if z.shape[1:3] != (12, 12):
        raise ValueError(z.shape)
    # Preserve separate scene, modal, message and in-flight visual regions.
    return torch.stack(
        [
            part.mean((1, 2))
            for part in (
                z[:, :6],
                z[:, 6:9, :6],
                z[:, 6:9, 6:],
                z[:, 9:, :6],
                z[:, 9:, 6:],
            )
        ],
        1,
    )


def main():
    import json

    import torch

    from ..encode import Encoder
    from . import ACTIONS

    torch.set_num_threads(2)
    eye = Panels()
    model = Encoder()
    episodes = []
    for index in sorted((OUT / "train").glob("*/labels.json")):
        actions = [ACTIONS.index(x) for x in json.loads(index.read_text())]
        frames = []
        for i in range(len(actions)):
            with Image.open(index.parent / f"{i:02d}.png") as im:
                frames.append(np.array(im.convert("RGB")))
        views = [eye.view(f) for f in frames]
        x = augment(
            torch.cat(
                [encode(model, views[j : j + 8]).cpu() for j in range(0, len(views), 8)]
            ),
            frames,
        )
        episodes.append((index.parent.name, x, torch.tensor(actions)))
        print(index.parent.name, x.shape, flush=True)
    torch.save(episodes, OUT / "features.pt")


if __name__ == "__main__":
    main()
