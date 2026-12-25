"""Dense RGB visual features and a learned goal-conditioned effect classifier."""

from dataclasses import dataclass

import cv2
import torch
from torch import nn
from torch.nn import functional as F

from . import BUTTONS, CLASSES, HEIGHT, OUT, WIDTH

KINDS = ("page", "open", "save")
RESULTS = ("accept", "wait", "retry")


def shrink(rgb):
    if rgb.shape != (HEIGHT, WIDTH, 3):
        raise ValueError(rgb.shape)
    return cv2.resize(rgb, (WIDTH // 2, HEIGHT // 2), interpolation=cv2.INTER_AREA)


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        c = 3
        for d in (20, 32, 64, 96):
            for stride in (2, 1):
                layers.extend(
                    [
                        nn.Conv2d(c, d, 3, stride, 1, bias=False),
                        nn.BatchNorm2d(d),
                        nn.SiLU(),
                    ]
                )
                c = d
        self.body = nn.Sequential(*layers, nn.Conv2d(c, CLASSES, 1))

    def forward(self, x):
        return self.body(x.permute(0, 3, 1, 2).float() / 127.5 - 1)


class Effect(nn.Module):
    """Compare soft visual evidence before and after, conditioned on the action."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(15, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 3)
        )

    def forward(self, before, after, goal, kind):
        def evidence(p):
            q = goal[:, None]
            return torch.cat([p.gather(1, q), p.gather(1, q + 13), p[:, 25:29]], 1)

        return self.net(
            torch.cat(
                [evidence(before), evidence(after), F.one_hot(kind, 3).float()], 1
            )
        )


def read_grid(logits):
    # Pool across all locations. The policy never receives window bounds.
    return logits.float().softmax(1)[:, 1:].flatten(2).max(2)


@dataclass
class View:
    scores: torch.Tensor
    cells: torch.Tensor

    def locate(self, goal):
        idx = BUTTONS.index(goal)
        if self.scores[idx] < 0.50:
            idx = BUTTONS.index(">")
        if self.scores[idx] < 0.5:
            raise LookupError("no target or page button")
        row, col = divmod(int(self.cells[idx]), WIDTH // 32)
        return ("page" if idx == 12 else "open"), (32 * col + 16, 32 * row + 16)


class Vision:
    def __init__(self, device="cuda"):
        from .receipt import Receipt

        self.receipt = Receipt.load()
        ckpt = torch.load(OUT / "observer.pt", map_location="cpu", weights_only=True)
        self.reader = Reader()
        self.reader.load_state_dict(ckpt["reader"])
        self.reader.to(device, memory_format=torch.channels_last).eval()
        self.effect = Effect()
        self.effect.load_state_dict(ckpt["effect"])
        self.effect.eval()
        self.device = device
        self.stream = torch.cuda.Stream() if device == "cuda" else None

    @torch.inference_mode()
    def see(self, rgb):
        with torch.cuda.stream(self.stream):
            x = torch.from_numpy(shrink(rgb)).unsqueeze(0).to(self.device)
            scores, cells = read_grid(self.reader(x))
            return View(scores[0].cpu(), cells[0].cpu())

    @torch.inference_mode()
    def judge(self, before, after, goal, kind):
        logits = self.effect(
            before.scores[None],
            after.scores[None],
            torch.tensor([BUTTONS.index(goal)]),
            torch.tensor([KINDS.index(kind)]),
        )[0]
        return RESULTS[int(logits.argmax())], logits.softmax(0).tolist()
