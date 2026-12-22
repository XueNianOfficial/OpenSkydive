"""Adapt only the local CNN to changes in screen exposure."""

import json

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from ..pixels.agent import load_models
from ..pixels.train import dataset
from .model import OUT


@torch.no_grad()
def quality(net, tiles, truth):
    result = {}
    for delta in (0, 16, -16, 24):
        x = (tiles.int() + delta).clamp(0, 255)
        roles, cargo, ports = net.perceive(x)
        ok = (
            torch.cat(
                (
                    roles.argmax(-1, keepdim=True),
                    cargo.argmax(-1, keepdim=True),
                    (ports > 0).long(),
                ),
                -1,
            )
            == truth
        )
        result[delta] = {
            "n": len(x),
            "exact": int(ok.all(-1).sum()),
            "bad_ports": int((~ok[:, 2:]).sum()),
            "bad_role": int((~ok[:, 0]).sum()),
            "bad_inventory": int((~ok[:, 1]).sum()),
        }
    return result


def main():
    torch.manual_seed(6252)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vision = load_models()[0].to(device)
    images, labels = dataset(12288, 15283, 14, device)
    test, truth = dataset(4096, 15712, 17, device)
    before = quality(vision, test, truth)
    opt = torch.optim.AdamW(vision.parameters(), lr=0.00035)
    for i in range(550):
        ix = torch.randint(len(images), (128,), device=device)
        x = images[ix].float()
        offset = torch.randint(-25, 26, (128, 1, 1, 1), device=device)
        y = labels[ix]
        r, c, p = vision.perceive((x + offset).clamp(0, 255))
        loss = (
            F.cross_entropy(r, y[:, 0])
            + F.cross_entropy(c, y[:, 1])
            + 3 * F.binary_cross_entropy_with_logits(p, y[:, 2:].float())
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    report = {
        "before": before,
        "after": quality(vision, test, truth),
        "seed": 6252,
        "steps": i + 1,
    }
    OUT.mkdir(exist_ok=True, parents=True)
    save_file(vision.state_dict(), OUT / "adapted.safetensors")
    print(report)
    (OUT / "adaptation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
