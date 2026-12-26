"""Read the reviewed Recall CPU checkpoints and identify their training conditions."""

from types import SimpleNamespace

import torch

from ..paired.evidence import digest, load, require
from ..recall import OUT as RECALL
from ..recall import Policy, observe
from ..recall.delta import DeltaPolicy
from ..relay import CLASSES, OUT
from ..relay.model import View, Vision
from . import POLICIES


class CPUVision(Vision):
    """Use Recall's CPU Reader call. Entering torch.cuda.stream(None) can initialize CUDA."""

    @torch.inference_mode()
    def see(self, rgb):
        return View(*observe(self.reader, rgb))


def cpu_models(folder=RECALL):
    """Load only weights. Each model uses the same frozen reader and the same event stream."""
    training = load(folder / "train.json")
    reference = {k: training[k] for k in ("reader", "steps", "seed")}
    require(
        reference["reader"] == digest(OUT / "observer.pt"), "Relay observer mismatch"
    )
    weights = {"receipt": digest(OUT / "receipt.pt")}
    nets = {}
    for kind in (*POLICIES, "gate"):
        path = folder / (kind + ".pt")
        weights[kind] = digest(path)
        if kind == "gate":
            net = torch.nn.Linear(CLASSES - 1, 2)
            expected = load(folder / "silent.json")["gate"]
        elif kind in ("delta", "additive"):
            info = load(path.with_suffix(".json"))
            require(
                all(info[k] == v for k, v in reference.items()),
                "training setup changed",
            )
            net = DeltaPolicy(erase=kind == "delta")
            expected = info["sha256"]
        else:
            net = Policy(kind)
            expected = training["variants"][kind]["sha256"]
        require(weights[kind] == expected, f"checkpoint mismatch: {kind}")
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        nets[kind] = net.eval().requires_grad_(False)
    meta = {"training": reference, "weights": weights}
    return SimpleNamespace(nets=nets, vision=CPUVision(device="cpu"), meta=meta)
