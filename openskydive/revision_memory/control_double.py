"""Secondary factorial control. Keep the original training and model files byte-identical."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .control import ControlFactory, ControlNet
from .train_control import build_training_data, digest, objective


FORMAT = "revision.memory.control.double.v1"


class DoubleAblation(ControlNet):
    def __init__(self):
        super().__init__("no_recurrence")

    def forward(self, features, commands, reference=None, state=None):
        blind = torch.cat((torch.zeros_like(commands[..., :17]), commands[..., 17:]), dim=-1)
        return super().forward(features, blind, reference, state)


def load_double_controller(path, memory=None, *, mode="neural", device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != FORMAT:
        raise ValueError("Expected a double ablation checkpoint")
    model = DoubleAblation()
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return ControlFactory(model, memory, mode, device)


def train(data, folder):
    metadata = json.loads((folder/"train.json").read_text(encoding="utf8"))
    assert data.stats == metadata["data"]
    home = Path(__file__).resolve().parent
    for filename, signature in metadata["sources"].items():
        assert digest(home/filename) == signature
    out = folder/"double.pt"
    if out.exists():
        raise FileExistsError(out)
    seed = metadata["seed"]
    assert seed in (731229, 731230, 731231)
    started = time.perf_counter()
    torch.manual_seed(seed)
    model = DoubleAblation()
    rng = torch.Generator().manual_seed(seed)
    order = torch.randint(len(data.inputs), (metadata["steps"], metadata["batch"]), generator=rng)
    optim = torch.optim.AdamW(model.parameters(), lr=.002)
    losses = []
    for ids in order:
        optim.zero_grad(set_to_none=True)
        scores, sensors, _, _ = model(data.inputs[ids], data.recorded[ids])
        loss = objective(scores, sensors, data.actions[ids], data.labels[ids])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        losses.append(float(loss.detach()))
    torch.save(dict(format=FORMAT, variant="double", seed=seed, state_dict=model.eval().state_dict()), out)
    info = dict(seed=seed, steps=len(losses), batch=metadata["batch"], source=digest(Path(__file__)),
                seconds=time.perf_counter()-started, parameters=sum(p.numel() for p in model.parameters()),
                sha256=digest(out), state_bytes=out.stat().st_size,
                loss_first_40=float(np.mean(losses[:40])), loss_last_40=float(np.mean(losses[-40:])))
    with (folder/"double.json").open("x", encoding="utf8") as fp:
        json.dump(info, fp, indent=2)
        fp.write("\n")
    print(seed, "double", len(losses), info["loss_last_40"], round(info["seconds"], 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    data = build_training_data()
    for folder in args.runs:
        train(data, folder)


if __name__ == "__main__":
    main()
