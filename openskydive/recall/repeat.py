"""Repeat all temporal model fits with two additional initializations on one CPU thread."""

import argparse
import json
from pathlib import Path

import torch

from ..relay import OUT as RELAY
from . import OUT, Policy, load_reader
from .delta import DeltaPolicy
from .train import bank, digest, fit

EXTRA_SEEDS = (6127, 6128)
TEMPORAL = ("gru", "transformer", "hybrid", "additive", "delta")


def network(kind):
    if kind in ("additive", "delta"):
        return DeltaPolicy(erase=kind == "delta")
    return Policy(kind)


def load_repeat(seed, reader, steps):
    folder = OUT / str(seed)
    spec = json.loads((folder / "train.json").read_text(encoding="utf8"))
    if spec["seed"] != seed or spec["reader"] != reader or spec["steps"] != steps:
        raise ValueError("training conditions differ")
    nets = {}
    for kind in TEMPORAL:
        path = folder / f"{kind}.pt"
        if digest(path) != spec["variants"][kind]["sha256"]:
            raise ValueError(f"changed checkpoint: {kind}")
        net = network(kind)
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        nets[kind] = net.eval()
    return spec, nets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, default=RELAY / "observer.pt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    first = json.loads((OUT / "train.json").read_text(encoding="utf8"))
    if digest(args.reader) != first["reader"] or first["seed"] in EXTRA_SEEDS:
        raise ValueError("reader mismatch or duplicate training seed")
    features = bank(load_reader(args.reader), 88000, 20).clone()
    for seed in EXTRA_SEEDS:
        folder = OUT / str(seed)
        folder.mkdir(exist_ok=True)
        meta = {
            "reader": first["reader"],
            "seed": seed,
            "steps": first["steps"],
            "variants": {},
        }
        for kind in TEMPORAL:
            net, trace = fit(kind, features, first["steps"], seed, factory=network)
            path = folder / f"{kind}.pt"
            torch.save(net.state_dict(), path)
            meta["variants"][kind] = {"sha256": digest(path), "trace": trace}
        (folder / "train.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    main()
