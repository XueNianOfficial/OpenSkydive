"""Use exactly the original Recall batches, training length and update budget."""

import argparse
import json
from pathlib import Path

import torch

from ..relay import OUT as RELAY
from . import OUT, load_reader
from .delta import DeltaPolicy
from .train import bank, digest, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, default=RELAY / "observer.pt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    meta = json.loads((OUT / "train.json").read_text(encoding="utf8"))
    if digest(args.reader) != meta["reader"]:
        raise ValueError("reader mismatch")
    features = bank(load_reader(args.reader), 88000, 20).clone()
    for kind in ("delta", "additive"):
        net, trace = fit(
            kind,
            features,
            meta["steps"],
            meta["seed"],
            factory=lambda name: DeltaPolicy(erase=name == "delta"),
        )
        path = OUT / f"{kind}.pt"
        torch.save(net.state_dict(), path)
        result = {
            "reader": meta["reader"],
            "seed": meta["seed"],
            "steps": meta["steps"],
            "trace": trace,
            "sha256": digest(path),
            "parameters": sum(p.numel() for p in net.parameters()),
        }
        (OUT / f"{kind}.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    main()
