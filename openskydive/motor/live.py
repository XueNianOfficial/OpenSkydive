"""Final joint checkpoint and individual object retention tests on new orders."""

import json

import numpy as np
import torch

from ..desktop.env import TASKS
from ..encode import Encoder
from ..grounding.net import Grounder
from . import OUT, ROOT
from .agent import Agent
from .objects import ObjectNet
from .paired import Capture, paired
from .policy import Motor

FRESH = ((31184, 592703), (68215, 45081))


def load(device="cuda"):
    ckpt = torch.load(OUT / "joint.pt", map_location="cpu", weights_only=True)
    model = Motor(ckpt["actor"]["bank"])
    model.load_state_dict(ckpt["actor"])
    net = ObjectNet()
    net.load_state_dict(ckpt["objects"])
    return model.to(device).eval(), net.to(device).eval()


def main():
    torch.set_num_threads(2)
    encoder = Encoder()
    policy, net = load()
    pointer = Grounder.load()

    def fresh():
        return {
            key: Agent(encoder, policy, net, pointer, drop=index)
            for key, index in (
                ("full", None),
                ("no_order", 0),
                ("no_inventory", 1),
                ("no_seal", 2),
            )
        }

    results = []
    with Capture() as env:
        fresh()["full"].act(env.reset())
        for seed, layout in FRESH:
            for task in (*TASKS, "external"):
                save = OUT / "live" / f"{task}-{seed}" if seed == FRESH[0][0] else None
                results.extend(
                    paired(
                        env,
                        fresh(),
                        "transfer" if task == "external" else task,
                        seed,
                        layout,
                        task == "external",
                        save,
                    )
                )
                (OUT / "retention.json").write_text(json.dumps(results))
    times = [v["ms"] for r in results if r["variant"] == "full" for v in r["trace"]]
    (ROOT / "research" / "motor_joint.json").write_text(
        json.dumps(
            {
                "decision_ms": np.percentile(times, [50, 95]).round(2).tolist(),
                "episodes": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
