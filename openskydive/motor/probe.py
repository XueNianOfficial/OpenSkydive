"""Paired one-step occlusion probe. Every query starts with the same actual RGB history."""

import json
from copy import copy

import torch

from ..encode import Encoder
from ..grounding.net import Grounder
from ..pilot.vision import Unreadable
from . import OUT, ROOT
from .agent import Agent
from .features import read_frame
from .live import load


def fork(agent, drop):
    branch = copy(agent)
    branch.memory = agent.memory.clone()
    branch.previous = agent.previous.copy()
    branch.features = agent.features.copy()
    branch.trace = []
    branch.drop = drop
    return branch


def main():
    torch.set_num_threads(2)
    encoder = Encoder()
    policy, reader = load()
    pointer = Grounder.load()
    results = []
    for name, tokens, _, _ in torch.load(OUT / "dev.pt", weights_only=True):
        path = OUT / "dev" / name
        gold = json.loads((path / "actions.json").read_text())
        agent = Agent(encoder, policy, reader, pointer)
        for i, (op, value) in enumerate(gold):
            frame = read_frame(path, i)
            if op == "type.amount":
                x, y, _ = agent.crop(frame, "stock")
                masked = frame.copy()
                masked[y + 249 : y + 510, x + 2 : x + 850] = 232
                row = {"name": name, "step": i, "expected": value}
                for key, image in (("visible", frame), ("hidden", masked)):
                    for mode, drop in (("all", None), ("current", 1)):
                        branch = fork(agent, drop)
                        try:
                            result = branch.act(image)
                        except Unreadable:
                            result = ["abstain"]
                        row[key + "_" + mode] = result
                results.append(row)
            agent.act(frame, shared=tokens[i : i + 1].to(policy.bank.device))
            if agent.trace[-1]["op"] != op:
                raise RuntimeError(f"prefix diverged {name} at {i}")
    for key in ("visible_all", "visible_current", "hidden_all", "hidden_current"):
        print(
            key,
            sum(r[key] == ["type_text", r["expected"]] for r in results),
            len(results),
        )
    (ROOT / "research" / "motor_occlusion.json").write_text(
        json.dumps(results, indent=2)
    )


if __name__ == "__main__":
    main()
