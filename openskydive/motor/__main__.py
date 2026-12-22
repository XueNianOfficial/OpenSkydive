"""Run a single local desktop task with the joint policy."""

import argparse

import torch

from ..desktop.env import TASKS, Desktop
from ..encode import Encoder
from ..grounding.net import Grounder
from . import OUT
from .agent import Agent
from .evaluate import run
from .live import load
from .replay import main as viewer


def main():
    parser = argparse.ArgumentParser(
        description="Run the joint policy on the simulated desktop only."
    )
    parser.add_argument("--task", choices=TASKS, default="split")
    parser.add_argument("--seed", type=int, default=31184)
    parser.add_argument("--layout", type=int, default=592703)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, reader = load()
    agent = Agent(Encoder(), model, reader, Grounder.load())
    folder = OUT / "runs" / f"{args.task}-{args.seed}-{args.layout}"
    with Desktop() as env:
        result = run(
            env, agent, args.task, args.seed, args.layout, "full", folder / "frames"
        )
    if agent.trace:
        viewer(folder)
        print(folder / "index.html")
    if not result["complete"]:
        raise SystemExit("Not completed: " + result["stop"])


if __name__ == "__main__":
    main()
