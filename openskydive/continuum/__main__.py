"""Replay one custom order without modifying the benchmark artifacts."""

import argparse

from ..desktop.env import TASKS
from ..motor.paired import Capture
from . import OUT
from .agent import Engine
from .evaluate import run, warm
from .replay import export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=(*TASKS, "external"), default="reroute")
    parser.add_argument("--seed", type=int, default=86740)
    parser.add_argument("--layout", type=int, default=23844)
    args = parser.parse_args()
    base = OUT / "runs" / f"{args.task}-{args.seed}-{args.layout}"
    engine = Engine()
    warm(engine)
    with Capture() as env:
        run(env, engine, args.task, args.seed, args.layout, save=True, base_dir=base)
    export(base, args.seed)


if __name__ == "__main__":
    main()
