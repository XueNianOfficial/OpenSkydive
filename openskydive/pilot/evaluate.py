"""Closed-loop benchmark. The policy gets only pixels and a restricted actuator."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from ..desktop.env import TASKS, Desktop
from ..encode import Encoder
from . import OUT, ROOT
from .agent import Pilot
from .model import Controller
from .vision import Unreadable


def run(env, backbone, model, task, seed, stride, mode, save=None):
    agent = Pilot(backbone, model, stride=stride, forget=mode == "no_memory")
    frame = env.reset(task, seed)
    issued = False
    reason = "budget"
    t = perf_counter()
    for i in range(45):
        if save:
            save.mkdir(exist_ok=True, parents=True)
            Image.fromarray(frame).save(save / f"{i:02d}.png")
        skill = agent.decide(frame)
        if skill == "done":
            reason = "done"
            break
        if len(agent.log) >= 6 and len({item["skill"] for item in agent.log[-6:]}) == 1:
            reason = "repetition"
            break
        try:
            agent.execute(skill, frame, env.screen, env.perform)
        except Unreadable as exc:
            reason = str(exc)
            break
        if (
            mode == "interrupt"
            and not issued
            and skill == "poll"
            and env.score()["pending"]
            and stride >= 740
        ):
            env.signal("reroute")
            issued = True
        frame = env.screen()
    record = {
        **env.score(),
        "mode": mode,
        "stride": stride,
        "issued": issued,
        "stop": reason,
        "wall_s": round(perf_counter() - t, 3),
        "trace": agent.log,
        "actions": env.actions,
    }
    if save:
        (save / "episode.json").write_text(json.dumps(record, indent=2))
    print(
        task,
        seed,
        mode,
        record["success"],
        reason,
        " ".join(a["skill"] for a in agent.log),
        flush=True,
    )
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    backbone = Encoder()
    model = Controller.load()
    episodes = []
    with Desktop() as env:
        Pilot(backbone, model).decide(env.reset())
        seeds = (
            [(9057, 600), (66901, 950)]
            if args.dev
            else [(51013, 600), (18402, 950), (25091, 800), (70023, 550)]
        )
        for seed, stride in seeds:
            for task in TASKS:
                directory = (
                    OUT / ("dev" if args.dev else "live") / f"{task}-{seed}"
                    if args.dev or seed == seeds[0][0]
                    else None
                )
                episodes.append(
                    run(env, backbone, model, task, seed, stride, "full", directory)
                )
        if not args.dev:
            for (seed, _), stride in zip(seeds, (800, 950, 1200, 1650)):
                episodes.append(
                    run(env, backbone, model, "transfer", seed, stride, "interrupt")
                )
            for seed, stride in seeds:
                for task in TASKS:
                    episodes.append(
                        run(env, backbone, model, task, seed, stride, "no_memory")
                    )
    times = [item["ms"] for e in episodes if e["mode"] == "full" for item in e["trace"]]
    result = {
        "device": torch.cuda.get_device_name(),
        "decision_ms": dict(
            zip(("p50", "p95"), np.percentile(times, [50, 95]).round(2))
        ),
        "episodes": episodes,
    }
    path = OUT / "dev.json" if args.dev else ROOT / "research" / "pilot_results.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result["decision_ms"])


if __name__ == "__main__":
    main()
