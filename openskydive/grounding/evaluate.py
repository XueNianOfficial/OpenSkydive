"""Paired full-episode tests. DOM labels are never queried by either pilot."""

import argparse
import json

import numpy as np
import torch

from ..desktop.env import TASKS, Desktop
from ..encode import Encoder
from ..pilot.agent import Pilot
from ..pilot.model import Controller
from ..pilot.vision import Unreadable
from . import OUT, ROOT
from .agent import VisualPilot
from .net import Grounder

DEV = ((9057, 5420), (66901, 23907))
TEST = ((95431, 8016), (17342, 40651), (59316, 77164), (2741, 99437))


def rollout(
    env, agent, task, seed, layout, *, capture=None, interrupt=False, message=None
):
    frame = env.reset(task, seed, layout=layout)
    images = []
    issued = False
    reason = "budget"

    def screen():
        nonlocal frame
        frame = env.screen()
        return frame

    def perform(action):
        if capture and action[0] == "click":
            images.append(frame)
        env.perform(action)

    for _ in range(45):
        skill = agent.decide(frame)
        if skill == "done":
            reason = "done"
            break
        if len(agent.log) >= 6 and len({e["skill"] for e in agent.log[-6:]}) == 1:
            reason = "repetition"
            break
        try:
            agent.execute(skill, frame, screen, perform)
        except Unreadable as e:
            reason = str(e)
            break
        if interrupt and not issued and skill == "poll" and env.score()["pending"]:
            if message is None:
                env.signal("reroute")
            else:
                message(env)
            issued = True
        screen()
    points = getattr(agent, "points", [])
    row = {
        **env.score(),
        "executor": type(agent).__name__,
        "layout": layout,
        "stop": reason,
        "external": issued,
        "stride": agent.stride,
        "skills": [z["skill"] for z in agent.log],
        "points": points,
        "actions": env.actions,
    }
    if capture:
        from PIL import Image

        capture.mkdir(exist_ok=True, parents=True)
        for i, rgb in enumerate(images):
            Image.fromarray(rgb).save(capture / f"{i:02d}.png", compress_level=1)
        (capture / "trace.json").write_text(json.dumps(row, indent=2))
    print(
        seed,
        layout,
        task,
        type(agent).__name__,
        row["success"],
        reason,
        len(points),
        "" if row["success"] else row["skills"][-6:],
        flush=True,
    )
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    backbone = Encoder()
    model = Controller.load()
    pointer = Grounder.load()
    cases = DEV if args.dev else TEST
    rows = []
    with Desktop() as env:
        for i, (seed, layout) in enumerate(cases):
            for task in TASKS:
                agent = VisualPilot(
                    backbone, model, pointer, stride=600 if i % 2 == 0 else 950
                )
                save = (
                    OUT / ("dev" if args.dev else "replay") / f"{task}-{seed}"
                    if args.dev or i == 0
                    else None
                )
                rows.append(rollout(env, agent, task, seed, layout, capture=save))
        if not args.dev:
            for seed, layout in cases:
                agent = VisualPilot(backbone, model, pointer, stride=900)
                rows.append(
                    rollout(env, agent, "transfer", seed, layout, interrupt=True)
                )
            for i, (seed, layout) in enumerate(cases):
                for task in TASKS:
                    agent = Pilot(backbone, model, stride=600 if i % 2 == 0 else 950)
                    rows.append(rollout(env, agent, task, seed, layout))
    times = [p["ms"] for r in rows[: len(cases) * 4] for p in r["points"]]
    report = {
        "location_ms": np.percentile(times, [50, 95]).round(2).tolist(),
        "results": rows,
    }
    path = (
        OUT / "dev.json" if args.dev else ROOT / "research" / "grounding_results.json"
    )
    path.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
