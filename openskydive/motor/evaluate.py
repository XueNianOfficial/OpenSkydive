"""Paired live tests. Each action is followed by a new observation."""

import json

import torch
from PIL import Image

from ..desktop.env import TASKS, Desktop
from ..encode import Encoder
from ..grounding.net import Grounder
from ..pilot.vision import Unreadable
from . import OUT
from .agent import Agent
from .objects import ObjectNet
from .policy import Motor
from .teach import DEV

TEST = ((38473, 48373), (72486, 67343), (14809, 552201))
VARIANTS = ("full", "no_objects", "no_gru", "no_attention", "local")


def run(env, agent, task, seed, layout, variant, save=None, external=False):
    frame = env.reset(task, seed, layout=layout)
    stop = "budget"
    injected = False
    for i in range(72):
        if save:
            save.mkdir(exist_ok=True, parents=True)
            Image.fromarray(frame).save(save / f"{i:03d}.png", compress_level=1)
        try:
            action = agent.act(frame)
        except Unreadable as exc:
            stop = str(exc)
            break
        if action == ["stop"]:
            stop = "stop"
            break
        env.perform(action)
        if external and not injected and action[0] == "wait" and env.score()["pending"]:
            env.signal("reroute")
            injected = True
        frame = env.screen()
    score = env.score()
    result = {
        **score,
        "layout": layout,
        "variant": variant,
        "stop": stop,
        "trace": agent.trace,
        "external": external,
        "injected": injected,
        "complete": score["success"] and stop == "stop" and (not external or injected),
        "actions": env.actions,
    }
    if save:
        (save / "episode.json").write_text(json.dumps(result, indent=2))
    print(
        seed,
        task,
        variant,
        result["complete"],
        i + 1,
        stop,
        score["errors"],
        flush=True,
    )
    if not result["complete"]:
        print(
            "  ",
            [t["action"] for t in agent.trace if t["action"][0] == "type_text"],
            [t["op"] for t in agent.trace[-7:]],
            flush=True,
        )
    return result


def main():
    """Development smoke tests. Use motor.paired for the full ablations."""
    torch.set_num_threads(2)
    backbone = Encoder()
    net = ObjectNet.load()
    pointer = Grounder.load()
    policy = Motor.load()
    results = []
    with Desktop() as env:
        Agent(backbone, policy, net, pointer).act(env.reset())
        for seed, layout in DEV:
            for task in TASKS:
                agent = Agent(backbone, policy, net, pointer)
                save = OUT / "debug" / f"{task}-{seed}"
                results.append(run(env, agent, task, seed, layout, "full", save))
    (OUT / "development.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main()
