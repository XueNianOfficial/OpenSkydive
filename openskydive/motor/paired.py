"""Branch simultaneous variants on their first disagreeing primitive action."""

import base64
import json

import numpy as np
import torch
from PIL import Image

from ..desktop.env import TASKS, Desktop
from ..encode import Encoder
from ..grounding.net import Grounder
from ..pilot.vision import Unreadable
from . import OUT, ROOT
from .agent import Agent
from .evaluate import TEST, VARIANTS
from .objects import ObjectNet
from .policy import Motor


class Capture(Desktop):
    def __init__(self):
        super().__init__()
        self.capture = self._page.context.new_cdp_session(self._page)

    def png(self):
        self._check()
        return base64.b64decode(
            self.capture.send(
                "Page.captureScreenshot", {"format": "png", "optimizeForSpeed": True}
            )["data"]
        )


def paired(env, agents, task, seed, layout, external=False, save=None):
    # Agents share the frozen encoder only for an identical observation prefix.
    # Each branch owns its own neural state and sees no other agent's decisions.
    frame = env.reset(task, seed, layout=layout)
    results = []
    stack = []

    def finish(name, stop):
        score = env.score()
        row = {
            **score,
            "variant": name,
            "layout": layout,
            "external": external,
            "stop": stop,
            "complete": bool(
                score["success"]
                and stop == "stop"
                and (not external or score["rerouted"])
            ),
            "trace": agents[name].trace,
            "actions": env.actions.copy(),
        }
        results.append(row)
        if save and name == "full":
            (save / "episode.json").write_text(json.dumps(row, indent=2))

    names = list(agents)
    while True:
        groups = {}
        shared = None
        for name in names:
            if name == "full" and save:
                save.mkdir(exist_ok=True, parents=True)
                Image.fromarray(frame).save(
                    save / f"{len(agents[name].trace):03d}.png", compress_level=1
                )
            try:
                action = agents[name].act(frame, shared=shared)
                shared = agents[name].last_tokens
            except Unreadable as exc:
                finish(name, str(exc))
                continue
            if action[0] == "stop":
                finish(name, "stop")
            elif len(agents[name].trace) >= 72:
                finish(name, "budget")
            else:
                groups.setdefault(json.dumps(action), []).append(name)
        if groups:
            current, *alternatives = groups.items()
            for key, other in alternatives:
                stack.append((env.actions.copy(), key, other))
            key, names = current
        elif stack:
            prefix, key, names = stack.pop()
            env.replay(
                {"task": task, "seed": seed, "layout": layout, "actions": prefix}
            )
        else:
            break
        action = json.loads(key)
        env.perform(action)
        if (
            external
            and action[0] == "wait"
            and not env.score()["rerouted"]
            and env.score()["pending"]
        ):
            env.signal("reroute")
        frame = env.screen()
    assert len(results) == len(agents)
    print(
        task,
        seed,
        external,
        [(r["variant"], len(r["trace"]), r["complete"]) for r in results],
        flush=True,
    )
    return results


def main():
    torch.set_num_threads(2)
    backbone = Encoder()
    net = ObjectNet.load()
    pointer = Grounder.load()
    models = {v: Motor.load(v) for v in VARIANTS if v != "no_objects"}

    def new():
        return {
            v: Agent(
                backbone,
                models.get(v, models["full"]),
                net,
                pointer,
                current=v == "no_objects",
            )
            for v in VARIANTS
        }

    results = []
    with Capture() as env:
        new()["full"].act(env.reset())
        for seed, layout in TEST:
            for task in (*TASKS, "external"):
                save = OUT / "replay" / f"{task}-{seed}" if seed == TEST[0][0] else None
                results.extend(
                    paired(
                        env,
                        new(),
                        "transfer" if task == "external" else task,
                        seed,
                        layout,
                        task == "external",
                        save,
                    )
                )
                (OUT / "paired.json").write_text(json.dumps(results))
    times = [e["ms"] for r in results if r["variant"] == "full" for e in r["trace"]]
    report = {
        "decision_ms": np.percentile(times, [50, 95]).round(2).tolist(),
        "episodes": results,
    }
    (ROOT / "research" / "motor_results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
