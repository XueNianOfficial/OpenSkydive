"""External evaluator only. Agent sees RGB and text; no motion or event IDs."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from ..pixels.agent import register
from ..pixels.panel import Panel
from ..recurrent.agent import Agent as Original
from ..recurrent.agent import load_models
from ..recurrent.evaluate import episode, summarize, words
from .agent import MOVES, Agent
from .model import OUT, load_transition


class Disturbed(Panel):
    """An exit slip and dropped pickup in addition to the standard faults."""

    slipped = False
    lost_pickup = False
    pulse = False

    def click(self, xy):
        if not self.slipped and self.target(xy) in self.adj[self.pos]:
            exits = sorted(self.adj[self.pos] - {self.target(xy)})
            if exits:
                x, y = exits[0]
                self.slipped = True
                xy = (120 + (x - self.pos[0]) * 48, 120 + (y - self.pos[1]) * 48)
        if xy == (120, 120) and not self.lost_pickup:
            self.lost_pickup = True
            return
        super().click(xy)

    def screen(self):
        rgb = super().screen()
        if self.pulse and self.moves % 2:
            return np.minimum(rgb.astype(np.int16) + 16, 255).astype(np.uint8)
        return rgb


class Pulse(Disturbed):
    pulse = True


class Centered(Original):
    def displacement(self, view, *args):
        def center(x):
            return x.astype(np.float32) - x.mean(
                (2, 3), keepdims=True, dtype=np.float32
            )

        return (
            (0, 0)
            if self.previous is None
            else register(center(self.previous), center(view))
        )


def group(condition):
    mode, env_type = condition
    torch.set_num_threads(1)
    from .agent import load_models as adapted

    models, text, net = (
        (adapted() if mode.startswith("new") else load_models()),
        words(),
        load_transition(),
    )
    rows = []
    counters = Counter()

    def make_agent(*args, **kw):
        nonlocal agent
        if mode in ("original", "centered", "new_centered"):
            agent = (Original if mode == "original" else Centered)(*args, **kw)
        else:
            agent = Agent(
                *args,
                transition=net,
                correct=mode != "blind",
                sparse=mode == "new_sparse",
                **kw,
            )
        return agent

    def make_panel(*args, **kw):
        nonlocal env
        env = env_type(*args, **kw)
        return env

    for seed in (
        range(16000, 16064)
        if mode.startswith("new") and env_type != Pulse
        else range(9810, 9874)
    ):
        env = agent = None
        r = episode(
            models,
            text,
            seed,
            1,
            "three_switches",
            agent_factory=make_agent,
            panel_factory=make_panel,
            limit=160,
        )
        if hasattr(agent, "events"):
            r["observed_events"] = dict(agent.events)
            counters.update(agent.events)
        if isinstance(env, Disturbed):
            counters["slip_injected"] += int(env.slipped)
            counters["pickup_lost"] += int(env.lost_pickup)
        rows.append(r)
    key = f"{mode}_{env_type.__name__}"
    report = {**summarize(rows), "events": dict(counters)}
    (OUT / f"{key}.json").write_text(json.dumps(rows))
    print(key, report["success"], report["reasons"], dict(counters), flush=True)
    return key, report


def motion_probe():
    torch.set_num_threads(1)
    models, net = load_models(), load_transition()
    counts = Counter()
    for seed in range(15000, 15128):
        panel = Panel(seed, n=10)
        begin = panel.screen()
        p = panel.pos
        for q in sorted(panel.adj[p]):
            panel.pos = q
            a = Agent(*models, transition=net, sparse=False)
            if not a.see(begin):
                raise RuntimeError("Failed to read initial screen")
            accepted = a.see(panel.screen())
            counts["moves"] += 1
            if accepted:
                counts["correct"] += MOVES[a.last_motion] == (q[0] - p[0], q[1] - p[1])
            else:
                counts["rejected"] += 1
        panel.pos = max(panel.adj, key=lambda q: abs(q[0] - p[0]) + abs(q[1] - p[1]))
        a = Agent(*models, transition=net, sparse=False)
        if not a.see(begin):
            raise RuntimeError("Failed to read initial screen")
        counts["jumps"] += 1
        counts["jump_accepted"] += a.see(panel.screen())
    return dict(counts)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--adapted", action="store_true")
    adapted = parser.parse_args().adapted
    conditions = [
        (mode, env)
        for env in (Panel, Disturbed, Pulse)
        for mode in ("original", "predict", "blind", "centered")
        if not (
            mode == "centered" and env != Pulse or mode == "blind" and env != Disturbed
        )
    ]
    if adapted:
        conditions = [
            ("new_centered", Pulse),
            ("new_sparse", Pulse),
            ("new_dense", Disturbed),
            ("new_sparse", Disturbed),
        ]
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = dict(pool.map(group, conditions))
    if not adapted:
        results["motion"] = motion_probe()
        print(results["motion"])
    (OUT / ("adapted.json" if adapted else "evaluation.json")).write_text(
        json.dumps(results, indent=2)
    )
