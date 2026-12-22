"""Identical ending screens, swapped stations. Probe the first action only."""

import itertools
import json
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from safetensors.torch import load_file

from ..pixels.evaluate import Panel, words
from .agent import CENTER, Agent, load_models
from .model import OUT

DELAYS = (0, 32, 128, 256, 512)


def corridor(seed, swap):
    env = Panel(seed, n=9)
    env.pos = env.start = (4, 4)
    env.adj = {}
    for line in [[(x, 4) for x in range(9)], [(4, y) for y in range(4, 9)]]:
        for p, q in itertools.pairwise(line):
            env.adj.setdefault(p, set()).add(q)
            env.adj.setdefault(q, set()).add(p)
    env.roles = {(1, 4): 2 + swap, (7, 4): 3 - swap, (4, 8): 4}
    return env


def screens(seed, swap):
    env = corridor(seed, swap)
    rng = random.Random(seed)
    # A scripted camera tour, followed by excursions down a third arm.
    # Neither station is visible from any point on that arm.
    path = [(-1, 0)] * 3 + [(1, 0)] * 6 + [(-1, 0)] * 3
    for dx, dy in [(0, 0)] + path:
        if dx:
            env.click((120 + dx * 48, 120 + dy * 48))
        yield None, env.screen()
    yield 0, env.screen()
    t = 0
    for end in DELAYS[1:]:
        while t < end:
            length = min(rng.randint(1, 4), (end - t) // 2)
            for dy in [1] * length + [-1] * length:
                env.click((120, 120 + 48 * dy))
                t += 1
                yield t if t == end else None, env.screen()


@torch.no_grad()
def evaluate(mode):
    torch.set_num_threads(1)
    models, vocab = load_models(), words()
    if mode == "short":
        models[2].load_state_dict(load_file(OUT / "short.safetensors"))
    stats = {
        k: {"n": 0, "correct": 0, "both": 0, "locations": 0, "abstain": 0}
        for k in DELAYS
    }
    for seed in range(6100, 6108):
        agents = [Agent(*models, spatial=mode != "no_spatial") for _ in range(2)]
        for a in agents:
            if not a.instruct(vocab[seed % 2, 0]):
                raise RuntimeError("Initial command rejected")
        for (delay, left), (d, right) in zip(
            screens(seed, 0), screens(seed, 1), strict=True
        ):
            assert delay == d
            for a, rgb in zip(agents, (left, right)):
                if not a.see(rgb):
                    raise RuntimeError((seed, delay, mode))
            if delay is None:
                continue
            assert np.array_equal(left, right)
            s = stats[delay]
            paired = True
            for swap, a in enumerate(agents):
                # Do not carry probe-only planning work into later checkpoints.
                previous = a.plan
                click = a.propose()
                a.plan = previous
                good = click is not None and click.xy == (72 + 96 * swap, 120)
                labels, _ = a.decode(a.hidden)
                s["n"] += 1
                s["correct"] += good
                s["locations"] += int(
                    labels[CENTER - 3] == 2 + swap and labels[CENTER + 3] == 3 - swap
                )
                s["abstain"] += click is None
                paired &= good
            s["both"] += paired
    print(mode, stats, flush=True)
    return stats


if __name__ == "__main__":
    modes = ("full", "short", "no_spatial")
    with ProcessPoolExecutor(max_workers=3) as pool:
        report = dict(zip(modes, pool.map(evaluate, modes)))
    (OUT / "retention.json").write_text(json.dumps(report, indent=2))
