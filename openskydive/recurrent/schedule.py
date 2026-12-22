"""Deterministic replay: vary only work done while holding a pending pickup."""

import json
from concurrent.futures import ProcessPoolExecutor

import torch

from .agent import load_models
from .evaluate import episode, summarize, words
from .model import OUT


def evaluate(mode):
    torch.set_num_threads(1)
    models, text = load_models(), words()

    def pending(agent, action, screen, new, seed):
        initial = agent.plan
        count = 0
        for _ in range(8):
            if not agent.advance(until_ready=mode == "adaptive"):
                break
            count += 1
        if mode == "discard":
            agent.plan = initial
        token = agent.interrupt()
        if not agent.instruct(text[seed % 2, new], token):
            raise RuntimeError("Changed command rejected")
        return agent.commit(action), {"background": count}

    rows = [
        episode(
            models, text, seed, 1, "three_switches", side=10, live=pending, limit=240
        )
        for seed in range(9600, 9612)
    ]
    stats = summarize(rows)
    events = [e for r in rows for e in r["events"]]
    stats.update(
        precomputed=sum(e["background"] for e in events),
        extra=sum(e["extra"] for e in events),
        zero_extra=sum(e["extra"] == 0 for e in events),
    )
    return stats, [r["trace"] for r in rows]


if __name__ == "__main__":
    modes = ("discard", "retain", "adaptive")
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = dict(zip(modes, pool.map(evaluate, modes)))
    results = {k: v[0] for k, v in runs.items()}
    for name in modes:
        results[name]["same_trace_as_discard"] = sum(
            a == b for a, b in zip(runs[name][1], runs["discard"][1], strict=True)
        )
    (OUT / "schedule.json").write_text(json.dumps(results, indent=2))
    print(results)
