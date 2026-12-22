"""Interleaved end-to-end tests on unchanged maps with the same streaming Qwen."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import torch

from ..recurrent.agent import Agent as Original
from ..recurrent.agent import load_models as legacy
from ..streaming.evaluate import dist
from ..streaming.live import delivery, stats
from ..streaming.runtime import Engine
from .agent import Agent, load_models
from .model import OUT, load_transition


class Meter:
    def see(self, rgb):
        before = self.previous
        start = perf_counter()
        result = super().see(rgb)
        if self.previous is not before:
            self.read_ms.append(1000 * (perf_counter() - start))
        return result


class Baseline(Meter, Original):
    pass


class Predictive(Meter, Agent):
    pass


def single(pool, engine, models, mode, net, seed):
    def make(*args, **params):
        nonlocal current
        current = (
            Baseline(*args, **params)
            if mode == "v5"
            else Predictive(*args, transition=net, sparse=mode == "sparse", **params)
        )
        current.read_ms = []
        return current

    current = None
    result = delivery(pool, engine, models, seed, "auto", agent_factory=make)
    result["see_ms"] = current.read_ms
    result["forecast"] = dict(getattr(current, "events", {}))
    return result


def main():
    torch.set_num_threads(1)
    engine = Engine()
    engine.warm()
    old, new, net = legacy(), load_models(), load_transition()
    modes = ("v5", "dense", "sparse")
    rows = {mode: [] for mode in modes}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for seed in range(9710, 9722):
            shift = seed % 3
            for mode in modes[shift:] + modes[:shift]:
                rows[mode].append(
                    single(pool, engine, old if mode == "v5" else new, mode, net, seed)
                )
            print(seed, [rows[m][-1]["success"] for m in modes], flush=True)
    report = {}
    for mode, runs in rows.items():
        r = stats(runs)
        values = [v for run in runs for v in run["see_ms"]]
        r["see_ms"] = dist(values)
        r["read_frames"] = len(values)
        r["forecast"] = dict(sum((Counter(run["forecast"]) for run in runs), Counter()))
        r["equal_trace"] = sum(
            a["trace"] == b["trace"] for a, b in zip(rows["v5"], runs, strict=True)
        )
        print(mode, r["see_ms"], r.get("commit_ms"), r["forecast"])
        report[mode] = r
    (OUT / "live.json").write_text(
        json.dumps({"summary": report, "rows": rows}, indent=2, ensure_ascii=False),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
