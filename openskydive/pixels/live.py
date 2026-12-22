"""Concurrent, wall-clock simulation. Qwen text encoding is on the critical path."""

import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter, sleep

import torch

from ..encode import Encoder
from ..routes.features import PHRASES, PREFIX
from .agent import load_models
from .evaluate import run, summary
from .net import OUT


def main():
    torch.set_num_threads(1)
    encoder = Encoder()
    models = load_models()

    def language(s):
        return encoder.text([s], prefix=PREFIX)[0].cpu()

    # Live commands are freshly encoded. Only the initial order precedes timing.
    initial = [[language(row[3])] for row in PHRASES[6:]]
    rows = []

    def intervene(agent, action, screen, arm, seed):
        started, finish = Event(), Event()

        def actuator():
            started.set()
            for _ in range(24):
                sleep(0.005)
                with agent.lock:
                    if agent.held is not action:
                        break
            return agent.commit(action), perf_counter()

        def camera():
            frames = 0
            while not finish.is_set():
                if not agent.see(screen.copy()):
                    raise RuntimeError("Lost tracking")
                frames += 1
                sleep(0.016)
            return frames

        def plan():
            rounds = 0
            while not finish.is_set() and agent.advance():
                rounds += 1
                sleep(0.002)
            return rounds

        motion = pool.submit(actuator)
        if not started.wait(3):
            raise TimeoutError()
        feed = pool.submit(camera)
        planner = pool.submit(plan)
        try:
            sleep(0.025 + 0.01 * (seed % 5))
            if motion.done():
                raise RuntimeError("Input missed the active gesture")
            start = perf_counter()
            token = agent.interrupt()
            command = PHRASES[6 + seed % 2][3 + arm]
            if not agent.instruct(language(command), token):
                raise RuntimeError("Command rejected")
            decoded = perf_counter()
        finally:
            finish.set()
        stale, stop = motion.result(timeout=3)
        return stale, {
            "origin": start,
            "command": command,
            "frames": feed.result(timeout=3),
            "concurrent_rounds": planner.result(timeout=3),
            "stop_ms": (stop - start) * 1000,
            "decoded_ms": (decoded - start) * 1000,
        }

    with ThreadPoolExecutor(max_workers=3) as pool:
        for seed in range(9500, 9512):
            row = run(
                seed,
                1,
                models,
                initial,
                limit=240,
                trace=True,
                interruptor=intervene,
                side=10,
            )
            rows.append(row)
            print(seed, row["success"], row.get("timing"), flush=True)
    timing = [
        r["timing"] for r in rows if "timing" in r and "new_commit_ms" in r["timing"]
    ]
    result = summary(rows)
    result["timed"] = len(timing)
    for k in ("stop_ms", "decoded_ms", "new_commit_ms", "concurrent_rounds"):
        values = [t[k] for t in timing]
        if values:
            result[k] = [min(values), statistics.median(values), max(values)]
    print(result, flush=True)
    (OUT / "live.json").write_text(
        json.dumps({"summary": result, "runs": rows}, ensure_ascii=False, indent=2),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
