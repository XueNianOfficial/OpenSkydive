"""Timed Qwen input while a simulated gesture, camera and planner run concurrently."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from threading import Event
from time import perf_counter, sleep

import torch

from ..encode import Encoder
from ..routes.features import PHRASES, PREFIX
from .agent import load_models
from .evaluate import episode, summarize
from .model import OUT


def intervene(pool, language, background, agent, action, screen, new, seed):
    started, finish = Event(), Event()

    def move():
        started.set()
        for _ in range(30):
            sleep(0.005)
            with agent.lock:
                if agent.held is not action:
                    break
        return agent.commit(action), perf_counter()

    def capture():
        count = 0
        while not finish.is_set():
            if not agent.see(screen.copy()):
                raise RuntimeError("Camera lost")
            count += 1
            sleep(0.016)
        return count

    def think():
        count = 0
        while (
            background != "paused"
            and count < 8
            and not finish.is_set()
            and agent.advance(until_ready=background == "adaptive")
        ):
            count += 1
            sleep(0.002)
        return count

    motion = pool.submit(move)
    if not started.wait(3):
        raise TimeoutError()
    feed, plan = pool.submit(capture), pool.submit(think)
    try:
        sleep(0.030 + 0.005 * (seed % 4))
        if motion.done():
            raise RuntimeError("Missed intervention")
        command = PHRASES[6 + seed % 2][3 + new]
        start = perf_counter()
        token = agent.interrupt()
        finish.set()
        if not agent.instruct(language(command), token):
            raise RuntimeError("Instruction rejected")
        decoded = perf_counter()
    finally:
        finish.set()
    old, stop = motion.result(timeout=3)
    return old, {
        "command": command,
        "origin": start,
        "stop_ms": (stop - start) * 1000,
        "decode_ms": (decoded - start) * 1000,
        "frames": feed.result(timeout=3),
        "background": plan.result(timeout=3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--adaptive", action="store_true", help="Run adaptive vs paused separately"
    )
    adaptive = parser.parse_args().adaptive
    torch.set_num_threads(1)
    encoder, models = Encoder(), load_models()

    def language(s):
        return encoder.text([s], prefix=PREFIX)[0].cpu()

    initial = [[language(row[3])] for row in PHRASES[6:]]
    strategy = "adaptive" if adaptive else "background"
    rows = {strategy: [], "paused": []}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for seed in range(9600, 9612):
            for enabled in (bool(seed % 2), not bool(seed % 2)):
                name = strategy if enabled else "paused"

                def live(*args, name=name):
                    return intervene(pool, language, name, *args)

                row = episode(
                    models,
                    initial,
                    seed,
                    1,
                    "three_switches",
                    side=10,
                    live=live,
                    limit=240,
                )
                rows[name].append(row)
                print(seed, name, row["success"], len(row["events"]), flush=True)
    result = {}
    for name, runs in rows.items():
        summary = summarize(runs)
        events = [e for r in runs for e in r["events"] if "commit_ms" in e]
        summary["timed"] = len(events)
        summary["zero_extra"] = sum(not e["extra"] for e in events)
        for key in (
            "stop_ms",
            "decode_ms",
            "commit_ms",
            "frames",
            "background",
            "extra",
        ):
            vals = sorted(e[key] for e in events)
            if vals:
                summary[key] = {
                    "median": median(vals),
                    "p95": vals[(95 * len(vals) - 1) // 100],
                    "maximum": max(vals),
                    "total": sum(vals),
                }
        result[name] = summary
        print(name, summary, flush=True)
    (OUT / ("adaptive.json" if adaptive else "live.json")).write_text(
        json.dumps({"summary": result, "rows": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
