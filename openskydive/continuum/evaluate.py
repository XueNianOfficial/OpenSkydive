"""Share the simulator only while complete motor commands agree. Measure each model separately."""

import json
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from ..desktop.env import TASKS
from ..motor.features import read_frame
from ..motor.paired import Capture
from ..pilot.vision import Unreadable
from . import OUT, ROOT, VARIANTS
from .agent import MOTOR, Agent, Engine

PILOT = ((86740, 23844), (12201, 752381), (48193, 181342))
TEST = ((82731, 348218), (63192, 65239), (51873, 852761), (12842, 39172))
SHIFT = (12, -10)


def translate(frame, offset):
    dx, dy = offset
    if not dx and not dy:
        return frame
    h, w = frame.shape[:2]
    out = np.full_like(frame, 245)
    out[max(0, dy) : h + min(0, dy), max(0, dx) : w + min(0, dx)] = frame[
        max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)
    ]
    return out


def unshift(command, offset):
    if command[0] != "click":
        return command
    return ["click", [a - b for a, b in zip(command[1], offset)]]


def warm(engine):
    for kind in VARIANTS:
        agent = Agent(engine, kind)
        for i in range(62 if kind == "hybrid" else 2):
            agent.act(read_frame(MOTOR / "train" / "split-4217", i))


def observe(env, offset=(0, 0)):
    t = perf_counter()
    frame = translate(env.screen(), offset)
    return frame, (perf_counter() - t) * 1000


def run(
    env, engine, task, seed, layout, offset=(0, 0), save=False, base_dir=OUT / "live"
):
    ext = task == "external"
    scenario = "transfer" if ext else task
    env.reset(scenario, seed, layout=layout)
    agents = {v: Agent(engine, v) for v in VARIANTS}
    names = list(agents)
    stack = []
    results = []

    def finish(name, stop):
        score = env.score()
        trace = agents[name].trace
        row = {
            "variant": name,
            "task": task,
            "seed": seed,
            "layout": layout,
            "offset": offset,
            "stop": stop,
            "steps": len(trace),
            "complete": bool(
                score["success"] and stop == "stop" and (not ext or score["rerouted"])
            ),
            "score": score,
        }
        base = base_dir / f"{task}-{seed}-{name}"
        base.mkdir(exist_ok=True, parents=True)
        (base / "episode.json").write_text(
            json.dumps(dict(row, trace=trace, actions=env.actions, frames=save))
        )
        results.append(
            dict(
                row,
                times=[
                    dict(
                        ms=s["ms"],
                        **s["timing"],
                        capture=s["capture"],
                        execute=s["execute"],
                    )
                    for s in trace
                ],
            )
        )

    while True:
        frame, capture = observe(env, offset)
        groups = {}
        shift = (len(env.actions) + seed) % len(names)
        for name in names[shift:] + names[:shift]:
            agent = agents[name]
            try:
                action = agent.act(frame)
            except Unreadable as exc:
                finish(name, str(exc))
                continue
            step = agent.trace[-1]
            step.update(capture=capture, execute=0.0)
            if save:
                base = base_dir / f"{task}-{seed}-{name}"
                base.mkdir(exist_ok=True, parents=True)
                Image.fromarray(frame).save(
                    base / f"{len(agent.trace) - 1:03d}.png", compress_level=1
                )
            if action[0] == "stop":
                finish(name, "stop")
            elif len(agent.trace) >= 72:
                finish(name, "budget")
            else:
                groups.setdefault(json.dumps(action), []).append(name)
        if groups:
            (key, names), *others = groups.items()
            for other, branch in others:
                stack.append((env.actions.copy(), other, branch))
        elif stack:
            prefix, key, names = stack.pop()
            env.replay(
                {"task": scenario, "seed": seed, "layout": layout, "actions": prefix}
            )
        else:
            break
        cmd = unshift(json.loads(key), offset)
        t = perf_counter()
        env.perform(cmd)
        elapsed = (perf_counter() - t) * 1000
        for name in names:
            agents[name].trace[-1]["execute"] = elapsed
        if (
            ext
            and cmd[0] == "wait"
            and not env.score()["rerouted"]
            and env.score()["pending"]
        ):
            env.signal("reroute")
    assert len(results) == len(agents)
    print(
        task,
        seed,
        [(r["variant"], r["steps"], r["complete"], r["stop"]) for r in results],
        flush=True,
    )
    return results


def stats(rows):
    records = [t for r in rows for t in r["times"]]

    def percentiles(values):
        return dict(
            zip(
                ("p50", "p95", "p99", "max"),
                np.percentile(values, [50, 95, 99, 100]).round(4).tolist(),
            )
        )

    return {
        "completed": sum(r["complete"] for r in rows),
        "episodes": len(rows),
        "steps": len(records),
        "over30": sum(t["ms"] >= 30 for t in records),
        "decision": percentiles([t["ms"] for t in records]),
        "loop": percentiles([t["ms"] + t["capture"] + t["execute"] for t in records]),
        "stages": {
            k: percentiles([r[k] for r in records])
            for k in ("vision", "core", "memory", "decode", "capture", "execute")
        },
    }


def main():
    e = Engine()
    warm(e)
    rows = []
    with Capture() as env:
        for i, (seed, layout) in enumerate(TEST):
            for task in (*TASKS, "external"):
                rows += run(
                    env, e, task, seed, layout, SHIFT if i >= 2 else (0, 0), i == 0
                )
                (OUT / "progress.json").write_text(json.dumps(rows))
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "summary": {k: stats([r for r in rows if r["variant"] == k]) for k in VARIANTS},
        "episodes": rows,
    }
    (ROOT / "research" / "continuum_results.json").write_text(
        json.dumps(report, indent=2)
    )
    for k, v in report["summary"].items():
        print(k, v["completed"], v["decision"], v["over30"])


if __name__ == "__main__":
    main()
