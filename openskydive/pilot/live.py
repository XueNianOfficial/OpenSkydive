"""Wall-clock stress test with a request in flight and an overlapping input event."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter, sleep

import torch

from ..desktop.env import Desktop
from ..encode import Encoder
from . import ROOT
from .agent import Pilot
from .model import Controller


def run(env, pool, model, backbone, seed, delay_ms):
    agent = Pilot(backbone, model)
    env.reset("transfer", seed)
    start = perf_counter()
    ticked = 0
    timeline = []
    interrupted = None
    sent_at = None
    detected = None
    discarded = None

    def now():
        return round((perf_counter() - start) * 1000, 2)

    def advance():
        nonlocal ticked
        ms = int(now())
        if ms > ticked:
            env.wait(ms - ticked)
            ticked = ms

    def idle(until):
        while now() < until:
            sleep(max(0, min(0.035, (until - now()) / 1000)))
            advance()

    for _ in range(40):
        advance()
        frame = env.screen()
        before = (agent.state, agent.last)
        started = Event()

        def predict(frame, started):
            t = now()
            started.set()
            skill = agent.decide(frame)
            return skill, t, now()

        inject = (
            sent_at is not None
            and interrupted is None
            and agent.log
            and agent.log[-1]["skill"] == "poll"
        )
        future = pool.submit(predict, frame, started)
        if inject:
            started.wait(timeout=2)
            sleep(0.008)
            advance()
            interrupted = now()
            env.signal("reroute")
        skill, t, end = future.result()
        timeline.append(
            {"start_ms": t, "end_ms": end, "skill": skill, "discarded": bool(inject)}
        )
        if inject:
            # Never apply an old decision after an external notification.
            discarded = agent.log.pop()
            agent.state, agent.last = before
            continue
        advance()
        if skill == "done":
            break
        if skill == "amend" and detected is None:
            detected = end
        if skill == "poll":
            idle(now() + delay_ms)
        else:
            agent.execute(skill, frame, env.screen, env.perform)
            if skill == "confirm" and sent_at is None:
                sent_at = now()
    return {
        **env.score(),
        "wait_ms": delay_ms,
        "event_ms": interrupted,
        "first_confirmation_ms": sent_at,
        "discarded": discarded,
        "overlap": any(
            r["discarded"] and r["start_ms"] < interrupted < r["end_ms"]
            for r in timeline
        ),
        "reaction_ms": round(detected - interrupted, 2)
        if detected is not None and interrupted is not None
        else None,
        "wall_ms": now(),
        "timeline": timeline,
    }


def main():
    torch.set_num_threads(2)
    backbone = Encoder()
    model = Controller.load()
    results = []
    with Desktop() as env, ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(Pilot(backbone, model).decide, env.reset()).result()
        for seed, delay in [(92231, 390), (87066, 530), (12345, 720)]:
            row = run(env, pool, model, backbone, seed, delay)
            results.append(row)
            print(
                seed,
                row["success"],
                row["overlap"],
                row["reaction_ms"],
                row["dispatches"],
                flush=True,
            )
    (ROOT / "research" / "pilot_live.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
