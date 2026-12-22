"""Controlled interrupt experiment. Arrival and intervention rules live outside the actor."""

import json
from contextlib import ExitStack
from time import perf_counter

from PIL import Image

from . import OUT, ROOT
from .agent import Agent, Engine
from .evaluate import stats, warm
from .scheduler import Scheduler, Task, Worker


def main():
    engine = Engine()
    warm(engine)
    s = Scheduler()
    base = OUT / "live" / "sessions"
    base.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        for name, scenario, seed, layout, priority in [
            ("A", "transfer", 57321, 27134, 2),
            ("B", "split", 37156, 52631, 1),
            ("C", "recall", 65019, 59148, 5),
        ]:
            w = Worker(scenario, seed, layout)
            stack.callback(w.close)
            s.add(Task(name, priority, Agent(engine), w, paused=name == "C"))
        a, _b, _c = s.tasks.values()
        injected = False
        begin = perf_counter()
        while not all(j.finished for j in s.tasks.values()):
            if perf_counter() - begin > 100:
                raise TimeoutError("session deadlock")
            s.poll()
            if a.paused and not a.pending:
                s.post("A", "resume")
            result = s.step()
            if result is None:
                continue
            job, frame = result
            Image.fromarray(frame).save(base / f"{job.last:03d}.png", compress_level=1)
            # Stress a document retained across preemption, then mutate the
            # pending dispatch while A is explicitly suspended.
            if job is a and len(a.agent.trace) == 16:
                s.post("C", "resume")
            if job is a and a.agent.trace[-1]["op"] == "wait.1000" and not injected:
                s.post("A", "pause")
                s.post("A", "signal", "reroute")
                injected = True
        rows = []
        for job in s.tasks.values():
            score = job.worker.call(job.worker.env.score)
            trace = job.agent.trace
            rows.append(
                {
                    "task": job.name,
                    "score": score,
                    "complete": bool(
                        score["success"] and (job is not a or score["rerouted"])
                    ),
                    "steps": len(trace),
                    "times": [
                        dict(
                            ms=r["ms"],
                            **r["timing"],
                            capture=r["capture"],
                            execute=r["execute"],
                        )
                        for r in trace
                    ],
                }
            )
        trace = [
            dict(s.tasks[name].agent.trace[i], session=name, local=i)
            for name, i in s.order
        ]
        report = {
            "events": s.events,
            "summary": stats(rows),
            "episodes": rows,
            "wall_ms": (perf_counter() - begin) * 1000,
            "overlap_steps": sum(bool(r["waiting"]) for r in trace),
            "order": s.order,
        }
        (ROOT / "research" / "continuum_concurrent.json").write_text(
            json.dumps(report, indent=2)
        )
        (base / "episode.json").write_text(
            json.dumps(
                {
                    "trace": trace,
                    "variant": "hybrid",
                    "task": "sessions",
                    "frames": True,
                    "complete": all(r["complete"] for r in rows),
                    "events": s.events,
                }
            )
        )
        print(
            report["summary"],
            report["overlap_steps"],
            [(r["task"], r["complete"]) for r in rows],
        )


if __name__ == "__main__":
    main()
