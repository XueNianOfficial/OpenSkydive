"""Priority scheduling at primitive boundaries. Each Playwright session stays on its owner thread."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from queue import Empty, SimpleQueue
from time import perf_counter, sleep

from .agent import Agent
from .evaluate import Capture, observe


def timed(fn, *args):
    t = perf_counter()
    fn(*args)
    return (perf_counter() - t) * 1000


class Worker:
    def __init__(self, task, seed, layout):
        self.pool = ThreadPoolExecutor(1)
        self.env = self.pool.submit(Capture).result()
        self.call(self.env.reset, task, seed, layout=layout)

    def call(self, fn, *args, **kwargs):
        return self.pool.submit(fn, *args, **kwargs).result()

    def close(self):
        try:
            self.call(self.env.close)
        finally:
            self.pool.shutdown()

    def apply(self, cmd):
        if cmd[0] == "wait":
            sleep(cmd[1] / 1000)
        return timed(self.env.perform, cmd)


@dataclass
class Task:
    name: str
    priority: int
    agent: Agent
    worker: Worker
    paused: bool = False
    pending: object = None
    finished: bool = False
    last: int = -1
    signals: list = field(default_factory=list)


def choose(tasks):
    return max(
        (j for j in tasks if not (j.paused or j.finished or j.pending)),
        key=lambda j: (j.priority, -j.last),
        default=None,
    )


class Scheduler:
    def __init__(self):
        self.tasks = {}
        self.inbox = SimpleQueue()
        self.events = []
        self.order = []
        self.active = None
        self.start = perf_counter()

    def event(self, kind, job, **fields):
        self.events.append(
            dict(
                kind=kind,
                task=job.name,
                step=len(job.agent.trace),
                time_ms=(perf_counter() - self.start) * 1000,
                **fields,
            )
        )

    def add(self, job):
        if job.name in self.tasks:
            raise ValueError(job.name)
        self.tasks[job.name] = job
        self.event("admit", job, priority=job.priority)

    def post(self, name, op, value=None):
        """Thread-safe external control. Already issued actions are never replayed."""
        if op not in ("pause", "resume", "priority", "signal"):
            raise ValueError(op)
        self.inbox.put((name, op, value))

    def poll(self):
        for j in self.tasks.values():
            if j.pending and j.pending.done():
                j.agent.trace[-1]["execute"] = j.pending.result()
                j.pending = None
                self.event("ready", j)
                for value in j.signals:
                    j.worker.call(j.worker.env.signal, value)
                    self.event("signal", j, value=value)
                j.signals.clear()
        while True:
            try:
                name, op, value = self.inbox.get_nowait()
            except Empty:
                break
            job = self.tasks[name]
            if job.finished:
                continue
            if op == "priority":
                job.priority = value
            elif op == "signal":
                # Never block other sessions behind this worker's timed wait.
                if job.pending:
                    job.signals.append(value)
                    self.event("queued", job, value=value)
                    continue
                job.worker.call(job.worker.env.signal, value)
            else:
                job.paused = op == "pause"
            self.event(op, job, value=value)

    def step(self):
        self.poll()
        j = choose(self.tasks.values())
        if not j:
            sleep(0.002)
            return
        if j is not self.active:
            old = self.active
            if (
                old
                and not (old.finished or old.pending or old.paused)
                and j.priority > old.priority
            ):
                self.event("preempt", old, by=j.name)
            self.event(
                "resume_state" if j.last >= 0 else "start",
                j,
                records=len(j.agent.memory.entries),
            )
            self.active = j
        # Never reuse a screen captured before suspension.
        frame, capture = j.worker.call(observe, j.worker.env)
        if not self.inbox.empty():
            # An input arrived during capture. Re-select and observe afresh.
            return
        a = j.agent
        if len(a.trace) >= 72:
            raise RuntimeError(f"{j.name}: budget exhausted")
        cmd = a.act(frame)
        row = a.trace[-1]
        row.update(
            capture=capture,
            execute=0.0,
            waiting=[
                p.name
                for p in self.tasks.values()
                if p.pending and not p.pending.done()
            ],
        )
        j.last = len(self.order)
        self.order.append((j.name, len(a.trace) - 1))
        if cmd[0] == "stop":
            j.finished = True
            self.event("stop", j)
        elif cmd[0] == "wait":
            j.pending = j.worker.pool.submit(j.worker.apply, cmd)
            self.event("wait", j, ms=cmd[1])
        else:
            row["execute"] = j.worker.call(j.worker.apply, cmd)
        return j, frame
