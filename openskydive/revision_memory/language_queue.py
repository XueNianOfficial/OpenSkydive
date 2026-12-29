"""Non-preemptive single-server semantics. Latest-version admission is mandatory for all policies."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import Condition, Thread
from time import perf_counter_ns

from .language_worker import LABELS


POLICIES = ("fifo","latest","preserve")


@dataclass(frozen=True)
class Lease:
    version: int
    text: str


class VersionQueue:
    """State transitions are called under the service condition, or synchronously in unit tests."""
    def __init__(self, policy):
        if policy not in POLICIES:
            raise ValueError("Unknown service policy")
        self.policy = policy
        self.pending = deque()
        self.active = {}
        self.rows = []
        self.accepted = 0
        self.rejected = 0

    @property
    def waiting(self):
        return len(self.rows) != self.accepted

    def send(self, text, now):
        if self.rows and self.rows[-1]["arrival_ns"] > now:
            raise ValueError("Messages must arrive in timestamp order")
        if self.policy=="latest":
            while self.pending:
                old = self.pending.popleft()
                self.rows[old.version-1]["superseded_ns"] = now
        version = len(self.rows)+1
        self.pending.append(Lease(version,text))
        self.rows.append(dict(version=version, arrival_ns=now, issued_ns=None, superseded_ns=None,
                              result=None, published_ns=None, accepted_ns=None, accepted_tick=None))
        return version

    def take(self, now):
        if not self.pending:
            return None
        job = self.pending.popleft() if self.policy=="fifo" else self.pending.pop()
        self.active[job.version] = job
        row = self.rows[job.version-1]
        if now < row["arrival_ns"]:
            raise ValueError("Cannot dispatch an unobserved request")
        row["issued_ns"] = now
        return job

    def returned(self, lease, answer, now):
        if self.active.get(lease.version) is not lease:
            self.rejected += 1
            return False
        row = self.rows[lease.version-1]
        if answer["prediction"] not in LABELS or not row["issued_ns"]<=answer["host_ready_ns"]<=now:
            raise ValueError("Invalid service return")
        row["result"] = dict(answer)
        row["published_ns"] = now
        del self.active[lease.version]
        return True

    def ready(self, tick, cutoff_ns):
        if not self.waiting:
            return None
        row = self.rows[-1]
        if row["published_ns"] is None or row["published_ns"]>cutoff_ns:
            return None
        row["accepted_ns"] = cutoff_ns
        row["accepted_tick"] = tick
        self.accepted = row["version"]
        return row["result"]["prediction"]


class SingleServer:
    """Queue owner stays off the foreground loop. The IPC service checks the response serial."""
    def __init__(self, worker, context, policy):
        self.queue = VersionQueue(policy)
        self.worker = worker
        self.context = context
        self.lock = Condition()
        self.closed = False
        self.problem = None
        self.thread = Thread(target=self._serve,daemon=True)
        self.thread.start()

    def _serve(self):
        try:
            while True:
                with self.lock:
                    self.lock.wait_for(lambda:self.closed or self.queue.pending)
                    if self.closed and not self.queue.pending:
                        return
                    job = self.queue.take(perf_counter_ns())
                reply = self.worker.request(self.context,job.text).result(timeout=65)
                with self.lock:
                    if not self.queue.returned(job,reply,perf_counter_ns()):
                        raise RuntimeError("Unexpected or duplicated service reply")
        except BaseException as exc:
            with self.lock:
                self.problem = exc

    def tick(self, tick, arriving):
        with self.lock:
            if self.problem is not None:
                raise self.problem
            if self.closed:
                raise RuntimeError("Closed scheduler")
            cutoff = perf_counter_ns()
            # Register all same-edge replacements before accepting any newly readable result.
            for text in arriving:
                self.queue.send(text,cutoff)
            if arriving:
                self.lock.notify_all()
            prediction = self.queue.ready(tick,cutoff)
            return cutoff,prediction,self.queue.waiting,len(self.queue.rows),self.queue.accepted

    def drain(self):
        with self.lock:
            self.closed = True
            self.lock.notify_all()
        self.thread.join(200)
        if self.problem is not None:
            raise self.problem
        if self.thread.is_alive() or self.queue.active or self.queue.pending:
            raise TimeoutError("Semantic queue did not drain")
        return self.queue.rows
