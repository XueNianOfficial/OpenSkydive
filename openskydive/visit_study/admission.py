"""Read-only whole-host monitoring. Only flags, relative clocks and summaries leave the host."""

import subprocess
import threading
from bisect import bisect_right
from math import isfinite
from time import perf_counter_ns, sleep

from ..overlap.disclosure import fields
from ..page_study import load
from ..paired.evidence import require
from ..paired.hardware import smi
from . import journal, plan
from .plan import SECOND

LIMIT = 180 * SECOND
FRESH = 3 * SECOND
COLD = 30 * SECOND
QUERY = "utilization.gpu,memory.used,memory.free,temperature.gpu,power.draw"


def project(row):
    at, busy, used, free, temperature, _power = row
    require(
        type(at) is int
        and at >= 0
        and all(type(x) is float and isfinite(x) and x >= 0 for x in row[1:])
        and busy <= 100
        and used + free > 0,
        "invalid whole-board sample",
    )
    return [at, busy <= 15, free >= 20480, free >= 12288 and temperature < 85]


def tail(samples, cursor):
    """Discard the sample after a gap. Never join disjoint good intervals."""
    first = None
    for i, (at, light, enough, healthy) in enumerate(samples[:cursor]):
        if not (light and enough and healthy) or (i and at - samples[i - 1][0] > FRESH):
            first = None
        elif first is None:
            first = i
    return first


def eligible(samples, checks):
    cold = checks[-1]
    cursor = cold["cursor"]
    first = tail(samples, cursor)
    return (
        first is not None
        and samples[cursor - 1][0] - samples[first][0] >= COLD
        and load.admitted([r["cpu"] for r in checks])
        and cold["at"] <= LIMIT
    )


def delta(previous, current):
    return [b - a for a, b in zip(previous, current, strict=True)]


class Monitor:
    """Own a single read-only nvidia-smi child. The anonymous Job bounds descendants."""

    def __init__(self, board, checks):
        self.board = board
        self.ledger = checks
        self.lock = threading.Lock()
        self.samples = []
        self.checks = []
        self.error = None
        self.active = None
        self.origin = None

    def now(self):
        return perf_counter_ns() - self.origin

    def _read(self):
        try:
            for line in self.child.stdout:
                values = list(map(float, line.split(",")))
                with self.lock:
                    sample = [self.now(), *values]
                    flags = project(sample)
                    journal.emit(self.board, sample)
                    self.samples.append(flags)
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            self.error = exc

    def __enter__(self):
        self.origin = perf_counter_ns()
        self.child = subprocess.Popen(
            [*smi(QUERY), "--loop-ms=200"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.thread = threading.Thread(target=self._read, daemon=True)
        try:
            self.thread.start()
        except BaseException:
            self.child.terminate()
            self.child.wait(timeout=5)
            self.child.stdout.close()
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        ended = self.child.poll() is not None
        try:
            if not ended:
                self.child.terminate()
            self.child.wait(timeout=5)
            self.thread.join(timeout=5)
        finally:
            self.child.stdout.close()
        if exc_type is None:
            require(
                not ended and not self.thread.is_alive() and self.error is None,
                "incomplete telemetry",
            )

    def check(self, phase, index, cpu=None):
        with self.lock:
            require(
                self.samples
                and self.error is None
                and self.thread.is_alive()
                and self.child.poll() is None,
                "monitor unavailable",
            )
            at = self.now()
            require(
                0 <= at - self.samples[-1][0] <= FRESH and self.samples[-1][3],
                "lost board admission",
            )
            item = {
                "phase": phase,
                "index": index,
                "at": at,
                "cursor": len(self.samples),
                "cpu": cpu,
            }
            self.checks.append(item)
            journal.emit(self.ledger, item)

    def admit(self):
        previous = load.totals()
        for i in range(1, 181):
            if self.now() + SECOND > LIMIT:
                break
            sleep(1)
            current = load.totals()
            cpu = delta(previous, current)
            load.valid(cpu)
            self.check("cold", i, cpu)
            if eligible(self.samples, self.checks):
                self.active = current
                return
            previous = current
        raise TimeoutError("no simultaneous CPU and board admission")

    def finish(self):
        cpu = delta(self.active, load.totals())
        load.valid(cpu)
        self.check("finish", 0, cpu)


def expected_phases():
    yield "load", 0
    for wave in (1, 2):
        yield "launch", wave
        for spec in plan.order():
            if spec["wave"] == wave:
                yield "episode", spec["episode"]
        yield "closed", wave
    yield "finish", 0


def verify(samples, checks):
    """Replay the first simultaneous admission and bind every later check to a sample."""
    require(type(samples) is list and samples and type(checks) is list, "empty ledger")
    times = []
    for row in samples:
        require(
            type(row) is list
            and len(row) == 4
            and type(row[0]) is int
            and row[0] >= 0
            and (not times or row[0] > times[-1])
            and all(type(v) is bool for v in row[1:]),
            "bad board flags",
        )
        times.append(row[0])
    cold = []
    last = 0
    passed = False
    active = []
    for item in checks:
        fields(item, ("phase", "index", "at", "cursor", "cpu"))
        at, cursor, cpu = item["at"], item["cursor"], item["cpu"]
        require(
            type(item["index"]) is int
            and type(at) is int
            and at > last
            and type(cursor) is int
            and 1 <= cursor <= len(samples)
            and cursor == bisect_right(times, at)
            and at - times[cursor - 1] <= FRESH
            and samples[cursor - 1][3],
            "unbound or unhealthy resource check",
        )
        if item["phase"] == "cold":
            load.valid(cpu)
            cold.append(item)
            require(
                not passed
                and item["index"] == len(cold)
                and at <= LIMIT
                and abs(sum(r["cpu"][0] for r in cold) - at) <= FRESH,
                "inconsistent admission history",
            )
            passed = eligible(samples, cold)
        else:
            require(passed, "started without cold admission")
            if item["phase"] == "finish":
                load.valid(cpu)
                require(abs(cpu[0] - (at - cold[-1]["at"])) <= FRESH, "active duration")
            else:
                require(cpu is None, "unexpected CPU interval")
            active.append((item["phase"], item["index"]))
        last = at
    require(passed and active == list(expected_phases()), "missing resource checks")
    return len(cold)


def evidence(folder):
    raw = journal.rows(folder / "board.jsonl")
    samples = [project(r) for r in raw]
    checks = journal.rows(folder / "resources.jsonl")
    n = verify(samples, checks)
    end = checks[n - 1]["cursor"]
    begin = tail(samples, end)
    cpu = checks[-1]["cpu"]
    return {
        "samples": samples,
        "checks": checks,
        "cold_checks": n,
        "cold_ns": samples[end - 1][0] - samples[begin][0],
        "cold_peak_busy_pct": max(s[1] for s in raw[begin:end]),
        "cold_min_free_mib": min(s[3] for s in raw[begin:end]),
        "active_busy_pct": 100 * (cpu[2] - cpu[1]) / cpu[2],
        "peak_temperature": max(s[4] for s in raw),
        "peak_used_mib": max(s[2] for s in raw),
        "minimum_free_mib": min(s[3] for s in raw),
        "max_check_age_ns": max(r["at"] - samples[r["cursor"] - 1][0] for r in checks),
    }
