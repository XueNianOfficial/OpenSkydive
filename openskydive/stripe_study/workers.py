"""One vision worker and a bounded helper pool for the offline Reader experiment."""

import ctypes
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from threading import Barrier
from time import perf_counter_ns

import torch

from ..online.affinity import FULL, Schedule
from ..online.placement import Placement
from ..paired.evidence import require
from ..relay.model import read_grid, shrink
from .design import ARMS
from .stripes import forward


class Cycles:
    """Measure only the current worker. Windows thread cycles are not elapsed time."""

    def __init__(self):
        dll = ctypes.WinDLL("kernel32", use_last_error=True)
        self.current = dll.GetCurrentThread
        self.current.argtypes = []
        self.current.restype = ctypes.c_void_p
        self.query = dll.QueryThreadCycleTime
        self.query.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        self.query.restype = ctypes.c_int

    def __call__(self):
        value = ctypes.c_uint64()
        if not self.query(self.current(), ctypes.byref(value)):
            raise ctypes.WinError(ctypes.get_last_error())
        return value.value


def threads(arm):
    require(arm in ARMS, "unknown Reader arm")
    return 1 if arm in ("H", "S4") else int(arm[1])


class Bound:
    def __init__(self, reader, clock):
        self.clock = clock
        self.reader = reader
        self.placement = Placement()
        self.schedule = Schedule(self.placement, "H")
        self.schedule.manifest()
        self.cycles = Cycles()

    def __call__(self, x):
        """Schedule.call restores its caller even when inference raises."""
        trace = []
        endpoints = {}

        def run(v):
            start = self.placement.current()
            endpoints["model_start"] = self.clock()
            output = self.reader(v)
            endpoints["model_end"] = self.clock()
            endpoints.update(self.placement.endpoints(start))
            return output

        before = self.cycles()
        grid = self.schedule.call(run, x, self.clock, trace)
        cycles = self.cycles() - before
        require(
            cycles > 0 and endpoints["before_class"] == endpoints["after_class"] == 1,
            "unmeasured or misclassified Reader forward",
        )
        return grid, {**trace[0], **endpoints, "cycles": cycles}

    def sentinel(self, barrier):
        """Exercise both exits on *each* of the four persistent workers."""
        barrier.wait(timeout=10)
        traces = []
        expected = self.schedule.manifest()["requested"]

        def check(fail):
            require(self.schedule.api.read() == self.schedule.selected, "wrong binding")
            if fail:
                raise ArithmeticError("intentional preflight error")

        before = self.cycles()
        self.schedule.call(check, False, self.clock, traces)
        try:
            self.schedule.call(check, True, self.clock, traces)
        except ArithmeticError as exc:
            require(str(exc) == "intentional preflight error", "unexpected sentinel")
        else:
            raise ValueError("lost sentinel exception")
        require(
            self.cycles() > before
            and len(traces) == 2
            and self.schedule.api.read() == self.schedule.full
            and all(
                s["original"] == s["restored"] == FULL
                and s["active"] == s["on_return"] == expected
                for s in traces
            ),
            "worker preflight failed",
        )
        return {
            "active": expected,
            "normal": traces[0]["restored"],
            "exception": traces[1]["restored"],
        }


@contextmanager
def pool(clock):
    """Force creation of every thread before warmup. No worker starts bound."""
    start = clock()
    with ExitStack() as stack:
        vision = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        helpers = stack.enter_context(ThreadPoolExecutor(max_workers=3))
        barrier = Barrier(5, timeout=10)

        def ready():
            barrier.wait()
            return clock()

        waiting = [p.submit(ready) for p in (vision, helpers, helpers, helpers)]
        barrier.wait()
        for f in waiting:
            f.result()
        yield vision, helpers, clock() - start


def sentinels(worker, vision, helpers):
    barrier = Barrier(4, timeout=10)
    calls = [
        p.submit(worker.sentinel, barrier) for p in (vision, helpers, helpers, helpers)
    ]
    return [f.result() for f in calls]


@torch.inference_mode()
def observe(arm, rgb, worker, helpers, clock):
    entered = clock()
    x = torch.from_numpy(shrink(rgb)).unsqueeze(0)
    resized = clock()
    if arm == "H":
        grid, trace = worker(x)
        traces = [trace]
    else:
        n = threads(arm)
        grid, traces = forward(
            x, int(arm[1]), worker, helpers if n > 1 else None, omit_halo=arm == "Z4"
        )
    stitched = clock()
    scores, cells = read_grid(grid)
    output = grid, scores[0], cells[0]
    pooled = clock()
    return output, [entered, resized, stitched, pooled], traces


def measure(arm, rgb, worker, vision, helpers, clock):
    """Serialization and even conversion to NumPy are outside the caller's clock."""
    start = clock()
    output, times, traces = vision.submit(
        observe, arm, rgb, worker, helpers, clock
    ).result()
    end = clock()
    return {"arm": arm, "times": [start, *times, end], "workers": traces}, output


def stopwatch():
    origin = perf_counter_ns()
    return lambda: perf_counter_ns() - origin
