"""Read-only GPU admission, board telemetry and per-module CUDA event timing."""

import subprocess
import threading
from time import perf_counter as now
from time import sleep

import torch


def smi(query):
    return [
        "nvidia-smi",
        "--id=0",
        "--query-gpu=" + query,
        "--format=csv,noheader,nounits",
    ]


def wait_idle():
    """Require the same continuous idle interval as tools/wait_gpu.py."""
    samples = []
    since = None
    while True:
        row = subprocess.check_output(
            smi("utilization.gpu,memory.free"), timeout=10, text=True
        )
        util, free = map(int, row.split(","))
        stamp = now()
        samples.append([stamp, util, free])
        if util > 15 or free < 20480:
            since = None
        elif since is None:
            since = stamp
        elif stamp - since >= 30:
            print(f"GPU admitted: {util}% busy, {free} MiB free", flush=True)
            return [[round(t - stamp, 2), u, f] for t, u, f in samples]
        sleep(5)


class Board:
    """Samples refer to the entire board. Do not attribute them to a kernel."""

    def __init__(self):
        self.samples = []
        self.error = None
        self.first = threading.Event()

    def __enter__(self):
        query = "utilization.gpu,memory.used,memory.free,temperature.gpu,power.draw"
        self.proc = subprocess.Popen(
            smi(query) + ["--loop-ms=200"], stdout=subprocess.PIPE, text=True
        )
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        if not self.first.wait(10) or not self.samples:
            self.__exit__()
            raise RuntimeError("GPU monitor unavailable") from self.error
        return self

    def _read(self):
        try:
            for line in self.proc.stdout:
                busy, used, free, temp, power = map(float, line.split(","))
                self.samples.append((now(), busy, used, free, temp, power))
                self.first.set()
        except (ValueError, OSError) as exc:
            self.error = exc
        finally:
            self.first.set()

    def __exit__(self, *_):
        # This is our read-only nvidia-smi child, never a GPU workload.
        self.proc.terminate()
        self.proc.wait(timeout=5)
        self.thread.join(timeout=5)
        self.proc.stdout.close()

    def check(self):
        if self.error or now() - self.samples[-1][0] > 3:
            raise RuntimeError("lost GPU telemetry") from self.error
        # With resident model weights the board cannot meet cold admission
        # thresholds. Pause between trials if another large allocation appears.
        deadline = now() + 600
        while self.under_pressure(self.samples[-1]):
            if now() > deadline or now() - self.samples[-1][0] > 3:
                raise RuntimeError("GPU pressure: partial run preserved")
            sleep(2)

    @staticmethod
    def under_pressure(sample):
        _, _, _, free, temperature, _ = sample
        return free < 12_288 or temperature >= 85

    def during(self, start, end):
        rows = self.samples.copy()
        first = max((i for i, r in enumerate(rows) if r[0] <= start), default=0)
        return [
            [round((t - start) * 1000, 3), *data]
            for t, *data in rows[first:]
            if t <= end
        ]


class DeviceSpans:
    """Record GPU-stream intervals without synchronizing the two inference streams."""

    def __init__(self, first, last):
        self.events = []
        self.handles = [
            first.register_forward_pre_hook(self._begin),
            last.register_forward_hook(self._end),
        ]

    def _begin(self, *_):
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        self.events.append([now(), start, None, None])

    def _end(self, *_):
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        self.events[-1][2:] = [now(), end]

    def take(self, origin):
        # Each reader returns CPU tensors; each decode step already copies
        # argmax to the CPU. Read completed events outside the measured task.
        result = []
        for left, a, right, b in self.events:
            if b is None:
                raise RuntimeError("incomplete device span")
            b.synchronize()
            result.append(
                {
                    "start": round((left - origin) * 1000, 3),
                    "submitted": round((right - origin) * 1000, 3),
                    "cuda_ms": round(a.elapsed_time(b), 4),
                }
            )
        self.events.clear()
        return result

    def close(self):
        for handle in self.handles:
            handle.remove()
