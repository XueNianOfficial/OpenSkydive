"""Local, single-use receipts and resource checks shared by all stages."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import cache
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from openskydive.desktop_data.common import file_digest
from .protocol import (SCHEMA, LIMIT_BYTES, LIMIT_SECONDS, PILOT_SECONDS, protocol, require,
                       read_verified, fingerprint, save)


def utc():
    return datetime.now(timezone.utc)


def parse_time(value):
    result = datetime.fromisoformat(value)
    require(result.tzinfo is not None, "deadline requires a time zone")
    return result.astimezone(timezone.utc)


def check_plan(lock: Path, expected: str):
    require(file_digest(lock) == expected == fingerprint(protocol()), "unregistered plan or source drift")


def inventory(folder: Path, expected=None):
    paths = {}
    for p in sorted(folder.rglob("*")):
        require(not p.is_symlink() and not p.is_junction(), "linked evidence path")
        if p.is_file() and p != folder / "result.json":
            paths[p.relative_to(folder).as_posix()] = p
    if expected is not None:
        # Reject unregistered files before reading any payload.
        require(paths.keys() == expected.keys(), "upstream records changed")
    return {name: {"bytes": p.stat().st_size, "sha256": file_digest(p)} for name, p in paths.items()}


def receipt(folder: Path, expected: str, stage: str, plan: str):
    require(not (folder / "failure.json").exists(), "incomplete upstream stage")
    value = read_verified(folder / "result.json", expected)
    require(value["status"] == "complete" and value["schema"] == SCHEMA
            and value["stage"] == stage and value["plan"] == plan, "unrelated or incomplete receipt")
    require(inventory(folder, value["files"]) == value["files"], "upstream records changed")
    original = read_verified(folder / "start.json", value["files"]["start.json"]["sha256"])
    require(all(value.get(k) == v for k, v in original.items()), "stage metadata changed")
    start, opened, finished, deadline = (parse_time(value[k]) for k in
                                         ("session_start", "started_utc", "finished_utc", "deadline_utc"))
    limit = PILOT_SECONDS if stage == "pilot" else LIMIT_SECONDS
    require(start <= opened <= finished <= deadline and (deadline-start).total_seconds() <= limit,
            "invalid stage window")
    return value


def stage_state(folder: Path):
    if not folder.exists():
        return "not_started"
    if (folder / "failure.json").exists():
        return "failed"
    return "unverified_marker" if (folder / "result.json").exists() else "interrupted_or_running"


@cache
def windows_counter():
    """Declare the structure once. ctypes caches a pointer type for each distinct structure."""
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                    *((k, ctypes.c_size_t) for k in
                      ("peak", "rss", "pp", "p", "np", "n", "pagefile", "max_pagefile"))]

    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    query.restype = wintypes.BOOL
    handle = ctypes.windll.kernel32.GetCurrentProcess
    handle.restype = wintypes.HANDLE

    def read():
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not query(handle(), ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return counters.rss, counters.peak

    return read


def host_memory():
    """Current RSS and lifetime RSS high-water mark, both in bytes."""
    if sys.platform == "win32":
        return windows_counter()()
    if sys.platform.startswith("linux"):
        fields = {line.split(":")[0]: int(line.split()[1]) * 1024
                  for line in Path("/proc/self/status").read_text().splitlines()
                  if line.startswith(("VmRSS:", "VmHWM:"))}
        return fields["VmRSS"], fields["VmHWM"]
    raise RuntimeError("unsupported host counter platform")


def configure():
    require(torch.cuda.device_count() == 1, "expose one exclusive logical GPU")
    free, total = torch.cuda.mem_get_info(0)
    require(free >= LIMIT_BYTES and torch.cuda.is_bf16_supported(), "insufficient GPU memory or BF16")
    torch.cuda.set_per_process_memory_fraction(min(1., LIMIT_BYTES / total), 0)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    return dict(device=torch.cuda.get_device_name(0), total_bytes=total,
                capability=list(torch.cuda.get_device_capability(0)), torch=str(torch.__version__),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), numpy=np.__version__,
                python=platform.python_version(), platform=platform.platform(),
                threads=torch.get_num_threads(), interop=torch.get_num_interop_threads())


class Budget:
    """The time window includes setup, scoring and persistence of evidence across process boundaries."""

    def __init__(self, start: datetime, until: datetime, pilot=False):
        self.device = torch.device("cuda:0")
        limit = PILOT_SECONDS if pilot else LIMIT_SECONDS
        self.start = start
        self.deadline = min(until.timestamp(), start.timestamp() + limit)
        self.remaining = self.deadline - time.time()
        self.begin = time.perf_counter()
        require(self.remaining > 0, "expired window")
        self.reset()

    def reset(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        self.max_rss = 0
        self.max_device_used = 0
        self.check()

    def check(self):
        if time.time() >= self.deadline or time.perf_counter() - self.begin >= self.remaining:
            raise TimeoutError("registered time limit")
        if torch.cuda.max_memory_reserved(0) > LIMIT_BYTES:
            raise MemoryError("reserved GPU memory limit")
        rss, peak = host_memory()
        self.max_rss = max(self.max_rss, rss)
        free, capacity = torch.cuda.mem_get_info(0)
        self.max_device_used = max(self.max_device_used, capacity-free)
        return dict(host_rss_bytes=rss, max_sampled_rss_bytes=self.max_rss,
                    process_peak_rss_bytes=peak, gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
                    device_max_sampled_used_bytes=self.max_device_used,
                    gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(0))


class Stage:
    """The final marker is created last. Partial directories are never resumed or overwritten."""

    def __init__(self, path, stage, registration, budget, upstream, environment):
        self.path, self.stage, self.plan = path, stage, registration
        self.budget, self.upstream, self.environment = budget, upstream, environment
        self.start = utc()
        self.closed = False

    def __enter__(self):
        self.path.mkdir(parents=True, exist_ok=False)
        self.meta = dict(schema=SCHEMA, stage=self.stage, plan=self.plan, upstream=self.upstream,
                         started_utc=self.start.isoformat(), environment=self.environment,
                         session_start=self.budget.start.isoformat(), pid=os.getpid(),
                         deadline_utc=datetime.fromtimestamp(self.budget.deadline, timezone.utc).isoformat())
        save(self.path / "start.json", self.meta)
        return self

    def complete(self, summary):
        require(not self.closed, "duplicate completion")
        files = inventory(self.path)
        require(fingerprint(protocol()) == self.plan, "source changed during stage")
        self.budget.check()
        record = dict(**self.meta, finished_utc=utc().isoformat(), status="complete",
                      files=files, output_bytes=sum(v["bytes"] for v in files.values()), summary=summary)
        key = save(self.path / "result.json", record)
        self.closed = True
        print(self.stage, key, flush=True)
        return key

    def __exit__(self, kind, value, traceback):
        if not self.closed:
            save(self.path / "failure.json", {"status": "failed", "utc": utc().isoformat(),
                 "exception": kind.__name__ if kind else "missing completion"})
            require(kind is not None, "missing explicit completion")
