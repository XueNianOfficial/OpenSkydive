"""External Windows Job accounting. The one owned process starts suspended."""

import ctypes as ct
import os
import subprocess
import sys
from ctypes import wintypes as wt
from datetime import UTC, datetime
from time import perf_counter_ns as now
from time import sleep
from types import SimpleNamespace

from ..transient.process import creation_ticks, interpreter
from . import MS, require
from .store import fingerprint, read

LIMITS = 0x2000  # KILL_ON_JOB_CLOSE, no breakaway flags.


class Basic(ct.Structure):
    _fields_ = [
        ("process_time", ct.c_int64),
        ("job_time", ct.c_int64),
        ("flags", wt.DWORD),
        ("minimum", ct.c_size_t),
        ("maximum", ct.c_size_t),
        ("active", wt.DWORD),
        ("affinity", ct.c_size_t),
        ("priority", wt.DWORD),
        ("scheduling", wt.DWORD),
    ]


class Limits(ct.Structure):
    _fields_ = [
        ("basic", Basic),
        ("io", ct.c_uint64 * 6),
        ("memory", ct.c_size_t * 4),
    ]


class Accounting(ct.Structure):
    _fields_ = [
        ("user", ct.c_int64),
        ("kernel", ct.c_int64),
        ("period", ct.c_int64 * 2),
        ("faults", wt.DWORD),
        ("total", wt.DWORD),
        ("active", wt.DWORD),
        ("terminated", wt.DWORD),
    ]


def checked(result):
    if not result:
        raise ct.WinError(ct.get_last_error())
    return result


def deadline(stop):
    remaining = stop - datetime.now(UTC)
    return now() + int(remaining.total_seconds() * 1_000_000_000)


class Job:
    def __init__(self):
        require(
            sys.platform == "win32"
            and ct.sizeof(Limits) == 144
            and ct.sizeof(Accounting) == 48,
            "requires the original Windows ABI",
        )
        dll = ct.WinDLL("kernel32", use_last_error=True)

        def bind(name, ret, *args):
            func = getattr(dll, name)
            func.restype, func.argtypes = ret, args
            return func

        h, d, b, p = wt.HANDLE, wt.DWORD, wt.BOOL, wt.LPVOID
        self.create = bind("CreateJobObjectW", h, p, wt.LPCWSTR)
        self.configure = bind("SetInformationJobObject", b, h, d, p, d)
        self.query = bind("QueryInformationJobObject", b, h, d, p, d, p)
        self.assign = bind("AssignProcessToJobObject", b, h, h)
        self.contains = bind("IsProcessInJob", b, h, h, ct.POINTER(b))
        self.resume = bind("ResumeThread", d, h)
        self.terminate = bind("TerminateJobObject", b, h, wt.UINT)
        self.close = bind("CloseHandle", b, h)
        self.handle = None

    def start(self):
        self.handle = checked(self.create(None, None))
        settings = Limits()
        settings.basic.flags = LIMITS
        checked(self.configure(self.handle, 9, ct.byref(settings), ct.sizeof(settings)))
        actual = Limits()
        checked(self.query(self.handle, 9, ct.byref(actual), ct.sizeof(actual), None))
        require(actual.basic.flags == LIMITS, "unexpected breakaway or job limits")

    def account(self):
        result = Accounting()
        left = now()
        checked(self.query(self.handle, 1, ct.byref(result), ct.sizeof(result), None))
        right = now()
        return {
            "before": left,
            "after": right,
            "user": result.user,
            "kernel": result.kernel,
            "active": result.active,
            "total": result.total,
            "terminated": result.terminated,
            "faults": result.faults,
        }

    def attach(self, process):
        checked(self.assign(self.handle, process))
        present = wt.BOOL()
        checked(self.contains(process, self.handle, ct.byref(present)))
        require(bool(present.value), "no job membership")

    def drain(self, end, records):
        while True:
            state = self.account()
            records.append(state)
            if not state["active"]:
                return state
            require(now() < end, "owned descendants still running")
            sleep(0.010)


def _create(directory, arguments, env):
    import _winapi
    import msvcrt

    executable, options = interpreter(env)
    # Only the two temporary stdio handles may be inherited. Neither the Job
    # handle nor a handle to the supervisor is passed to the worker.
    with (directory / "console.log").open("xb") as log, open(os.devnull, "rb") as empty:
        stdin, stdout = (msvcrt.get_osfhandle(f.fileno()) for f in (empty, log))
        handles = [stdin, stdout]
        info = subprocess.STARTUPINFO(
            dwFlags=subprocess.STARTF_USESTDHANDLES,
            hStdInput=stdin,
            hStdOutput=stdout,
            hStdError=stdout,
            lpAttributeList={"handle_list": handles},
        )
        for h in handles:
            os.set_handle_inheritable(h, True)
        # The context managers close these private handles on both paths. There
        # is no fallible post-create reset before the owner receives the handles.
        return _winapi.CreateProcess(
            executable,
            subprocess.list2cmdline([executable, *arguments]),
            None,
            None,
            True,
            0x00000004 | subprocess.CREATE_NO_WINDOW,
            options,
            os.getcwd(),
            info,
        )


def anchor_matches(anchor, ticket, receipt, parent):
    return (
        anchor["ticket"] == fingerprint(ticket)
        and anchor["name"] == ticket["name"]
        and type(anchor["pid"]) is type(anchor["parent"]) is type(receipt["pid"]) is int
        and type(parent) is type(ticket["parent"]) is int
        and 0 < anchor["pid"] == receipt["pid"] != parent
        and parent > 0
        and anchor["parent"] == parent == ticket["parent"]
        and type(anchor["created_ticks"]) is type(receipt["created_ticks"]) is int
        and 0 < anchor["created_ticks"] == receipt["created_ticks"] < 2**64
        and anchor["runtime"] == ticket["runtime"]
    )


def run(directory, arguments, env, ticket, stop, receipt):
    """No retries. An exception keeps the receipt and stops the series."""
    import _winapi

    job = Job()
    receipt.update(
        limits=LIMITS,
        member=False,
        forced_exit=False,
        samples=[],
        drain=[],
        closed=False,
    )
    process = thread = None
    hard = deadline(stop)
    cutoff = hard - 5_000 * MS
    require(now() + 15_000 * MS < cutoff, "no session budget")
    try:
        job.start()
        receipt["created"] = now()
        process, thread, pid, _ = _create(directory, arguments, env)
        receipt.update(pid=pid, suspended=now())
        job.attach(process)
        receipt.update(assigned=now(), member=True)
        receipt.update(
            created_ticks=creation_ticks(SimpleNamespace(_handle=process)),
            initial=job.account(),
        )
        initial = receipt["initial"]
        require(
            initial["total"] == initial["active"] == 1
            and initial["user"] == initial["kernel"] == 0,
            "nonzero pre-resume accounting",
        )
        require(job.resume(thread) == 1, "invalid suspended thread state")
        receipt["resumed"] = now()
        clock = directory / "clock.json"
        while not clock.exists():
            require(
                now() < cutoff and datetime.now(UTC) < stop, "clock never published"
            )
            require(
                _winapi.WaitForSingleObject(process, 10) == _winapi.WAIT_TIMEOUT,
                "session exited during initialization",
            )
        anchor = read(clock)
        t0 = receipt["t0"] = anchor["t0"]
        require(
            anchor_matches(anchor, ticket, receipt, os.getpid())
            and type(t0) is int
            and now() < t0
            and t0 + 10_000 * MS < cutoff,
            "unusable or late CPU anchor",
        )
        for target in (t0, t0 + 10_000 * MS):
            while (remaining := target - now()) > 0:
                sleep(remaining / 1_000_000_000)
            receipt["samples"].append(job.account())
            sample = receipt["samples"][-1]
            require(
                sample["total"] >= sample["active"] >= 1 and sample["terminated"] == 0,
                "session left the Job before a CPU endpoint",
            )
        millis = min(cutoff, deadline(stop) - 5_000 * MS) - now()
        require(
            millis > 0 and _winapi.WaitForSingleObject(process, millis // MS) == 0,
            "child timeout",
        )
        receipt.update(exited=now(), status=_winapi.GetExitCodeProcess(process))
        receipt["final"] = job.drain(cutoff, receipt["drain"])
        require(
            receipt["status"] == 0
            and receipt["final"]["terminated"] == 0
            and receipt["final"]["total"] >= 2
            and now() < cutoff,
            "unsuccessful session exit",
        )
    finally:
        try:
            if process is not None and "final" not in receipt:
                if receipt["member"]:
                    if job.account()["active"]:
                        receipt["forced_exit"] = True
                        checked(job.terminate(job.handle, 124))
                    receipt["final"] = job.drain(hard, receipt["drain"])
                else:
                    # Assignment failed before the primary thread was resumed.
                    receipt["forced_exit"] = True
                    _winapi.TerminateProcess(process, 125)
                require(
                    _winapi.WaitForSingleObject(process, 2500) == 0,
                    "missing process exit",
                )
                receipt.update(status=_winapi.GetExitCodeProcess(process), exited=now())
        finally:
            try:
                if job.handle:
                    checked(job.close(job.handle))
            finally:
                try:
                    if thread:
                        _winapi.CloseHandle(thread)
                finally:
                    if process:
                        _winapi.CloseHandle(process)
            receipt["closed"] = True
