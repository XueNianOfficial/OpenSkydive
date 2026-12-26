"""Direct CPython launch and a two-way process identity probe, without CUDA.

On this Windows host venv's python.exe starts a second process. Invoke CPython
directly, passing it the same venv entry point as the launcher would. A probe
must recover the same interpreter configuration and package locations. Never
accept an intervening PID, including when the program returned success.
"""

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

TOKEN = "OPENSKYDIVE_PULSE_SESSION"
LAUNCHER = "__PYVENV_LAUNCHER__"
ROOT = Path(__file__).resolve().parents[2]
LIBRARIES = ("openskydive", "torch", "transformers", "numpy", "playwright", "cv2")


def check(value, message):
    if not value:
        raise ValueError(message)


def interpreter(env):
    """Return a fresh environment. No changes to the supervisor or system."""
    opts = dict(env)
    check(LAUNCHER not in opts, "unexpected interpreter launcher override")
    if os.name == "nt" and sys.prefix != sys.base_prefix:
        base = sys._base_executable
        check(
            base
            and Path(base).is_file()
            and Path(base).resolve() != Path(sys.executable).resolve(),
            "cannot identify direct CPython binary",
        )
        opts[LAUNCHER] = sys.executable
        return base, opts
    return sys.executable, opts


def runtime_identity():
    """Private fingerprint. Paths are never returned in reports or console output."""
    paths = [
        sys.executable,
        sys.prefix,
        sys.base_prefix,
        sys._base_executable,
        *(importlib.util.find_spec(name).origin for name in LIBRARIES),
    ]
    check(
        LAUNCHER not in os.environ and all(p and Path(p).exists() for p in paths),
        "unresolved runtime",
    )
    encoded = json.dumps(
        [sys.version, *[os.path.normcase(os.path.abspath(p)) for p in paths]],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def creation_ticks(worker=None):
    """Query only ourselves or an already-owned process handle. No PID lookup."""
    check(os.name == "nt", "this collector requires Windows process creation times")
    import ctypes as ct
    from ctypes import wintypes as win

    api = ct.WinDLL("kernel32", use_last_error=True)
    api.GetCurrentProcess.argtypes = []
    api.GetCurrentProcess.restype = win.HANDLE
    times = api.GetProcessTimes
    times.argtypes = [win.HANDLE] + [ct.POINTER(win.FILETIME)] * 4
    times.restype = win.BOOL
    handle = api.GetCurrentProcess() if worker is None else worker._handle
    values = [win.FILETIME() for _ in range(4)]
    if not times(handle, *(ct.byref(v) for v in values)):
        raise ct.WinError(ct.get_last_error())
    return values[0].dwHighDateTime << 32 | values[0].dwLowDateTime


def request(session, supervisor, worker, created):
    check(
        type(session) is str
        and re.fullmatch("[a-f0-9]{32}", session)
        and type(supervisor) is type(worker) is int
        and supervisor > 0
        and worker > 0
        and supervisor != worker
        and type(created) is int
        and 0 < created < 2**64,
        "invalid process identity",
    )
    return {
        "session": session,
        "parent_pid": supervisor,
        "pid": worker,
        "created": created,
    }


def handshake(session, supervisor, worker, created):
    fields = request(session, supervisor, worker, created)
    return (json.dumps(fields, separators=(",", ":")) + "\n").encode("ascii")


def authenticate(launch, stream):
    """Reject an indirect process before creating a run or waiting for GPU idle."""
    pid, parent = os.getpid(), os.getppid()
    session = os.environ.get(TOKEN)
    check(
        session == launch.get("session")
        and type(launch.get("supervisor_pid")) is int
        and parent == launch["supervisor_pid"]
        and launch.get("runtime") == runtime_identity(),
        "supervisor, session or runtime mismatch",
    )
    created = creation_ticks()
    expected = handshake(session, parent, pid, created)
    check(stream.read(len(expected) + 1) == expected, "incorrect worker handshake")
    return request(session, parent, pid, created)


def verify_direct(launch, started, child, exited):
    """The parent, running worker, finished worker and process handle must agree."""
    expected = request(
        launch.get("session"),
        launch.get("supervisor_pid"),
        exited.get("pid"),
        exited.get("created"),
    )
    check(
        type(exited.get("status")) is int
        and exited["status"] == 0
        and type(exited.get("supervisor_pid")) is int
        and exited["supervisor_pid"] == expected["parent_pid"]
        and exited.get("session") == expected["session"]
        and type(launch.get("runtime")) is str
        and re.fullmatch("[0-9a-f]{64}", launch["runtime"]),
        "unmatched supervision record",
    )
    for actual in (started, child):
        check(
            all(
                type(actual.get(k)) is type(v) and actual[k] == v
                for k, v in expected.items()
            )
            and actual.get("runtime") == launch["runtime"],
            "direct worker identity missing or changed",
        )


def probe(fault=None):
    """Use the real launcher, pipe and identity check; no model imports or GPU."""
    check(
        fault in (None, "pid", "parent", "session", "runtime", "short", "created"),
        "unknown process probe",
    )
    token = os.urandom(16).hex()
    runtime = runtime_identity()
    supervisor = os.getpid()
    binary, env = interpreter(
        {
            **os.environ,
            TOKEN: token,
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "OPENSKYDIVE_PROBE_OWNER": str(supervisor),
            "OPENSKYDIVE_PROBE_RUNTIME": runtime if fault != "runtime" else "0" * 64,
        }
    )
    cmd = [binary, "-X", "utf8", "-B", "-m", "openskydive.transient.process"]
    with subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as worker:
        created = creation_ticks(worker)
        msg = handshake(
            token if fault != "session" else "0" * 32,
            supervisor + (fault == "parent"),
            worker.pid + (fault == "pid"),
            created + (fault == "created"),
        )
        out, err = worker.communicate(msg if fault != "short" else msg[:-1], timeout=20)
        status = worker.returncode
        pid = worker.pid
    if fault:
        check(
            status == 3 and out == b"" and err.strip() == b"identity rejected",
            "negative control failed to reject the exact handoff",
        )
        return False
    check(status == 0 and not err, "direct Python preflight failed")
    observed = json.loads(out)
    expected = request(token, supervisor, pid, created)
    check(
        observed == {**expected, "runtime": runtime, "model_imported": False}
        and observed["model_imported"] is False,
        "direct process, model-free state or import path mismatch",
    )
    return True


if __name__ == "__main__":
    launch = {
        "session": os.environ.get(TOKEN),
        "supervisor_pid": int(os.environ.get("OPENSKYDIVE_PROBE_OWNER", "0")),
        "runtime": os.environ.get("OPENSKYDIVE_PROBE_RUNTIME"),
    }
    try:
        who = authenticate(launch, sys.stdin.buffer)
    except ValueError:
        print("identity rejected", file=sys.stderr)
        sys.exit(3)
    print(
        json.dumps(
            {
                **who,
                "runtime": runtime_identity(),
                "model_imported": any(
                    m in sys.modules for m in ("torch", "transformers")
                ),
            }
        )
    )
