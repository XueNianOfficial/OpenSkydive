"""Direct Windows CPython and one physical CUDA UUID binding.

Adapted from the project's reviewed pulse direct-process/physical-card
contract. No model, CUDA, or SMI query on import. SMI is called only by
the explicitly approved live parent, never by CPU controls.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes as w
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from uuid import UUID

from .matched_qwen_preflight import PreflightError

LAUNCHER = "__PYVENV_LAUNCHER__"
LIBRARIES = ("openskydive", "torch", "transformers", "numpy")


def direct_interpreter(env):
    opts = dict(env)
    if LAUNCHER in opts:
        raise PreflightError("unexpected interpreter launcher override")
    if os.name == "nt" and sys.prefix != sys.base_prefix:
        base = sys._base_executable
        if not base or not Path(base).is_file() or Path(base).resolve() == Path(sys.executable).resolve():
            raise PreflightError("cannot identify direct CPython binary")
        opts[LAUNCHER] = sys.executable
        return base, opts
    return sys.executable, opts


def runtime_identity():
    # Only a private digest; no system paths in returned metadata.
    if LAUNCHER in os.environ:
        raise PreflightError("unexpected live launcher override")
    paths = [sys.executable, sys.prefix, sys.base_prefix, sys._base_executable]
    for name in LIBRARIES:
        spec = importlib.util.find_spec(name)
        paths.append(spec.origin if spec is not None else None)
    if not all(x and Path(x).exists() for x in paths):
        raise PreflightError("unresolved direct runtime")
    text = json.dumps([sys.version, *[os.path.normcase(os.path.abspath(x)) for x in paths]],
                      ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def creation_ticks(process=None):
    if os.name != "nt":
        raise PreflightError("Windows process creation time required")
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.argtypes = []
    k.GetCurrentProcess.restype = w.HANDLE
    k.GetProcessTimes.argtypes = [w.HANDLE] + [ctypes.POINTER(w.FILETIME)] * 4
    k.GetProcessTimes.restype = w.BOOL
    handle = k.GetCurrentProcess() if process is None else int(process._handle)
    values = [w.FILETIME() for _ in range(4)]
    if not k.GetProcessTimes(handle, *(ctypes.byref(x) for x in values)):
        raise ctypes.WinError(ctypes.get_last_error())
    return values[0].dwHighDateTime << 32 | values[0].dwLowDateTime


def identity(session, parent_pid, pid, created, runtime):
    if (type(session) is not str or re.fullmatch(r"[0-9a-f]{48}", session) is None
            or type(parent_pid) is not int or parent_pid <= 0 or type(pid) is not int or pid <= 0 or pid == parent_pid
            or type(created) is not int or not 0 < created < 2**64
            or type(runtime) is not str or re.fullmatch(r"[0-9a-f]{64}", runtime) is None):
        raise PreflightError("invalid exact direct process identity")
    return {"session": session, "parent_pid": parent_pid, "pid": pid,
            "created": created, "runtime": runtime}


def matches_identity(record, expected):
    return (type(record) is dict and type(expected) is dict
            and all(type(record.get(k)) is type(v) and record[k] == v for k,v in expected.items()))


def normalize_uuid(value):
    try:
        return "GPU-" + str(UUID(str(value).removeprefix("GPU-")))
    except (ValueError, TypeError, AttributeError):
        raise PreflightError("invalid physical CUDA UUID") from None


def parse_physical_inventory(text, existing_mask):
    lines = text.strip().splitlines()
    if len(lines) != 1:
        raise PreflightError("resource preflight requires exactly one physical board")
    fields = [x.strip() for x in lines[0].split(",")]
    if len(fields) != 2 or fields[0] != "0" or fields[1] != normalize_uuid(fields[1]):
        raise PreflightError("invalid physical board identity")
    if existing_mask is not None and existing_mask != fields[1]:
        raise PreflightError("existing CUDA visibility conflicts with selected physical UUID")
    return fields[1]


def valid_driver_version(value):
    return type(value) is str and re.fullmatch(r"[0-9]{2,5}(?:\.[0-9]{1,4}){1,3}", value) is not None


def parse_physical_snapshot(text, existing_mask):
    lines = text.strip().splitlines()
    if len(lines) != 1:
        raise PreflightError("resource preflight requires exactly one physical board")
    fields = [x.strip() for x in lines[0].split(",")]
    if len(fields) != 3 or not valid_driver_version(fields[2]):
        raise PreflightError("missing or invalid physical driver version")
    physical = parse_physical_inventory(",".join(fields[:2]), existing_mask)
    return {"physical_uuid": physical, "driver_version": fields[2]}


def physical_device():
    # One independent parent query: physical board and its actual driver,
    # separately from the later PyTorch/CUDA toolkit version. Only live
    # approved supervisor calls here; CPU controls replace check_output.
    text = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,driver_version",
                                    "--format=csv,noheader,nounits"], text=True, timeout=10)
    return parse_physical_snapshot(text, os.environ.get("CUDA_VISIBLE_DEVICES"))


def bind_cuda(expected, cuda, mask):
    # Only after exact parent go and before any model allocation.
    if (expected != normalize_uuid(expected) or mask != expected or cuda.device_count() != 1
            or cuda.current_device() != 0 or normalize_uuid(cuda.get_device_properties(0).uuid) != expected):
        raise PreflightError("logical CUDA device differs from admitted physical board")
    return expected
