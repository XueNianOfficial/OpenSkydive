"""Windows owned job and pure parent supervisor for resource-only preflight.

No model/torch/tokenizer imports. Do not call the live supervisor without the
separately coordinated slot. The child must join its exact named job and
receive a matching go receipt before any GPU work.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes as w
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
import time

from . import matched_qwen_preflight as p

ROOT = Path(__file__).resolve().parents[2]
SESSION_ENV = "OPENSKYDIVE_MATCHED_PREFLIGHT_SESSION"
JOB_ENV = "OPENSKYDIVE_MATCHED_PREFLIGHT_JOB"
NO_WINDOW = 0x08000000 if os.name == "nt" else 0
# No shell, no broad process enumeration/kill. The named job contains only
# our launcher and actual child which independently joins before work.
JOB_OBJECT_ASSIGN_PROCESS = 0x1
JOB_OBJECT_QUERY = 0x4
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000


class _BasicLimit(ctypes.Structure):
    _fields_ = [("per_process_time", ctypes.c_longlong), ("per_job_time", ctypes.c_longlong),
                ("limit_flags", w.DWORD), ("min_working_set", ctypes.c_size_t),
                ("max_working_set", ctypes.c_size_t), ("active_process_limit", w.DWORD),
                ("affinity", ctypes.c_size_t), ("priority_class", w.DWORD),
                ("scheduling_class", w.DWORD)]


class _IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in (
        "reads", "writes", "other", "read_bytes", "write_bytes", "other_bytes")]


class _ExtendedLimit(ctypes.Structure):
    _fields_ = [("basic", _BasicLimit), ("io", _IoCounters), ("process_memory_limit", ctypes.c_size_t),
                ("job_memory_limit", ctypes.c_size_t), ("peak_process_memory", ctypes.c_size_t),
                ("peak_job_memory", ctypes.c_size_t)]


def _win():
    if os.name != "nt":
        raise p.PreflightError("preflight supervisor requires Windows owned job")
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
    k.CreateJobObjectW.restype = w.HANDLE
    k.OpenJobObjectW.argtypes = [w.DWORD, w.BOOL, w.LPCWSTR]
    k.OpenJobObjectW.restype = w.HANDLE
    k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    k.SetInformationJobObject.restype = w.BOOL
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    k.AssignProcessToJobObject.restype = w.BOOL
    k.IsProcessInJob.argtypes = [w.HANDLE, w.HANDLE, ctypes.POINTER(w.BOOL)]
    k.IsProcessInJob.restype = w.BOOL
    k.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
    k.OpenProcess.restype = w.HANDLE
    k.GetCurrentProcess.argtypes = []
    k.GetCurrentProcess.restype = w.HANDLE
    k.TerminateJobObject.argtypes = [w.HANDLE, w.UINT]
    k.TerminateJobObject.restype = w.BOOL
    k.CloseHandle.argtypes = [w.HANDLE]
    k.CloseHandle.restype = w.BOOL
    return k


class OwnedJob:
    def __init__(self, name):
        self.k = _win()
        ctypes.set_last_error(0)
        self.h = self.k.CreateJobObjectW(None, name)
        if not self.h:
            raise ctypes.WinError(ctypes.get_last_error())
        if ctypes.get_last_error() == 183:
            self.close()
            raise p.PreflightError("owned job name already exists")
        info = _ExtendedLimit()
        info.basic.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.k.SetInformationJobObject(self.h, 9, ctypes.byref(info), ctypes.sizeof(info)):
            self.close()
            raise p.PreflightError("cannot set exact owned-job kill-on-close")

    def add_launcher(self, process):
        # The venv launcher may already have created the Python child. This
        # best-effort assignment adds the launcher; actual child self-joins
        # and verifies membership before the parent can issue go.
        if process.poll() is not None:
            return False
        return bool(self.k.AssignProcessToJobObject(self.h, int(process._handle)))

    def terminate(self):
        if self.h:
            if not self.k.TerminateJobObject(self.h, 70):
                raise p.PreflightError("owned-job termination failed")

    def close(self):
        if getattr(self, "h", None):
            self.k.CloseHandle(self.h)
            self.h = None

    def contains_pid(self, pid):
        if type(pid) is not int or pid <= 0 or pid == os.getpid():
            return False
        handle = self.k.OpenProcess(0x1000, False, pid)  # exact PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            return self.contains(handle)
        finally:
            self.k.CloseHandle(handle)

    def contains(self, process_handle):
        yes = w.BOOL()
        if not self.k.IsProcessInJob(process_handle, self.h, ctypes.byref(yes)):
            raise p.PreflightError("cannot query exact experiment job")
        return bool(yes.value)


def join_parent_job(name):
    k = _win()
    h = k.OpenJobObjectW(JOB_OBJECT_ASSIGN_PROCESS | JOB_OBJECT_QUERY, False, name)
    if not h:
        raise p.PreflightError("actual child cannot open exact parent job")
    try:
        proc = k.GetCurrentProcess()
        yes = w.BOOL()
        if not k.IsProcessInJob(proc, h, ctypes.byref(yes)):
            raise p.PreflightError("cannot verify own job membership")
        if not yes.value and not k.AssignProcessToJobObject(h, proc):
            raise p.PreflightError("actual child cannot join exact parent job")
        yes = w.BOOL()
        if not k.IsProcessInJob(proc, h, ctypes.byref(yes)) or not yes.value:
            raise p.PreflightError("unverified actual child job membership")
    finally:
        # Parent is the sole long-lived job handle; its close kills members.
        k.CloseHandle(h)


def utc():
    return datetime.now(timezone.utc)


def parse_utc(value):
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        raise p.PreflightError("explicit UTC slot bounds required") from None
    if dt.tzinfo is None or dt.utcoffset().total_seconds() != 0:
        raise p.PreflightError("explicit UTC slot bounds required")
    return dt


def slot_remaining(start, end, now):
    if not start <= now < end:
        raise p.PreflightError("outside separately approved GPU slot")
    return min(p.TOTAL_SECONDS, (end - now).total_seconds() - p.EXIT_GUARD_SECONDS)


def write_new(path, value):
    # Write a complete exclusive temporary then rename atomically within
    # same authorized run directory; parent never reads half a receipt.
    path = Path(path)
    temp = path.with_name(path.name + ".part")
    if path.exists():
        raise p.PreflightError("occupied run receipt")
    with temp.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    # On Windows os.rename refuses an already existing destination.
    temp.rename(path)


def read_if(path):
    return p.load_json(path) if path.is_file() else None


def frozen_head(root, expected):
    if not re.fullmatch(r"[0-9a-f]{40}", expected):
        raise p.PreflightError("exact expected commit required")
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=root)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if status.strip() or head != expected:
        raise p.PreflightError("preflight source worktree is not clean frozen head")
    return head


def source_hashes(root):
    paths = (
        "openskydive/atlas/semantic.py", "openskydive/duplex/streams.py", "openskydive/duplex/__init__.py",
        "openskydive/duplex/plan_ir_v3.py", "openskydive/duplex/v3_language_route.py",
        "openskydive/duplex/contextual_navigation_v3.py", "openskydive/duplex/revision_navigation_v3.py",
        "openskydive/duplex/matched_transaction_shadow.py", "openskydive/duplex/matched_transaction_backend.py",
        "openskydive/duplex/matched_transaction_schedule.py", "openskydive/duplex/matched_transaction_replay.py",
        "openskydive/duplex/matched_transaction_score.py", "openskydive/duplex/transaction_ast.py",
        "openskydive/duplex/matched_qwen_preflight.py", "openskydive/duplex/matched_qwen_preflight_supervise.py",
        "openskydive/duplex/matched_qwen_preflight_worker.py",
        "research/duplex_transaction_ast_matched_qwen_preflight.md",
    )
    return {name: p.digest(root / name) for name in paths}


class BoardMonitor:
    """Own read-only monitor, independent of the GPU worker and its CUDA."""

    def __init__(self):
        self.samples = []
        self.error = None
        self.proc = None

    def __enter__(self):
        query = "utilization.gpu,memory.used,memory.free,temperature.gpu,power.draw"
        self.proc = subprocess.Popen(["nvidia-smi", "--id=0", "--query-gpu=" + query,
                                      "--format=csv,noheader,nounits", "--loop-ms=200"],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, creationflags=NO_WINDOW)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        return self

    def _read(self):
        try:
            for line in self.proc.stdout:
                busy, used, free, temperature, power = map(float, line.split(","))
                self.samples.append((time.monotonic(), busy, used, free, temperature, power))
        except Exception:
            self.error = "board telemetry parse/read failed"

    def latest(self, now):
        if self.error or not self.samples or now - self.samples[-1][0] > 3:
            return None
        return self.samples[-1]

    def __exit__(self, *_):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self.proc is not None:
            self.thread.join(timeout=5)
            self.proc.stdout.close()


def cold_ok(sample):
    return sample is not None and sample[1] <= p.COLD_UTIL_LIMIT and sample[3] >= p.COLD_FREE_MIB and sample[4] < p.BOARD_TEMP_LIMIT


def pressure(sample):
    return sample is None or sample[3] < p.BOARD_FREE_MIB or sample[4] >= p.BOARD_TEMP_LIMIT


def phase_budget(phase):
    if phase == "model_load":
        return p.LOAD_SECONDS
    if phase == "release":
        return 30
    if phase == "postfingerprint":
        return 30
    return dict((name, cap) for name, _, cap in p.CALLS).get(phase)


PHASES = ("model_load", *(x[0] for x in p.CALLS), "release", "postfingerprint")


def validate_phases(rows, session, pid):
    if not rows or len(rows) > len(PHASES):
        raise p.PreflightError("invalid phase receipt count")
    for i, row in enumerate(rows, 1):
        if (row.get("session") != session or row.get("pid") != pid or row.get("number") != i
                or row.get("phase") != PHASES[i-1] or row.get("cap_seconds") != phase_budget(PHASES[i-1])):
            raise p.PreflightError("unexpected exact phase receipt")
    return rows[-1]


def cpu_ready_ok(cpu):
    try:
        limits = cpu["limits"]
        facts = cpu["static_canaries"]
        if tuple((x["name"], x["arm"]) for x in facts) != p.STATIC_CANARY_KEYS:
            return False
        if any(any(type(x[k]) is not int or x[k] < 1 for k in ("prompt_tokens", "output_tokens"))
               or any(type(x[k]) is not str or re.fullmatch(r"[0-9a-f]{64}", x[k]) is None
                      for k in ("prompt_sha256", "raw_sha256")) for x in facts):
            return False
        selected = p.choose_tiers(max(x["prompt_tokens"] for x in facts),
                                  max(x["output_tokens"] for x in facts), cpu["context_limit"])
        files = cpu["fingerprint"]["files"]
        if (not (p.REQUIRED_CONFIG | set(p.EXPECTED_SHARDS)) <= files.keys()
                or not files.keys() <= (p.REQUIRED_CONFIG | p.OPTIONAL_CONFIG | set(p.EXPECTED_SHARDS))
                or any(type(x["bytes"]) is not int or x["bytes"] < 0 or type(x["sha256"]) is not str
                       or re.fullmatch(r"[0-9a-f]{64}", x["sha256"]) is None for x in files.values())
                or cpu["fingerprint"]["manifest_sha256"] != p._json_digest(files)):
            return False
        return (cpu["static_only"] is True and cpu["fingerprint"]["revision"] == p.EXPECTED_REVISION
                and all(files[name]["sha256"] == sha for name, sha in {**p.EXPECTED_SHARDS, **p.EXPECTED_TOKENIZER}.items())
                and cpu["fingerprint"]["weight_bytes"] == p.EXPECTED_WEIGHT_BYTES
                and type(cpu["cpu_threads"]) is int and 1 <= cpu["cpu_threads"] <= 4
                and limits == {"max_new_tokens": selected.max_new_tokens,
                               "max_prompt_tokens": selected.max_prompt_tokens})
    except (p.PreflightError, TypeError, ValueError, KeyError):
        return False

def enough_gpu_window(remaining):
    return remaining >= p.LOAD_SECONDS + sum(cap for _, _, cap in p.CALLS) + p.FINALIZATION_SECONDS


def run_path(root, run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{1,63}", run_id):
        raise p.PreflightError("invalid fresh resource run identifier")
    base = (root / "artifacts" / "duplex" / "matched_qwen_preflight").resolve()
    path = (base / run_id).resolve()
    if not base.is_relative_to(root.resolve()) or path.parent != base or path.exists():
        raise p.PreflightError("unsafe/occupied resource run directory")
    path.mkdir(parents=True, exist_ok=False)
    return path


def supervise(run_id, *, root, model_directory, expected_head, slot_start, slot_end):
    """Live entry: only after separately authorized exclusive GPU slot."""
    root = Path(root).resolve(strict=True)
    frozen_head(root, expected_head)
    available = slot_remaining(slot_start, slot_end, utc())
    if available < 680:  # cold admission, model and fixed call reserve.
        raise p.PreflightError("insufficient whole preflight slot")
    model = Path(model_directory).resolve(strict=True)
    path = run_path(root, run_id)
    token = secrets.token_hex(24)
    job_name = "Local\\OpenSkydiveMatchedPreflight-" + token
    hashes = source_hashes(root)
    deadline = time.monotonic() + available
    write_new(path / "launch.json", {"session": token, "head": expected_head, "expected_sources": hashes,
              "slot_start": slot_start.isoformat(), "slot_end": slot_end.isoformat(), "started_utc": utc().isoformat(),
              "absolute_available_seconds": available, "gpu_id": 0, "direct_python": True})
    env = {**os.environ, SESSION_ENV: token, JOB_ENV: job_name,
           "OPENSKYDIVE_MODEL_DIR": str(model), "CUDA_VISIBLE_DEVICES": "0",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
           "USE_HUB_KERNELS": "0", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "PYTHONDONTWRITEBYTECODE": "1"}
    proc = None
    job = None
    ready = cpu = None
    admitted = False
    final = None
    exit_status = None
    stop_reason = None
    stop_at = None
    cold_since = None
    cpu_ready_at = None
    verified_actual_job = False
    phase_since = None
    phase_name = None
    previous_phase_number = 0
    monitor = None
    launched = time.monotonic()
    launcher_assigned = False

    def stop(reason):
        nonlocal stop_reason, stop_at
        if stop_reason is None:
            stop_reason, stop_at = reason, time.monotonic()
            write_new(path / "stop.json", {"session": token, "reason": reason, "utc": utc().isoformat()})

    try:
        job = OwnedJob(job_name)
        with (path / "console.log").open("xb") as output, BoardMonitor() as monitor:
            proc = subprocess.Popen([sys.executable, "-X", "utf8", "-B", "-m",
                                     "openskydive.duplex.matched_qwen_preflight_worker", run_id],
                                    cwd=root, env=env, stdout=output, stderr=subprocess.STDOUT,
                                    creationflags=NO_WINDOW)
            launcher_assigned = job.add_launcher(proc)
            while proc.poll() is None:
                now = time.monotonic()
                if now >= deadline or utc() >= slot_end:
                    stop("absolute slot deadline")
                    job.terminate()
                    break
                if stop_at is not None and now - stop_at >= 2:
                    job.terminate()
                    break
                ready = ready or read_if(path / "ready.json")
                if ready is None and now - launched > 15:
                    stop("actual child did not join owned job")
                if ready is not None and not verified_actual_job:
                    if (ready.get("session") != token or not ready.get("job_joined")
                            or not job.contains_pid(ready.get("pid"))):
                        stop("invalid actual child ready/job membership")
                    else:
                        verified_actual_job = True
                cpu = cpu or read_if(path / "cpu_ready.json")
                if cpu is not None and cpu_ready_at is None:
                    cpu_ready_at = now
                    if (not verified_actual_job or ready is None or cpu.get("session") != token
                            or cpu.get("pid") != ready.get("pid") or not cpu_ready_ok(cpu)):
                        stop("invalid CPU preflight receipt")
                if cpu is None and now - launched > 90:
                    stop("local CPU fingerprint/syntax preparation timeout")
                if cpu is not None and not admitted and stop_reason is None:
                    if not cold_ok(monitor.latest(now)):
                        cold_since = None
                    elif cold_since is None:
                        cold_since = now
                    elif now - cold_since >= p.COLD_STABLE_SECONDS:
                        if not enough_gpu_window(min(deadline - now, (slot_end - utc()).total_seconds())):
                            stop("insufficient remaining fixed GPU window")
                        else:
                            write_new(path / "go.json", {"session": token, "pid": ready["pid"],
                                      "slot_end": slot_end.isoformat(),
                                      "remaining_seconds": min(deadline - now, (slot_end - utc()).total_seconds())})
                            admitted = True
                    if cpu_ready_at is not None and now - cpu_ready_at > p.COLD_WAIT_SECONDS:
                        stop("cold GPU admission timeout")
                if admitted and stop_reason is None:
                    if pressure(monitor.latest(now)):
                        stop("board pressure or lost telemetry")
                    phases = sorted(path.glob("phase-*.json"))
                    if phases:
                        try:
                            phase = validate_phases([p.load_json(x) for x in phases], token, ready["pid"])
                        except p.PreflightError:
                            stop("phase provenance/order mismatch")
                        else:
                            n = phase["number"]
                            if n < previous_phase_number:
                                stop("phase rollback")
                            elif n != previous_phase_number:
                                previous_phase_number, phase_name, phase_since = n, phase["phase"], now
                            elif phase_since is not None and now - phase_since > phase_budget(phase_name):
                                stop("fixed workload phase deadline")
                time.sleep(.1)
            try:
                exit_status = proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                job.terminate()
                exit_status = proc.wait(timeout=5)
            final = read_if(path / "terminal.json")
    except Exception as exc:
        stop_reason = stop_reason or type(exc).__name__
        if job is not None:
            try:
                job.terminate()
            except Exception:
                pass
        if proc is not None:
            try:
                exit_status = proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                # Popen is our exact launcher; actual worker is in owned job.
                proc.terminate()
                exit_status = proc.wait(timeout=5)
    finally:
        if job is not None:
            job.close()
        samples = [] if monitor is None else monitor.samples
        write_new(path / "board.json", {"samples": [[round(t-launched, 4), *r] for t, *r in samples],
                                        "entire_board_not_per_operation": True})
        success = False
        try:
            ready = ready or read_if(path / "ready.json")
            cpu = cpu or read_if(path / "cpu_ready.json")
            final = final or read_if(path / "terminal.json")
            released = read_if(path / "gpu_released.json")
            frozen_head(root, expected_head)
            success = bool(exit_status == 0 and stop_reason is None and verified_actual_job and ready and cpu
                           and admitted and final and released and released.get("session") == token
                           and released.get("pid") == ready.get("pid") and final.get("session") == token
                           and final.get("pid") == ready.get("pid") and final.get("post_fingerprint_match") is True
                           and final.get("calls") == len(p.CALLS) and final.get("resource_pass") is True
                           and source_hashes(root) == hashes)
        except Exception:
            stop_reason = stop_reason or "postflight provenance/receipt verification failed"
        write_new(path / "exit.json", {"session": token, "launcher_pid": proc.pid if proc else None,
                  "launcher_assigned": launcher_assigned, "actual_pid": ready.get("pid") if ready else None,
                  "exit_code": exit_status, "admitted": admitted, "stop_reason": stop_reason,
                  "resource_pass": success, "ended_utc": utc().isoformat(),
                  "files": {x.name: p.digest(x) for x in sorted(path.iterdir()) if x.is_file()}})
    return 0 if success else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--model-directory", required=True)
    parser.add_argument("--expected-head", required=True)
    parser.add_argument("--slot-start-utc", required=True)
    parser.add_argument("--slot-end-utc", required=True)
    parser.add_argument("--execute-approved-resource-preflight", action="store_true")
    args = parser.parse_args()
    if not args.execute_approved_resource_preflight:
        raise SystemExit("explicit coordinated resource preflight approval flag required")
    raise SystemExit(supervise(args.run_id, root=ROOT, model_directory=args.model_directory,
                               expected_head=args.expected_head, slot_start=parse_utc(args.slot_start_utc),
                               slot_end=parse_utc(args.slot_end_utc)))
