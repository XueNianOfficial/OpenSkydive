"""Optional exact-owned-HWND WGC bridge provider; never used by default.

No capture/device is created on import or API probe. A future explicit native
request may arm a direct child helper for the one exact root HWND owned by this
Python process. No monitor, picker, screen-grab or PrintWindow fallback exists.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass, asdict
import hashlib
import math
import os
from pathlib import Path
import secrets
import subprocess
import threading
import time
import uuid
from typing import Any, Callable

import numpy as np

from . import ARENA_H, ARENA_W
from .passive_scene_runner import (
    FULL_H, WITNESS_H, ReadyScene, decode_visual_witness, scene_digest, witness_hex,
)

BACKEND = "owned_hwnd_wgc_createforwindow"
INPUT_BACKEND = "passive_only_no_input"
HELPNAME = "openskydive_wgc_owned.exe"
MAX_RGB_BYTES = ARENA_W * FULL_H * 3
QPC_TICKS_PER_SECOND = 10_000_000
MAX_LINE = 512
MAX_NATIVE_FRAMES = 16


class WgcBoundaryError(RuntimeError):
    """A live owned-session or freshness boundary could not be proved."""


class WgcQpcRejection(WgcBoundaryError):
    """Structured numeric timing rejection; no raw pixels or private challenge."""
    def __init__(self, reasons: tuple[str,...], ready: int, stamp: int, begin: int, end: int,
                 received_qpc: int, previous: int|None=None):
        self.reasons=reasons
        self.ready=ready;self.stamp=stamp;self.begin=begin;self.end=end
        self.received_qpc=received_qpc;self.previous=previous
        prefix=("Duplicate or nonmonotonic WGC frame QPC stamp" if reasons==("frame_nonmonotonic",)
                else "WGC frame stale or QPC causality invalid")
        super().__init__(prefix+" ["+",".join(reasons)+f"] ready={ready} frame={stamp} begin={begin} end={end} recv={received_qpc} tol=100000"+
                         (f" previous={previous}" if previous is not None else ""))

    def diagnostic_record(self) -> dict[str,Any]:
        return {"schema_version":1,"reason_codes":list(self.reasons),"ready_qpc_100ns":self.ready,
                "frame_qpc_100ns":self.stamp,"capture_begin_qpc_100ns":self.begin,
                "capture_end_qpc_100ns":self.end,"parent_receive_qpc_100ns":self.received_qpc,
                "receive_tolerance_100ns":100_000,"previous_frame_qpc_100ns":self.previous}


class WgcHelperFutureTimeout(WgcBoundaryError):
    """Strict helper discarded future-timestamp candidates; emitted no FRAME."""
    def __init__(self,ready:int,stamp:int,begin:int,end:int,count:int,received_qpc:int,late:bool):
        self.ready=ready;self.stamp=stamp;self.begin=begin;self.end=end;self.count=count
        self.received_qpc=received_qpc;self.late=late
        super().__init__(f"Owned strict WGC helper discarded future frame(s) until deadline: ready={ready} frame={stamp} begin={begin} end={end} discarded={count}")
    def diagnostic_record(self)->dict[str,Any]:
        return {"schema_version":1,"reason_code":"helper_future_frame_discard_timeout","ready_qpc_100ns":self.ready,
                "last_frame_qpc_100ns":self.stamp,"capture_begin_qpc_100ns":self.begin,"capture_end_qpc_100ns":self.end,
                "discarded_count":self.count,"parent_receive_qpc_100ns":self.received_qpc,"received_after_ready_deadline":self.late}


def _check_strict_helper_error(header:str,ready_qpc:int,received_at:float,deadline:float)->None:
    """Recognize only the candidate's fixed numeric ERROR; never a success path."""
    prefix="ERROR WGC strict_future_frame_timeout "
    if not header.startswith(prefix):return
    fields=header[len(prefix):].split();names=("ready","frame","begin","end","discarded")
    if len(fields)!=len(names):raise WgcBoundaryError("Malformed strict WGC helper future timeout diagnostic")
    values=[]
    for name,field in zip(names,fields):
        key,sep,value=field.partition("=")
        if key!=name or sep!="=" or not 1<=len(value)<=20 or any(c not in "0123456789" for c in value):
            raise WgcBoundaryError("Malformed strict WGC helper future timeout diagnostic")
        numeric=int(value)
        if numeric>(1<<64)-1:raise WgcBoundaryError("Out-of-range strict WGC helper future timeout diagnostic")
        values.append(numeric)
    ready,stamp,begin,end,count=values
    if ready!=ready_qpc or not ready<=begin<=end<stamp or not 1<=count<=100_000:
        raise WgcBoundaryError("Invalid strict WGC helper future timeout diagnostic")
    raise WgcHelperFutureTimeout(ready,stamp,begin,end,count,int(received_at*QPC_TICKS_PER_SECOND),received_at>=deadline)


def _validate_frame_qpc(ready_qpc: int, stamp: int, begin: int, end: int, received_at: float) -> None:
    """Same original compound gate, with safe numeric diagnostics on rejection.

    No tolerance, freshness or acceptance behavior is relaxed. The five checks
    are exactly the original ready<=stamp<=end and ready<=begin<=end<=recv+100000.
    """
    recv_qpc=int(received_at*QPC_TICKS_PER_SECOND)
    bad=[]
    if stamp<ready_qpc:bad.append("frame_before_ready")
    if stamp>end:bad.append("frame_after_capture_end")
    if begin<ready_qpc:bad.append("capture_begin_before_ready")
    if end<begin:bad.append("capture_end_before_begin")
    if end>recv_qpc+100_000:bad.append("capture_end_after_receive_tolerance")
    if bad:raise WgcQpcRejection(tuple(bad),ready_qpc,stamp,begin,end,recv_qpc)


@dataclass(frozen=True)
class WindowAttestation:
    hwnd: int
    pid: int
    tid: int
    creation_filetime: int
    left: int
    top: int
    width: int
    height: int
    input_tick: int

    def command(self, challenge: str) -> str:
        if not (len(challenge) == 64 and all(c in "0123456789abcdef" for c in challenge)):
            raise WgcBoundaryError("Malformed private helper challenge")
        return (f"ARM {self.hwnd} {self.pid} {self.tid} {self.creation_filetime} "
                f"{self.left} {self.top} {self.width} {self.height} {self.input_tick} {challenge}")


@dataclass(frozen=True)
class WgcOwnedFrame:
    content_rgb: np.ndarray
    witness_rgb: np.ndarray
    rgb_sha256: str
    witness_sha256: str
    full_rgb_sha256: str
    witness_hex: str
    qpc_frame_100ns: int
    qpc_capture_start_100ns: int
    qpc_capture_end_100ns: int
    received_at: float
    run_id: str
    session_id: str
    helper_sha256: str
    owner: WindowAttestation
    ready_generation: int
    ready_digest: str
    ready_published_at: float
    ready_deadline: float
    file_sha256: str | None = None  # not persisted by this provider
    capture_backend: str = BACKEND
    input_backend: str = INPUT_BACKEND

    def artifact_metadata(self) -> dict[str, Any]:
        """Metadata for a *future* WGC-specific writer, not a persisted manifest."""
        return {
            "run_id":self.run_id,"session_id":self.session_id,
            "capture_backend":self.capture_backend,"input_backend":self.input_backend,
            "helper_sha256":self.helper_sha256,"owner":asdict(self.owner),
            "ready_generation":self.ready_generation,"ready_digest":self.ready_digest,
            "ready_published_at":self.ready_published_at,"ready_deadline":self.ready_deadline,
            "qpc_frame_100ns":self.qpc_frame_100ns,
            "qpc_capture_start_100ns":self.qpc_capture_start_100ns,
            "qpc_capture_end_100ns":self.qpc_capture_end_100ns,"received_at":self.received_at,
            "rgb_sha256":self.rgb_sha256,"witness_sha256":self.witness_sha256,
            "full_rgb_sha256":self.full_rgb_sha256,"witness_hex":self.witness_hex,
            "file_sha256":self.file_sha256,
        }


def _creation_filetime() -> int:
    if os.name != "nt":
        raise WgcBoundaryError("WGC requires Windows")
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME))
    c, e, k, u = [wintypes.FILETIME() for _ in range(4)]
    if not kernel.GetProcessTimes(kernel.GetCurrentProcess(), ctypes.byref(c), ctypes.byref(e),
                                  ctypes.byref(k), ctypes.byref(u)):
        raise WgcBoundaryError("Cannot attest current owner process creation time")
    return (int(c.dwHighDateTime) << 32) | int(c.dwLowDateTime)


def attest_current_owned_window(guard: Any) -> WindowAttestation:
    # Imports/real OS queries only on explicit arming, not module import.
    from .native_guard import window_identity, root_of, session_last_input_tick, session_input_idle_ms, external_held_input
    if (not guard.targeted_only or guard.owner_pid != os.getpid()
            or len(guard.identities) != 1 or guard.backdrop not in guard.identities):
        raise WgcBoundaryError("Only one exact current-process passive owned root can be armed")
    guard.require_live_session()
    guard.scene()
    hwnd = int(guard.backdrop)
    identity = window_identity(hwnd)
    if identity != guard.identities[hwnd] or root_of(hwnd) != hwnd:
        raise WgcBoundaryError("Owned HWND identity changed before bridge arming")
    l, t, r, b = guard.bounds
    tick = session_last_input_tick()
    if ((r - l, b - t) != (ARENA_W, FULL_H) or tick != guard.input_tick
            or session_input_idle_ms() < 5000 or external_held_input()):
        raise WgcBoundaryError("Exact 960x624 owned client or input witness mismatch")
    return WindowAttestation(hwnd, identity.pid, identity.tid, _creation_filetime(),
                             l, t, r-l, b-t, tick)


def _validate_helper(path: Path, expected_sha256: str) -> Path:
    path = path.resolve(strict=True)
    if not path.is_file() or path.name.casefold() != HELPNAME.casefold():
        raise WgcBoundaryError("Unexpected WGC helper executable path")
    if not isinstance(expected_sha256,str) or len(expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_sha256):
        raise WgcBoundaryError("Invalid reviewed helper hash")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise WgcBoundaryError("WGC helper binary hash differs from reviewed build")
    return path


def api_probe(helper_path: Path, expected_helper_sha256: str) -> dict[str, Any]:
    """Hash-pinned compile/API availability check only. No capture item/device/session."""
    helper = _validate_helper(helper_path, expected_helper_sha256)
    env = dict(os.environ)
    env.pop("OPENSKYDIVE_WGC_CHALLENGE", None)
    env.update({"CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"})
    result = subprocess.run([str(helper), "--probe"], env=env, capture_output=True,
                            text=True, timeout=5, check=False,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    tokens = result.stdout.strip().split()
    if len(tokens) != 7 or tokens[0] != "PROBE" or any(x not in ("0", "1") for x in tokens[1:6]):
        raise WgcBoundaryError("Malformed API-only WGC probe result")
    keys = ("graphics_capture_item", "create_free_threaded", "system_relative_time",
            "cursor_control", "capture_item_interop_factory")
    return {**dict(zip(keys, (x == "1" for x in tokens[1:6]))),
            "qpc_100ns": int(tokens[6]), "exit_code": result.returncode,
            "capture_item_or_device_created": False}


# Win32 JobObjectExtendedLimitInformation (class 9). The unnamed,
# non-inheritable job contains only our exact newly spawned helper.
class _JobBasicLimit(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit",ctypes.c_int64),("PerJobUserTimeLimit",ctypes.c_int64),
        ("LimitFlags",wintypes.DWORD),("MinimumWorkingSetSize",ctypes.c_size_t),
        ("MaximumWorkingSetSize",ctypes.c_size_t),("ActiveProcessLimit",wintypes.DWORD),
        ("Affinity",ctypes.c_size_t),("PriorityClass",wintypes.DWORD),
        ("SchedulingClass",wintypes.DWORD),
    ]


class _JobIoCounters(ctypes.Structure):
    _fields_ = [(name,ctypes.c_uint64) for name in (
        "ReadOperationCount","WriteOperationCount","OtherOperationCount",
        "ReadTransferCount","WriteTransferCount","OtherTransferCount")]


class _JobExtendedLimit(ctypes.Structure):
    _fields_ = [("BasicLimitInformation",_JobBasicLimit),("IoInfo",_JobIoCounters)] + [
        (name,ctypes.c_size_t) for name in (
            "ProcessMemoryLimit","JobMemoryLimit","PeakProcessMemoryUsed","PeakJobMemoryUsed")]


JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE=0x00002000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION=9
HANDLE_FLAG_INHERIT=1


class WindowsKillOnCloseJob:
    """Exact child process custody, including collector crash/forced exit.

    This job object is new, unnamed, non-inheritable, and only the supplied
    exact Popen process handle is assigned. If assignment is refused (e.g.
    incompatible outer sandbox job), no ARM or capture session is allowed.
    """
    def __init__(self,process: Any,*,kernel: Any=None) -> None:
        if kernel is None:
            if os.name!="nt":
                raise WgcBoundaryError("WGC helper Job Object requires Windows")
            kernel=ctypes.WinDLL("kernel32",use_last_error=True)
            kernel.CreateJobObjectW.argtypes=(ctypes.c_void_p,wintypes.LPCWSTR)
            kernel.CreateJobObjectW.restype=wintypes.HANDLE
            kernel.SetHandleInformation.argtypes=(wintypes.HANDLE,wintypes.DWORD,wintypes.DWORD)
            kernel.SetHandleInformation.restype=wintypes.BOOL
            kernel.SetInformationJobObject.argtypes=(wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD)
            kernel.SetInformationJobObject.restype=wintypes.BOOL
            kernel.AssignProcessToJobObject.argtypes=(wintypes.HANDLE,wintypes.HANDLE)
            kernel.AssignProcessToJobObject.restype=wintypes.BOOL
            kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
            kernel.CloseHandle.restype=wintypes.BOOL
        self._kernel=kernel
        self._lock=threading.Lock()
        self._handle=None
        raw=getattr(process,"_handle",None)
        if raw is None or not int(raw) or process.poll() is not None:
            raise WgcBoundaryError("No live exact helper Popen process handle for Job Object")
        handle=kernel.CreateJobObjectW(None,None)
        if not handle:
            raise WgcBoundaryError("Cannot create private helper Job Object")
        self._handle=handle
        try:
            if not kernel.SetHandleInformation(handle,HANDLE_FLAG_INHERIT,0):
                raise WgcBoundaryError("Cannot prove Job Object handle is non-inheritable")
            limits=_JobExtendedLimit()
            limits.BasicLimitInformation.LimitFlags=JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not kernel.SetInformationJobObject(handle,JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                                                  ctypes.byref(limits),ctypes.sizeof(limits)):
                raise WgcBoundaryError("Cannot set exact helper kill-on-job-close limit")
            if not kernel.AssignProcessToJobObject(handle,int(raw)):
                raise WgcBoundaryError("Cannot assign exact helper process to private cleanup job")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        with self._lock:
            handle=self._handle
            if handle is None:return
            self._handle=None
        # On collector crash, Windows itself closes this non-inheritable
        # handle, terminating job members even if WGC is blocked in native code.
        if not self._kernel.CloseHandle(handle):
            raise WgcBoundaryError("Private helper Job Object handle close failed")


class DirectHelperTransport:
    """One outstanding transaction with hard timeout and exact owned Popen cleanup.

    The helper accepts only an immutable ARM target owned by its actual parent;
    the private challenge is inherited and sent for each command. No process
    search, arbitrary HWND fallback, monitor capture, or user UI control.
    """
    def __init__(self, executable: Path, challenge: str, expected_sha256: str, *,
                 job_factory: Callable[...,Any]=WindowsKillOnCloseJob,
                 process_factory: Callable[...,Any]=subprocess.Popen) -> None:
        path=_validate_helper(executable,expected_sha256)
        env=dict(os.environ)
        env.update({"OPENSKYDIVE_WGC_CHALLENGE":challenge,
                    "OMP_NUM_THREADS":"1","CUDA_VISIBLE_DEVICES":"-1"})
        self._lock=threading.Lock()
        self._close_lock=threading.Lock()
        self._closed=False
        self._job=None
        # No ARM is written until assignment to the private cleanup job succeeds.
        self.process=process_factory([str(path),"--owned-session"],env=env,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
            close_fds=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            self._job=job_factory(self.process)
        except BaseException:
            self._closed=True
            self._terminate_exact()
            self._close_pipes_if_exited()
            raise

    def _terminate_exact(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=1)

    def _close_pipes_if_exited(self) -> None:
        if self.process.poll() is not None:
            for pipe in (self.process.stdin,self.process.stdout):
                if pipe is not None:
                    try:pipe.close()
                    except OSError:pass

    def transaction(self, line: str, timeout: float) -> tuple[str, bytes]:
        if self._closed or not 0 < timeout <= 5 or not self._lock.acquire(blocking=False):
            raise WgcBoundaryError("Closed, invalid or concurrent WGC helper transaction")
        result: list[tuple[str, bytes]] = []
        errors: list[BaseException] = []
        complete = threading.Event()

        def do_io() -> None:
            try:
                data = (line + "\n").encode("ascii")
                if len(data) > MAX_LINE:
                    raise WgcBoundaryError("WGC helper command exceeds limit")
                assert self.process.stdin is not None and self.process.stdout is not None
                self.process.stdin.write(data)
                self.process.stdin.flush()
                raw = self.process.stdout.readline(MAX_LINE + 1)
                if not raw or len(raw) > MAX_LINE or not raw.endswith(b"\n"):
                    raise WgcBoundaryError("Missing or oversized WGC helper response")
                header = raw.decode("ascii").strip()
                fields = header.split()
                payload = b""
                if fields and fields[0] == "FRAME":
                    if len(fields) != 7 or int(fields[4]) != MAX_RGB_BYTES:
                        raise WgcBoundaryError("Invalid WGC frame byte count")
                    remaining = MAX_RGB_BYTES
                    chunks: list[bytes] = []
                    while remaining:
                        block = self.process.stdout.read(min(remaining, 65536))
                        if not block:
                            raise WgcBoundaryError("Truncated WGC frame")
                        chunks.append(block)
                        remaining -= len(block)
                    payload = b"".join(chunks)
                result.append((header, payload))
            except BaseException as exc:
                errors.append(exc)
            finally:
                complete.set()
        threading.Thread(target=do_io, daemon=True, name="OwnedWgcPipe").start()
        try:
            if not complete.wait(timeout):
                raise WgcBoundaryError("Owned WGC helper deadline exceeded")
            if errors:
                raise errors[0]
            return result[0]
        except BaseException:
            self.close()
            raise
        finally:
            self._lock.release()

    def close(self) -> None:
        with self._close_lock:
            if self._closed:return
            self._closed=True
        # Close our non-inheritable job first. Even if the owning collector
        # is hard-killed while this method runs, Windows closes the job handle.
        err=None
        try:
            if self._job is not None:self._job.close()
        except BaseException as exc:
            err=exc
        finally:
            try:
                if self.process.poll() is None:
                    try:self.process.wait(timeout=1)
                    except subprocess.TimeoutExpired:self._terminate_exact()
            finally:self._close_pipes_if_exited()
        if err is not None:raise err


class OwnedWgcProvider:
    """Latest-only, explicitly armed owned passive capture; no fallback.

    One state lock protects publication/close of the exact helper and one
    nonblocking operation lock serializes ARM/capture calls. Closing during ARM
    cannot leak a just-spawned child; closing during capture cannot return a
    post-close frame. Each strictly next READY generation succeeds at most once.
    """
    def __init__(self, helper_path: Path, guard: Any, *, expected_helper_sha256: str,
                 run_id: str | None = None, allow_native_capture: bool = False,
                 transport_factory: Callable[..., Any] = DirectHelperTransport,
                 attester: Callable[[Any], WindowAttestation] = attest_current_owned_window,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        if (not isinstance(expected_helper_sha256,str) or len(expected_helper_sha256)!=64
                or any(c not in "0123456789abcdef" for c in expected_helper_sha256)):
            raise WgcBoundaryError("Missing valid reviewed helper SHA256")
        self.helper_path=helper_path
        self.guard=guard
        self.expected_hash=expected_helper_sha256
        self.run_id=run_id or uuid.uuid4().hex
        if (not isinstance(self.run_id,str) or not 1<=len(self.run_id)<=128
                or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in self.run_id)):
            raise WgcBoundaryError("Invalid WGC run identity")
        self.allow_native_capture=allow_native_capture
        self.transport_factory=transport_factory
        self.attester=attester
        self.clock=clock
        self._transport: Any | None=None
        self._challenge: str | None=None
        self._owner: WindowAttestation | None=None
        self._session_id: str | None=None
        self._closed=False
        self._armed=False
        self._state_lock=threading.RLock()
        self._lock=threading.Lock()
        self._frames=0
        self._last_generation=0
        self._last_stamp: int | None=None
        self._last_ready_at: float | None=None

    def _ticks(self) -> int:
        return int(self.clock()*QPC_TICKS_PER_SECOND)

    def _check_live(self, owner: WindowAttestation) -> None:
        self.guard.require_live_session()
        self.guard.scene()
        if self.attester(self.guard)!=owner:
            raise WgcBoundaryError("Exact WGC parent-owned attestation changed")

    def _new_session_id(self)->str:
        return uuid.uuid4().hex

    def _capture_command(self,ready:ReadyScene,challenge:str,remaining:float,ready_qpc:int)->str:
        # Original relative-budget protocol, kept byte-for-byte for old helpers.
        timeout_ms=max(1,min(3000,int(remaining*1000)))
        return f"CAPTURE {challenge} {ready_qpc} {timeout_ms}"

    def arm(self) -> None:
        if not self._lock.acquire(blocking=False):
            raise WgcBoundaryError("Concurrent WGC ARM/capture forbidden")
        with self._state_lock:
            if not self.allow_native_capture or self._closed or self._transport is not None or self._armed:
                self._lock.release()
                raise WgcBoundaryError("WGC session requires explicit new owned native authorization")
        candidate=None
        published=False
        try:
            owner=self.attester(self.guard)
            if (owner.width,owner.height)!=(ARENA_W,FULL_H):
                raise WgcBoundaryError("Unexpected exact owned client dimensions")
            self._check_live(owner)
            challenge=secrets.token_hex(32)
            session_id=self._new_session_id()
            candidate=self.transport_factory(self.helper_path,challenge,self.expected_hash)
            with self._state_lock:
                if self._closed:
                    raise WgcBoundaryError("WGC provider closed during helper spawn")
                self._owner=owner
                self._challenge=challenge
                self._session_id=session_id
                self._transport=candidate
                published=True
            before=self._ticks()
            header,payload=candidate.transaction(owner.command(challenge),3.0)
            after=self._ticks()
            fields=header.split()
            if len(fields)!=2 or fields[0]!="ARMED" or payload:
                raise WgcBoundaryError("Owned WGC helper rejected immutable ARM")
            helper_qpc=int(fields[1])
            if not before-100_000<=helper_qpc<=after+100_000:
                raise WgcBoundaryError("Parent/helper QPC timebase calibration mismatch")
            self._check_live(owner)
            with self._state_lock:
                if self._closed or self._transport is not candidate:
                    raise WgcBoundaryError("WGC provider closed during ARM")
                self._armed=True
        except BaseException:
            # Close a newly spawned but deliberately unpublished child if
            # close() won the race before its Popen handle could be published.
            if candidate is not None and not published:
                candidate.close()
            self.close()
            raise
        finally:
            self._lock.release()

    def capture_ready(self,ready:ReadyScene)->WgcOwnedFrame:
        if not self._lock.acquire(blocking=False):
            raise WgcBoundaryError("Concurrent capture forbidden; one READY at a time")
        try:
            with self._state_lock:
                if self._closed or not self._armed or self._transport is None or self._challenge is None or self._owner is None or self._session_id is None:
                    raise WgcBoundaryError("Owned WGC helper is not explicitly armed")
                transport=self._transport
                challenge=self._challenge
                owner=self._owner
                session_id=self._session_id
                if self._frames>=MAX_NATIVE_FRAMES:
                    raise WgcBoundaryError("Bounded WGC prototype reached its frame limit")
                if (type(ready.generation) is not int or ready.generation!=self._last_generation+1
                        or (self._last_ready_at is not None and ready.published_at<=self._last_ready_at)):
                    raise WgcBoundaryError("Duplicate/out-of-order/nonmonotonic READY generation")
            if (scene_digest(ready.spec,ready.oracle)!=ready.scene_digest or
                    witness_hex(ready.generation,ready.scene_digest)!=ready.witness_hex or
                    not math.isfinite(ready.published_at) or not math.isfinite(ready.deadline)):
                raise WgcBoundaryError("Malformed frozen READY scene")
            self._check_live(owner)
            now=self.clock()
            if not ready.published_at<=now<ready.deadline:
                raise WgcBoundaryError("READY is not live")
            remaining=min(3.,ready.deadline-now)
            ready_qpc=math.ceil(ready.published_at*QPC_TICKS_PER_SECOND)
            header,payload=transport.transaction(self._capture_command(ready,challenge,remaining,ready_qpc),timeout=remaining)
            received_at=self.clock()
            # A fixed numeric helper ERROR is always rejected; recording it
            # before the generic deadline error cannot admit a late FRAME.
            _check_strict_helper_error(header,ready_qpc,received_at,ready.deadline)
            if received_at>=ready.deadline:
                raise WgcBoundaryError("WGC missed the frozen READY deadline")
            fields=header.split()
            if len(fields)!=7 or fields[0]!="FRAME":
                raise WgcBoundaryError("Owned WGC capture was unavailable")
            stamp,w,h,n,begin,end=(int(x) for x in fields[1:])
            if (w,h,n)!=(ARENA_W,FULL_H,MAX_RGB_BYTES) or len(payload)!=n:
                raise WgcBoundaryError("Exact 960x624 WGC RGB frame mismatch")
            _validate_frame_qpc(ready_qpc,stamp,begin,end,received_at)
            if self._last_stamp is not None and stamp<=self._last_stamp:
                raise WgcQpcRejection(("frame_nonmonotonic",),ready_qpc,stamp,begin,end,int(received_at*QPC_TICKS_PER_SECOND),self._last_stamp)
            self._check_live(owner)
            full=np.frombuffer(payload,dtype=np.uint8).reshape(FULL_H,ARENA_W,3)
            marker=np.ascontiguousarray(full[:WITNESS_H]).copy()
            if decode_visual_witness(marker)!=ready.witness_hex:
                raise WgcBoundaryError("Actual WGC visual witness mismatches frozen READY")
            content=np.ascontiguousarray(full[WITNESS_H:]).copy()
            if content.shape!=(ARENA_H,ARENA_W,3) or not content.any():
                raise WgcBoundaryError("Exact cropped WGC content invalid")
            self._check_live(owner)
            if self.clock()>=ready.deadline:
                raise WgcBoundaryError("WGC verification missed READY deadline")
            content.setflags(write=False)
            marker.setflags(write=False)
            result=WgcOwnedFrame(
                content,marker,hashlib.sha256(content.tobytes()).hexdigest(),
                hashlib.sha256(marker.tobytes()).hexdigest(),hashlib.sha256(payload).hexdigest(),
                ready.witness_hex,stamp,begin,end,received_at,self.run_id,session_id,
                self.expected_hash,owner,ready.generation,ready.scene_digest,
                ready.published_at,ready.deadline,
            )
            with self._state_lock:
                if self._closed or self._transport is not transport:
                    raise WgcBoundaryError("WGC provider closed during capture")
                self._frames+=1
                self._last_generation=ready.generation
                self._last_stamp=stamp
                self._last_ready_at=ready.published_at
            return result
        except BaseException:
            self.close()
            raise
        finally:
            self._lock.release()

    def close(self)->None:
        with self._state_lock:
            if self._closed:
                return
            self._closed=True
            self._armed=False
            transport=self._transport
            self._transport=None
        if transport is not None:
            transport.close()
