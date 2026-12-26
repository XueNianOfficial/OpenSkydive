"""One-shot, non-Tk, exact-own-root pre-ARM guard probe; no capture or admission.

The fixture is a different presentation from the historical Tk collector.
Windows's documented nonactivation flags are mandatory, not a best effort.
No registry, WGC provider/helper, frame, READY or ACK is created by this probe.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import threading
import time
import uuid

from . import ARENA_H, ARENA_W, ARENA_X, ARENA_Y, OUT, ROOT
from .guard_diagnostics import GuardReason, SafetyViolationError, guard_reason
from .passive_scene_runner import FULL_H, WITNESS_H

RECT = (ARENA_X, ARENA_Y-WITNESS_H, ARENA_X+ARENA_W, ARENA_Y+ARENA_H)
SIZE = (ARENA_W, FULL_H)
WS_POPUP, WS_VISIBLE, WS_CHILD = 0x80000000, 0x10000000, 0x40000000
WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST = 0x08000000, 0x80, 0x8
EX_STYLE = WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
# SWP_NOSIZE | SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE |
# SWP_SHOWWINDOW | SWP_NOOWNERZORDER. No topmost/insertion request.
MAP_FLAGS = 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0040 | 0x0200
MAX_SECONDS = 5.0
SETTLE_SECONDS = .120
PROBE_ROOT = OUT / "prearm_guard_no_capture_v1"
FLAG = "--execute-prearm-guard-only"


_REFUSALS = frozenset({
    "foreground_or_focus_witness_changed", "probe_owned_root_identity_unverified",
    "probe_style_visibility_or_geometry_mismatch", "probe_initial_focus_witness_unverified",
    "probe_current_module_unavailable", "probe_visibility_contract_refused",
    "probe_window_class_registration_failed", "probe_hidden_creation_failed",
    "probe_client_geometry_unavailable", "probe_nonactivating_map_failed",
    "probe_message_scope_or_quit", "probe_operator_closed", "probe_deadline",
    "probe_attested_geometry_mismatch", "probe_attestation_changed",
})


class ProbeRefusal(RuntimeError):
    """Allowlisted reason only; never serialize an arbitrary OS exception."""


def refusal(code):
    raise ProbeRefusal(code)


@dataclass(frozen=True)
class ProbeResult:
    phase: str
    reason_code: str
    prearm_guard_pass: bool
    mapped: bool | None
    cleanup_verified: bool
    postflight_focus_matches_baseline: bool | None

    def record(self):
        return {**self.__dict__, "schema": "owned_prearm_guard_probe_v1",
                "diagnostic_only": True, "training_admissible": False,
                "fixture": "non_tk_win32_noactivate", "capture_enabled": False,
                "frames": 0, "ack_count": 0, "wgc_helper_launches": 0,
                "input_send_count": 0}


class NoActivateFixture:
    """Enforce exact-owned geometry and nonactivation across the only map call."""

    def __init__(self, ops):
        self.ops, self.hwnd, self.identity = ops, None, None
        self.focus_before = None
        self.mapped = False

    def _check_focus(self):
        # The foreground witness remains in memory. Never log or change it.
        if self.ops.focus_witness() != self.focus_before:
            refusal("foreground_or_focus_witness_changed")

    def _check_identity(self):
        if (self.identity is None or self.ops.identity(self.hwnd) != self.identity
                or self.ops.root(self.hwnd) != self.hwnd):
            refusal("probe_owned_root_identity_unverified")

    def verify(self, shown: bool):
        self._check_identity()
        style, exstyle = self.ops.styles(self.hwnd)
        if (not style & WS_POPUP or style & WS_CHILD or bool(style & WS_VISIBLE) != shown
                or not exstyle & WS_EX_NOACTIVATE or exstyle & WS_EX_TOPMOST
                or self.ops.rect(self.hwnd) != RECT or self.ops.client_size(self.hwnd) != SIZE
                or self.ops.visible(self.hwnd) != shown):
            refusal("probe_style_visibility_or_geometry_mismatch")
        self._check_focus()

    def create_hidden(self):
        self.focus_before = self.ops.focus_witness()
        if not self.focus_before[0] or any(self.focus_before[1:]):
            refusal("probe_initial_focus_witness_unverified")
        self.hwnd = self.ops.create_hidden(RECT, WS_POPUP, EX_STYLE)
        identity = self.ops.identity(self.hwnd)
        if (identity is None or identity.hwnd != self.hwnd
                or identity.pid != self.ops.pid or identity.tid != self.ops.tid
                or self.ops.root(self.hwnd) != self.hwnd):
            refusal("probe_owned_root_identity_unverified")
        self.identity = identity
        self.verify(False)

    def map(self):
        self.verify(False)
        self.ops.map(self.hwnd, MAP_FLAGS)
        self.mapped = True
        self.verify(True)

    def pump(self):
        self.verify(True)
        self.ops.pump(self.hwnd)
        self._check_focus()

    def postflight_focus_matches(self):
        if self.focus_before is None:
            return None
        try:return self.ops.focus_witness()==self.focus_before
        except Exception:return None

    def close_exact(self):
        # If identity cannot be proved, do not target the handle: the exact
        # dedicated child process's termination is the final cleanup boundary.
        try:
            if self.hwnd is not None:
                self._check_identity()
                if not self.ops.destroy(self.hwnd):
                    return False
                if self.ops.is_window(self.hwnd):
                    return False
            return self.ops.close_class()
        except Exception:
            return False


class Win32Ops:
    """Only created by the explicit isolated worker; imports are not activation."""

    def __init__(self):
        import ctypes as c
        from ctypes import wintypes as w
        from . import native_guard as ng
        self.c, self.w, self.ng = c, w, ng
        u, k = c.windll.user32, c.windll.kernel32
        self.u = u
        def bind(lib, name, args, result):
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = args, result
            return fn
        self.pid = os.getpid()
        self.tid = int(bind(k,"GetCurrentThreadId",(),w.DWORD)())
        self.instance = bind(k,"GetModuleHandleW",(w.LPCWSTR,),w.HMODULE)(None)
        if not self.instance:
            refusal("probe_current_module_unavailable")
        self.get_foreground = bind(u,"GetForegroundWindow",(),w.HWND)
        self.get_active = bind(u,"GetActiveWindow",(),w.HWND)
        self.get_focus = bind(u,"GetFocus",(),w.HWND)
        self.get_style = bind(u,"GetWindowLongW",(w.HWND,c.c_int),w.LONG)
        self.get_client = bind(u,"GetClientRect",(w.HWND,c.POINTER(w.RECT)),w.BOOL)
        self.set_pos = bind(u,"SetWindowPos",(w.HWND,w.HWND,c.c_int,c.c_int,c.c_int,c.c_int,w.UINT),w.BOOL)
        self.destroy_window = bind(u,"DestroyWindow",(w.HWND,),w.BOOL)
        self.is_window = bind(u,"IsWindow",(w.HWND,),w.BOOL)
        self.peek = bind(u,"PeekMessageW",(c.POINTER(w.MSG),w.HWND,w.UINT,w.UINT,w.UINT),w.BOOL)
        self.dispatch = bind(u,"DispatchMessageW",(c.POINTER(w.MSG),),c.c_ssize_t)
        default_proc = bind(u,"DefWindowProcW",(w.HWND,w.UINT,w.WPARAM,w.LPARAM),c.c_ssize_t)
        wndproc_type = c.WINFUNCTYPE(c.c_ssize_t,w.HWND,w.UINT,w.WPARAM,w.LPARAM)
        self.close_requested = False
        def proc(hwnd, msg, wp, lp):
            if msg == 0x0021:  # WM_MOUSEACTIVATE; never request activation.
                return 3       # MA_NOACTIVATE
            if msg == 0x0010:  # WM_CLOSE; orderly stop and exact cleanup below.
                self.close_requested = True
                return 0
            return default_proc(hwnd,msg,wp,lp)
        self.wndproc = wndproc_type(proc)
        class WNDCLASSW(c.Structure):
            _fields_=[("style",w.UINT),("lpfnWndProc",wndproc_type),("cbClsExtra",c.c_int),
                      ("cbWndExtra",c.c_int),("hInstance",w.HINSTANCE),("hIcon",w.HICON),
                      ("hCursor",w.HANDLE),("hbrBackground",w.HBRUSH),("lpszMenuName",w.LPCWSTR),
                      ("lpszClassName",w.LPCWSTR)]
        self.class_name = "OpenSkydiveGuardProbe_" + uuid.uuid4().hex
        self.window_class = WNDCLASSW(0,self.wndproc,0,0,self.instance,None,None,6,None,self.class_name)
        self.register = bind(u,"RegisterClassW",(c.POINTER(WNDCLASSW),),w.ATOM)
        self.unregister = bind(u,"UnregisterClassW",(w.LPCWSTR,w.HINSTANCE),w.BOOL)
        self.create = bind(u,"CreateWindowExW",(w.DWORD,w.LPCWSTR,w.LPCWSTR,w.DWORD,
                    c.c_int,c.c_int,c.c_int,c.c_int,w.HWND,w.HMENU,w.HINSTANCE,w.LPVOID),w.HWND)
        self.registered = False

    def create_hidden(self, rect, style, exstyle):
        if rect != RECT or style != WS_POPUP or exstyle != EX_STYLE or self.registered:
            refusal("probe_visibility_contract_refused")
        if not self.register(self.c.byref(self.window_class)):
            refusal("probe_window_class_registration_failed")
        self.registered = True
        l,t,r,b = rect
        hwnd=self.create(exstyle,self.class_name,"OpenSkydive own guard-only probe",style,
                         l,t,r-l,b-t,None,None,self.instance,None)
        if not hwnd:
            refusal("probe_hidden_creation_failed")
        return int(hwnd)

    def focus_witness(self):
        return tuple(int(fn() or 0) for fn in (self.get_foreground,self.get_active,self.get_focus))

    def identity(self, hwnd): return self.ng.window_identity(hwnd)
    def root(self, hwnd): return self.ng.root_of(hwnd)
    def rect(self, hwnd): return self.ng.window_rect(hwnd)
    def visible(self, hwnd): return self.ng.visible_window(hwnd)
    def styles(self, hwnd): return tuple(int(self.get_style(hwnd,i)) & 0xffffffff for i in (-16,-20))
    def client_size(self, hwnd):
        rc=self.w.RECT()
        if not self.get_client(hwnd,self.c.byref(rc)):
            refusal("probe_client_geometry_unavailable")
        return (rc.right-rc.left,rc.bottom-rc.top)

    def map(self, hwnd, flags):
        if flags != MAP_FLAGS or not self.set_pos(hwnd,None,0,0,0,0,flags):
            refusal("probe_nonactivating_map_failed")

    def pump(self, hwnd):
        # Only the exact owned root's messages, no synthetic input.
        for _ in range(64):
            msg=self.w.MSG()
            if not self.peek(self.c.byref(msg),hwnd,0,0,1):
                break
            if int(msg.hWnd or 0) != hwnd:
                refusal("probe_message_scope_or_quit")
            self.dispatch(self.c.byref(msg))
        if self.close_requested:
            refusal("probe_operator_closed")

    def destroy(self, hwnd): return bool(self.destroy_window(hwnd))
    def close_class(self):
        return not self.registered or bool(self.unregister(self.class_name,self.instance))


def run_probe(fixture, input_check, guard_factory, attester, *, now=time.perf_counter, delay=time.sleep):
    """Same exact pre-transport guard sequence; dependency seams are CPU-testable."""
    deadline=now()+MAX_SECONDS
    phase="pre_create"; reason="probe_incomplete"; passed=False
    def live():
        if now()>=deadline:refusal("probe_deadline")
        input_check()
    try:
        live()
        phase="hidden_creation";fixture.create_hidden()
        live()
        phase="nonactivating_map";fixture.map()
        phase="mapping_settle"
        settle=now()+SETTLE_SECONDS
        while now()<settle:
            live();fixture.pump()
            delay(min(.01,max(0.,settle-now())))
        live();fixture.verify(True)
        phase="guard_registration";guard=guard_factory(fixture.hwnd)
        phase="first_prearm_attestation";guard.require_live_session()
        owner=attester(guard)
        if (owner.width,owner.height)!=SIZE:
            refusal("probe_attested_geometry_mismatch")
        # Mirrors OwnedWgcProvider._check_live(owner) before spawning transport.
        phase="second_prearm_attestation";guard.require_live_session();guard.scene()
        if attester(guard)!=owner:
            refusal("probe_attestation_changed")
        live();fixture.verify(True)
        phase="prearm_complete";reason="prearm_guard_pass";passed=True
    except ProbeRefusal as exc:
        reason=str(exc) if str(exc) in _REFUSALS else "probe_other_exact_guard_or_os_failure"
    except Exception as exc:
        code=guard_reason(exc)
        reason=code.value if code is not None else "probe_other_exact_guard_or_os_failure"
    finally:
        cleanup=fixture.close_exact()
    if not cleanup and passed:
        phase="cleanup";reason="probe_cleanup_unverified";passed=False
    # Observe a boolean postflight foreground/focus witness on success and
    # failure whenever a baseline exists. Never restore it or overwrite the
    # initial cause of a failed attempt.
    postflight_focus=fixture.postflight_focus_matches()
    if passed and postflight_focus is not True:
        phase="cleanup";reason=("foreground_or_focus_witness_changed" if postflight_focus is False else "probe_postflight_focus_unverified");passed=False
    # A final input witness cannot make a failed run pass.
    if passed:
        try:live()
        except Exception as exc:
            passed=False;phase="cleanup"
            code=guard_reason(exc)
            reason=code.value if code is not None else (str(exc) if isinstance(exc,ProbeRefusal) and str(exc) in _REFUSALS else "probe_postflight_unverified")
    return ProbeResult(phase,reason,passed,fixture.mapped,cleanup,postflight_focus)


def run_worker(expected_tick: int):
    from .native_guard import OwnedDesktopGuard, session_last_input_tick, external_held_input
    from .passive_scene_wgc_shard_tk import input_preflight
    from .win32_driver import enable_dpi_awareness
    from .wgc_owned_provider import attest_current_owned_window
    try:input_preflight(expected_tick)
    except Exception:raise SafetyViolationError("Input preflight refused",reason=GuardReason.INPUT_PREFLIGHT_FAILED) from None
    enable_dpi_awareness()
    def input_check():
        try:changed=session_last_input_tick()!=expected_tick or external_held_input()
        except Exception:raise SafetyViolationError("Input witness unavailable",reason=GuardReason.INPUT_WITNESS_UNAVAILABLE) from None
        if changed:raise SafetyViolationError("Input changed",reason=GuardReason.INPUT_CHANGED)
    fixture=NoActivateFixture(Win32Ops())
    def guard_factory(hwnd):
        return OwnedDesktopGuard([hwnd],hwnd,os.getpid(),(*RECT[:2],*SIZE),lambda:True,
                                 targeted_only=True,input_tick=expected_tick)
    return run_probe(fixture,input_check,guard_factory,attest_current_owned_window)


def wait_probe_child(child, *, now=time.monotonic):
    """Wait on this exact Popen handle, never search by name/PID.

    Primary wait 8s; at most two seconds of bounded reaping waits, shared by
    one terminate and (if needed) one kill. An OS error is not proof of exit.
    """
    primary=MAX_SECONDS+3
    overall_deadline=now()+primary+2
    timed:bool|None=None
    wait_error=False
    try:
        return {"exit_code":child.wait(timeout=primary),"outer_timeout":False,
                "cleanup_verified":True,"wait_error":False}
    except subprocess.TimeoutExpired:
        timed=True
    except Exception:
        wait_error=True
    reap_deadline=min(overall_deadline,now()+2)
    for stop in (child.terminate,child.kill):
        if now()>=reap_deadline:break
        try:stop()
        except Exception:wait_error=True
        remaining=min(1.,max(0.,reap_deadline-now()))
        if remaining<=0:break
        try:
            return {"exit_code":child.wait(timeout=remaining),"outer_timeout":timed,
                    "cleanup_verified":True,"wait_error":wait_error}
        except subprocess.TimeoutExpired:pass
        except Exception:wait_error=True
    return {"exit_code":None,"outer_timeout":timed,"cleanup_verified":False,"wait_error":wait_error}


def run_supervisor():
    from .passive_scene_wgc_shard_tk import input_preflight
    tick=input_preflight()
    base=Path(sys._base_executable).resolve()
    if not base.is_file() or base.name.casefold()!="python.exe":
        raise RuntimeError("Direct base executable unavailable")
    if PROBE_ROOT.resolve()!=PROBE_ROOT.absolute():
        raise ValueError("Diagnostic output path alias refused")
    PROBE_ROOT.mkdir(parents=True,exist_ok=True)
    run_id=uuid.uuid4().hex
    logfile=PROBE_ROOT/(run_id+".log")
    result={"diagnostic_id":run_id,"exit_code":None,"outer_timeout":None,
            "launch_state":"not_started","cleanup_verified":True,"wait_error":False}
    if logfile.resolve()!=logfile.absolute():
        raise ValueError("Diagnostic log alias refused")
    token=uuid.uuid4().hex
    env=dict(os.environ)
    env.update({"PYTHONPATH":os.pathsep.join((str(ROOT),sysconfig.get_path("purelib"))),
                "PYTHONNOUSERSITE":"1","PYTHONDONTWRITEBYTECODE":"1","CUDA_VISIBLE_DEVICES":"-1",
                "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENSKYDIVE_PREARM_PROBE_TOKEN":token})
    command=[str(base),"-m","openskydive.duplex.passive_scene_guard_probe",FLAG,
             "--worker-parent",str(os.getpid()),"--worker-token",token,"--worker-input-tick",str(tick)]
    try:
        input_preflight(tick)
        with logfile.open("xb") as log:
            input_preflight(tick)
            # Popen itself can fail without delivering a verified handle.
            result.update(launch_state="unverified",cleanup_verified=False)
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                                   stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            result["launch_state"]="started"
            result.update(wait_probe_child(child))
    except Exception:
        result["reason_code"]="probe_supervisor_launch_or_wait_unverified"
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument(FLAG,action="store_true")
    p.add_argument("--worker-parent",type=int,help=argparse.SUPPRESS)
    p.add_argument("--worker-token",help=argparse.SUPPRESS)
    p.add_argument("--worker-input-tick",type=int,help=argparse.SUPPRESS)
    a=p.parse_args()
    if os.name!="nt" or not a.execute_prearm_guard_only:
        p.error("Explicit reviewed Windows guard-only diagnostic authorization required")
    if a.worker_parent is None and a.worker_token is None and a.worker_input_tick is None:
        try:result=run_supervisor()
        except Exception:result={"diagnostic_id":None,"exit_code":None,"outer_timeout":None,"launch_state":"not_started","cleanup_verified":True,"wait_error":False,"reason_code":"probe_supervisor_preflight_refused"}
        print(json.dumps(result),flush=True)
        if result["outer_timeout"] is True or not result["cleanup_verified"]:raise SystemExit(70)
        if result["wait_error"] or result["exit_code"] is None or "reason_code" in result:raise SystemExit(2)
        raise SystemExit(result["exit_code"])
    if (a.worker_parent!=os.getppid() or not a.worker_token or a.worker_token!=os.environ.pop("OPENSKYDIVE_PREARM_PROBE_TOKEN",None)
            or type(a.worker_input_tick) is not int):
        p.error("Probe worker requires its exact supervising parent/token/input witness")
    # Dedicated authenticated child only: self-bound even if its supervisor
    # disappears while a native API is stalled. No termination by PID.
    done=threading.Event()
    def watchdog():
        if not done.wait(MAX_SECONDS+1):os._exit(70)
    threading.Thread(target=watchdog,daemon=True,name="guard-only-probe-watchdog").start()
    try:
        try:result=run_worker(a.worker_input_tick)
        except Exception as exc:
            code=guard_reason(exc)
            result=ProbeResult("worker_unverified",code.value if code is not None else "probe_worker_failure_unverified",False,None,False,None)
        print(json.dumps(result.record()),flush=True)
    finally:done.set()
    raise SystemExit(0 if result.prearm_guard_pass else 2)


if __name__=="__main__":main()
