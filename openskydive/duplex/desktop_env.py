"""Owned Windows multi-window Tk test workbench, private oracle evaluator, and native HWND surface corpus generator.

Policy blindness invariant:
- Runtime policies ONLY receive owned HWND RGB frames (600, 960, 3) from MssArenaFeed and dispatch OS inputs via Win32Driver.
- All window coordinates, widget hitboxes, Notepad temp file paths, and UI states live inside an isolated child worker
  process and are accessible exclusively through RealDesktopEvaluator for blind scoring and offline dataset capture.
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import ctypes
import json
import os
import random
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from ctypes import wintypes
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from .native_guard import (OwnedDesktopGuard, SafetyViolationError, root_of, window_identity,
                           session_input_idle_ms, session_last_input_tick, external_held_input)
from .workbench_ipc import (GuiRpcPump, RpcEnvelope, RpcDeadlineExceeded, recv_json_line,
                           MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES)

from . import (
    ACTION_INDEX,
    APP_CODES,
    APP_NAMES,
    APP_TO_TARGET,
    ARENA_H,
    ARENA_RECT,
    ARENA_W,
    ARENA_X,
    ARENA_Y,
    DATASET_DIR,
    FOREGROUND_APPS,
    STATE_INDEX,
    STATES,
    TARGET_INDEX,
    TARGETS,
    VERDICT_INDEX,
)
from .win32_driver import (
    Win32Driver,
    enable_dpi_awareness,
    foreground_window_pid,
    get_cursor_pos,
    MssArenaFeed,
)

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
dwmapi = getattr(ctypes.windll, "dwmapi", None)

SW_HIDE = 0
SW_SHOWNORMAL = 1
SW_SHOW = 5
SW_RESTORE = 9
HWND_TOPMOST = -1
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_SHOWWINDOW = 0x0040
WM_CLOSE = 0x0010
GA_ROOT = 2
PROCESS_TERMINATE = 0x0001

THEMES: tuple[dict[str, str], ...] = (
    {
        "bg": "#e6eef8",
        "accent_bg": "#d7e4f5",
        "bar": "#13233d",
        "card": "#ffffff",
        "card_alt": "#f7fafd",
        "border": "#cdd9e8",
        "ink": "#162944",
        "muted": "#5e7491",
        "primary": "#2563eb",
    },
    {
        "bg": "#dfe8f1",
        "accent_bg": "#cfdce9",
        "bar": "#1a2938",
        "card": "#fcfdff",
        "card_alt": "#f2f6fb",
        "border": "#c3d1e0",
        "ink": "#182736",
        "muted": "#586d82",
        "primary": "#1d4ed8",
    },
    {
        "bg": "#eaeef5",
        "accent_bg": "#dce3ef",
        "bar": "#1e243b",
        "card": "#ffffff",
        "card_alt": "#f6f7fb",
        "border": "#cfd5e4",
        "ink": "#1c2237",
        "muted": "#646d89",
        "primary": "#3b5bdb",
    },
)

APP_EMBLEMS: dict[str, tuple[str, str]] = {
    "notepad": ("#2563eb", "记"),
    "notes": ("#d97706", "笺"),
    "calc": ("#0d9488", "算"),
    "settings": ("#7c3aed", "设"),
    "files": ("#0284c7", "云"),
    "calendar": ("#e11d48", "历"),
    "mail": ("#4f46e5", "邮"),
    "terminal": ("#15803d", ">_"),
}

STATE_BADGES: dict[str, tuple[str, str]] = {
    "ready": ("● 已就绪", "#2563eb"),
    "busy": ("◌ 处理中...", "#d97706"),
    "modal": ("▲ 弹窗待确认", "#dc2626"),
    "saved": ("✓ 已保存", "#059669"),
    "unfocused": ("○ 未聚焦", "#64748b"),
}

FAULT_ALIASES: dict[str, str] = {
    "busy_delay": "busy_delay",
    "delay": "busy_delay",
    "busy": "busy_delay",
    "modal": "modal",
    "popup": "modal",
    "refuse": "modal",
    "drop_click": "drop_click",
    "silent": "drop_click",
    "miss_click": "drop_click",
    "wrong_focus": "wrong_focus",
    "wrong": "wrong_focus",
    "truncate_text": "truncate_text",
    "corrupt": "truncate_text",
}


def dwm_flush(cycles: int = 1) -> None:
    """Wait for Windows DWM composition flush so mss sees up-to-date window pixels."""
    if dwmapi is None:
        time.sleep(0.016 * max(1, cycles))
        return
    for _ in range(max(1, int(cycles))):
        try:
            dwmapi.DwmFlush()
        except Exception:
            time.sleep(0.012)


def force_foreground_hwnd(hwnd: int, *, initial: bool = False) -> bool:
    """Activate only this worker's own root; don't attach to external input threads."""
    root_id = window_identity(hwnd)
    if not root_id or root_id.pid != os.getpid() or root_of(hwnd) != hwnd:
        return False
    fg_hwnd, fg_pid = foreground_window_pid()
    if not initial and fg_pid != os.getpid():
        return False
    user32.SetForegroundWindow(wintypes.HWND(hwnd))
    return int(user32.GetForegroundWindow() or 0) == hwnd


def _normalize_faults(
    faults: Mapping[str, Any] | Sequence[Any] | str | None,
) -> list[str]:
    """Normalize flexible fault specs into a list of canonical one-shot fault names."""
    if not faults:
        return []
    if isinstance(faults, str):
        canon = FAULT_ALIASES.get(faults.strip(), faults.strip())
        return [canon]
    out: list[str] = []
    if isinstance(faults, Mapping):
        for k, v in faults.items():
            if not v:
                continue
            if isinstance(v, str) and v in FAULT_ALIASES:
                out.append(FAULT_ALIASES[v])
            elif k in FAULT_ALIASES:
                count = int(v) if isinstance(v, (int, bool)) else 1
                out.extend([FAULT_ALIASES[k]] * max(1, count))
        return out
    for item in faults:
        if isinstance(item, str):
            out.append(FAULT_ALIASES.get(item, item))
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            a, b = str(item[0]), item[1]
            if isinstance(b, str) and b in FAULT_ALIASES:
                out.append(FAULT_ALIASES[b])
            elif a in FAULT_ALIASES and b:
                count = int(b) if isinstance(b, (int, bool)) else 1
                out.extend([FAULT_ALIASES[a]] * max(1, count))
    return out


def _safe_eval_calc(expr: str) -> str:
    """Deterministic arithmetic evaluator for 0-9 and +, -, *."""
    cleaned = expr.replace("×", "*").strip()
    if not cleaned:
        return "0"
    while cleaned and cleaned[-1] in "+-*":
        cleaned = cleaned[:-1]
    if not cleaned:
        return "0"
    if any(ch not in "0123456789+-*" for ch in cleaned):
        return "ERR"
    try:
        # Tokenize leading zeros safely (e.g., '08+5' -> '8+5')
        tokens: list[str] = []
        num = ""
        for ch in cleaned:
            if ch.isdigit():
                num += ch
            else:
                if num:
                    tokens.append(str(int(num)))
                    num = ""
                tokens.append(ch)
        if num:
            tokens.append(str(int(num)))
        val = eval("".join(tokens), {"__builtins__": {}}, {})
        return str(int(val))
    except Exception:
        return "ERR"


@dataclass
class OracleSnapshot:
    """Evaluator-only ground truth snapshot. NEVER pass to runtime or policy."""

    active_app: str
    state: str
    page: int
    flipped: bool
    effective_opens: list[str]
    raw_opens: list[str]
    notepad_disk_text: str
    notes_saved_text: str
    notes_draft_text: str
    notes_by_app: dict[str, str]
    calc_expr: str
    calc_value: str
    slider_percent: int
    settings_toggles: dict[str, bool]
    modal_active: bool
    modal_confirmed_count: int
    modal_dismissed_count: int
    event_log: list[dict[str, Any]]
    driver_held_state: dict[str, Any]
    foreground_hwnd: int = 0
    foreground_pid: int = 0
    target_centers: dict[str, tuple[float, float]] = field(default_factory=dict)
    target_boxes: dict[str, tuple[float, float, float, float]] = field(
        default_factory=dict
    )

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RealDesktopEvaluator:
    """Private ground-truth oracle for blind benchmark scoring and offline dataset labeling."""

    def __init__(self, env: RealDesktopEnv) -> None:
        self._env = env

    def snapshot(self) -> OracleSnapshot:
        raw = self._env._rpc({"cmd": "snapshot"})
        fg_hwnd, fg_pid = foreground_window_pid()
        disk_text = ""
        if self._env.notepad_file is not None and self._env.notepad_file.exists():
            try:
                disk_text = self._env.notepad_file.read_text(encoding="utf-8")
            except OSError:
                disk_text = ""
        held = (
            self._env._driver.held_state()
            if self._env._driver is not None
            else {"mouse_buttons": [], "modifier_vks": []}
        )
        centers = {
            k: (float(v[0]), float(v[1])) for k, v in raw["target_centers"].items()
        }
        boxes = {
            k: (float(v[0]), float(v[1]), float(v[2]), float(v[3]))
            for k, v in raw["target_boxes"].items()
        }
        return OracleSnapshot(
            active_app=str(raw["active_app"]),
            state=str(raw["state"]),
            page=int(raw["page"]),
            flipped=bool(raw["flipped"]),
            effective_opens=list(raw["effective_opens"]),
            raw_opens=list(raw["raw_opens"]),
            notepad_disk_text=disk_text,
            notes_saved_text=str(raw["notes_saved_text"]),
            notes_draft_text=str(raw["notes_draft_text"]),
            notes_by_app=dict(raw["notes_by_app"]),
            calc_expr=str(raw["calc_expr"]),
            calc_value=str(raw["calc_value"]),
            slider_percent=int(raw["slider_percent"]),
            settings_toggles=dict(raw["settings_toggles"]),
            modal_active=bool(raw["modal_active"]),
            modal_confirmed_count=int(raw["modal_confirmed_count"]),
            modal_dismissed_count=int(raw["modal_dismissed_count"]),
            event_log=list(raw["event_log"]),
            driver_held_state=held,
            foreground_hwnd=fg_hwnd,
            foreground_pid=fg_pid,
            target_centers=centers,
            target_boxes=boxes,
        )


_ACTIVE_ENVS: set[RealDesktopEnv] = set()


def _cleanup_all_envs() -> None:
    for env in list(_ACTIVE_ENVS):
        try:
            env.close()
        except Exception:
            pass


atexit.register(_cleanup_all_envs)


def _read_worker_ready(proc: subprocess.Popen[str], timeout: float = 8.0) -> str:
    """Bound child startup without waiting on its stderr or UI indefinitely."""
    if proc.stdout is None:
        raise SafetyViolationError("Owned worker has no READY stream")
    completed = threading.Event()
    result: list[str] = []
    errors: list[BaseException] = []

    def read() -> None:
        try:
            result.append(proc.stdout.readline().strip())
        except BaseException as exc:
            errors.append(exc)
        finally:
            completed.set()

    threading.Thread(target=read, daemon=True, name="OwnedWorkbenchReady").start()
    if not completed.wait(timeout):
        raise SafetyViolationError("Owned workbench did not become ready before startup deadline")
    if errors or not result or not result[0].startswith("READY "):
        raise SafetyViolationError("Owned workbench did not return a valid READY handshake")
    return result[0]


@dataclass(frozen=True)
class _ProcessWitness:
    pid: int
    created: float
    parent_pid: int


def _process_witness(pid: int) -> _ProcessWitness:
    """Kernel-backed process identity, including creation time against PID reuse."""
    try:
        import psutil
        proc = psutil.Process(int(pid))
        if not proc.is_running():
            raise SafetyViolationError("Owned process has exited")
        return _ProcessWitness(proc.pid, proc.create_time(), proc.ppid())
    except SafetyViolationError:
        raise
    except Exception as exc:
        raise SafetyViolationError("Cannot verify owned Windows process identity") from exc


def _attest_worker(launcher: _ProcessWitness, reported_pid: int) -> _ProcessWitness:
    if _process_witness(launcher.pid) != launcher or launcher.parent_pid != os.getpid():
        raise SafetyViolationError("The exact owned launcher is no longer live")
    worker = _process_witness(reported_pid)
    if worker == launcher:
        return worker
    # Windows venv/uv python.exe can be a launcher waiting on a direct base
    # interpreter child. Never admit an unrelated process or a pre-existing PID.
    if worker.parent_pid != launcher.pid or not (launcher.created <= worker.created <= launcher.created + 8.0):
        raise SafetyViolationError("READY worker is not the exact launcher's fresh direct child")
    try:
        import psutil
        proc = psutil.Process(worker.pid)
        cmd = proc.cmdline()
        expected_exe = os.path.normcase(os.path.realpath(sys._base_executable))
        actual_exe = os.path.normcase(os.path.realpath(proc.exe()))
        if actual_exe != expected_exe or "openskydive.duplex.desktop_env" not in cmd or "--worker" not in cmd:
            raise SafetyViolationError("READY child is not the expected workbench interpreter")
        if _process_witness(worker.pid) != worker:
            raise SafetyViolationError("READY child identity changed")
    except SafetyViolationError:
        raise
    except Exception as exc:
        raise SafetyViolationError("Cannot verify direct workbench child executable") from exc
    return worker


def _witness_live(witness: _ProcessWitness) -> bool:
    try:
        return _process_witness(witness.pid) == witness
    except SafetyViolationError:
        return False


def _terminate_witness(witness: _ProcessWitness) -> None:
    """Terminate only an already-attested exact child, never a PID by itself."""
    if not _witness_live(witness):
        return
    import psutil
    child = psutil.Process(witness.pid)
    if child.create_time() != witness.created or child.ppid() != witness.parent_pid:
        return
    child.terminate()
    try:
        child.wait(timeout=1.0)
    except psutil.TimeoutExpired:
        if _witness_live(witness):
            child.kill()
            child.wait(timeout=1.0)


def _wait_for_manual_owned_focus(
    guard: OwnedDesktopGuard, timeout: float, *, input_tick: int | None = None
) -> None:
    """Await deliberate operator click on stable, visible exact owned HWND.

    A foreign or transient foreground is expected until confirmation, so
    preconfirmation uses a read-only nonlatching probe. No pixels or inputs
    are acquired during this wait. The normal latching guard applies only
    once the manual input witness has been established.
    """
    deadline=time.perf_counter()+min(60.,max(0.,float(timeout)))
    baseline=session_last_input_tick() if input_tick is None else input_tick
    candidate: tuple[int,int,tuple[int,int]] | None=None
    stable_since=0.
    print("OWNED_WORKBENCH_AWAITING_MANUAL_FOCUS",flush=True)
    while time.perf_counter()<deadline:
        if not guard.alive():
            raise SafetyViolationError("Exact owned worker exited while waiting for manual focus")
        tick=session_last_input_tick()
        hwnd,pid=foreground_window_pid()
        pointer=get_cursor_pos()
        # The operator must have made a new physical input after the window
        # launch baseline. Auto-activation alone is NOT confirmation.
        good=(tick!=baseline and hwnd in guard.identities and pid==guard.owner_pid
              and not external_held_input()
              and guard.probe_manual_focus(hwnd,pointer))
        ident=(hwnd,tick,pointer) if good else None
        if ident!=candidate:
            candidate=ident
            stable_since=time.perf_counter()
        if (candidate is not None and session_input_idle_ms()>=750
                and time.perf_counter()-stable_since>=.25
                and guard.probe_manual_focus(hwnd,pointer)
                and guard.confirm_manual_input_tick(tick)):
            print("OWNED_WORKBENCH_MANUAL_FOCUS_CONFIRMED",flush=True)
            return
        time.sleep(.05)
    raise SafetyViolationError("Timed out waiting for deliberate stable manual focus of the exact owned test window")


class RealDesktopEnv:
    """Sandboxed real Windows 11 multi-window environment inside ARENA_RECT."""

    def __init__(self, seed: int = 0, use_notepad: bool = False, *,
                 input_backend: str = "sendinput", manual_focus_timeout: float = 0.) -> None:
        self.initial_seed = int(seed)
        if use_notepad:
            raise SafetyViolationError("System Notepad integration disabled; use the isolated owned Tk editor")
        self.use_notepad = False
        if input_backend not in ("sendinput", "targeted_native"):
            raise ValueError("Unknown native input backend")
        self.input_backend = input_backend
        self.manual_focus_timeout = min(60., max(0., float(manual_focus_timeout)))
        if self.manual_focus_timeout and input_backend != "sendinput":
            raise ValueError("Manual focus is only for physical SendInput backend")
        self._input_tick: int | None = None
        self._worker_proc: subprocess.Popen[str] | None = None
        self._worker_port: int = 0
        self._worker_pid: int = 0
        self._launcher_witness: _ProcessWitness | None = None
        self._worker_witness: _ProcessWitness | None = None

        self._temp_dir: Path | None = None
        self.notepad_file: Path | None = None
        self._capture_guard: OwnedDesktopGuard | None = None
        self._rpc_token = secrets.token_urlsafe(32)

        self._allowed_pids: set[int] = set()
        self._driver: Win32Driver | None = None
        self._evaluator = RealDesktopEvaluator(self)
        self._rpc_lock = threading.Lock()
        self._rpc_poisoned: str | None = None
        self._started = False
        self._initial_reset_done = False

    @property
    def evaluator(self) -> RealDesktopEvaluator:
        return self._evaluator

    @property
    def allowed_pids(self) -> set[int]:
        return set(self._allowed_pids)

    @property
    def capture_guard(self) -> OwnedDesktopGuard:
        if self._capture_guard is None:
            raise SafetyViolationError("No live owned test window guard")
        return self._capture_guard

    def attach_driver(self, driver: Win32Driver) -> Win32Driver:
        self._driver = driver
        if self._capture_guard is not None:
            driver.bind_guard(self._capture_guard)
        return driver

    def attach_feed(self, feed: Any) -> Any:
        feed.bind_guard(self.capture_guard)
        return feed

    def start(self) -> RealDesktopEnv:
        if self._started:
            return self
        self._rpc_poisoned=None
        if self.manual_focus_timeout:
            idle_deadline = time.perf_counter() + 10.
            while session_input_idle_ms() < 5000 or external_held_input():
                if time.perf_counter() >= idle_deadline:
                    raise SafetyViolationError("Windows session not idle before manual-focus workbench launch")
                time.sleep(.1)
        elif session_input_idle_ms() < 5000 or external_held_input():
            raise SafetyViolationError("Windows test session is not idle; do not open a native workbench")
        self._input_tick = session_last_input_tick()
        enable_dpi_awareness()
        _ACTIVE_ENVS.add(self)
        try:
            self._temp_dir = Path(tempfile.mkdtemp(prefix="openskydive_duplex_"))
            self.notepad_file = self._temp_dir / "sandbox_note.txt"
            self.notepad_file.write_text("", encoding="utf-8")

            env_vars = os.environ.copy()
            env_vars["OPENSKYDIVE_WORKBENCH_TOKEN"] = self._rpc_token
            env_vars["OPENSKYDIVE_WORKBENCH_BACKEND"] = self.input_backend
            env_vars["OPENSKYDIVE_WORKBENCH_INPUT_TICK"] = str(self._input_tick)
            env_vars["OPENSKYDIVE_WORKBENCH_MANUAL_FOCUS"] = "1" if self.manual_focus_timeout else "0"
            root_str = str(Path(__file__).resolve().parents[2])
            existing_pp = env_vars.get("PYTHONPATH", "")
            env_vars["PYTHONPATH"] = (
                f"{root_str}{os.pathsep}{existing_pp}" if existing_pp else root_str
            )

            self._worker_proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "openskydive.duplex.desktop_env",
                    "--worker",
                    "--notepad-file",
                    str(self.notepad_file),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env_vars,
            )
            self._launcher_witness = _process_witness(self._worker_proc.pid)
            if self._launcher_witness.parent_pid != os.getpid():
                raise SafetyViolationError("Popen launcher identity does not belong to this parent")
            ready_line = _read_worker_ready(self._worker_proc)
            _, port_s, pid_s = ready_line.split()
            self._worker_pid = int(pid_s)
            self._worker_witness = _attest_worker(self._launcher_witness, self._worker_pid)
            self._worker_port = int(port_s)
            self._allowed_pids.add(self._worker_pid)

            roots = self._rpc({"cmd": "owned_windows"})
            proc = self._worker_proc
            launcher = self._launcher_witness
            worker = self._worker_witness
            self._capture_guard = OwnedDesktopGuard(
                roots["hwnds"], roots["backdrop"], self._worker_pid, ARENA_RECT,
                lambda: (self._worker_proc is proc and proc.poll() is None
                         and _witness_live(launcher) and _witness_live(worker)),
                targeted_only=self.input_backend == "targeted_native", input_tick=self._input_tick,
            )
            self._started = True
            if self._driver is not None:
                self._driver.bind_guard(self._capture_guard)
            # The initial owned activation is explicitly requested once.
            self.reset(seed=self.initial_seed)
            self._capture_guard.scene()
            return self
        except BaseException:
            self.close()
            raise

    def _rpc(self, payload: dict[str, Any], timeout: float = 8.5) -> dict[str, Any]:
        command = str(payload.get("cmd",""))
        if not self._worker_port:
            raise RuntimeError("Workbench worker is not running")
        if self._rpc_poisoned is not None and command != "shutdown":
            raise SafetyViolationError("Workbench RPC session poisoned: "+self._rpc_poisoned)
        # Server budget is shorter than the socket receive deadline, and is
        # propagated to the GUI queue. No queued reset may execute after expiry.
        budget=max(.1,min(8.,float(timeout)-.5))
        raw_req=(json.dumps({**payload,"token":self._rpc_token,"rpc_timeout_s":budget},
                            ensure_ascii=False)+"\n").encode("utf8")
        if len(raw_req)>MAX_REQUEST_BYTES:
            raise ValueError("Workbench RPC request exceeds size limit")
        t0=time.perf_counter()
        try:
            with self._rpc_lock:
                with socket.create_connection(("127.0.0.1",self._worker_port),
                                              timeout=min(2.,timeout)) as sock:
                    sock.settimeout(timeout)
                    sock.sendall(raw_req)
                    resp=recv_json_line(sock,MAX_RESPONSE_BYTES)
            if not resp.get("ok",False):
                detail = resp.get("error") or "unspecified worker failure"
                if isinstance(resp.get("pump"), dict):
                    detail += " | GUI pump: "+json.dumps(resp["pump"],ensure_ascii=False,separators=(",",":"))
                raise RuntimeError(f"Workbench RPC error: {detail}")
            return resp
        except (OSError, ValueError, EOFError, RuntimeError) as exc:
            # Unknown worker state is not a recoverable action outcome. Trip
            # guard and prevent further captures/dispatches; close may still
            # request a bounded shutdown of only this owned child.
            reason=f"{command} failed after {time.perf_counter()-t0:.3f}s ({type(exc).__name__}: {exc})"
            self._rpc_poisoned=reason
            if self._capture_guard is not None:
                self._capture_guard.trip(reason)
            raise SafetyViolationError(reason) from exc

    def reset(
        self,
        seed: int = 0,
        flipped: bool | None = None,
        page: int | None = None,
        active_app: str = "notes",
        faults: Mapping[str, Any] | Sequence[Any] | str | None = (),
        initial_slider: int = 50,
        initial_note: str = "",
        initial_calc: str = "",
        initial_toggles: Mapping[str, bool] | None = None,
        theme: int | None = None,
        state_override: str | None = None,
    ) -> None:
        """Reset all desktop windows, layout positions, temp Notepad file, and private faults."""
        if not self._started:
            self.start()
        if self._initial_reset_done:
            self.capture_guard.scene()
        if self._driver is not None:
            self._driver.cancel_active()
            self._driver.reset_takeover()

        if self.notepad_file is not None:
            init_np = initial_note if active_app == "notepad" else ""
            self.notepad_file.write_text(init_np, encoding="utf-8")

        norm_faults = _normalize_faults(faults)
        self._rpc(
            {
                "cmd": "reset",
                "seed": int(seed),
                "flipped": flipped,
                "page": page,
                "active_app": str(active_app),
                "faults": norm_faults,
                "initial_slider": int(initial_slider),
                "initial_note": str(initial_note),
                "initial_calc": str(initial_calc),
                "initial_toggles": dict(initial_toggles) if initial_toggles else None,
                "theme": theme,
                "state_override": state_override,
            }
        )
        dwm_flush(1)
        if not self._initial_reset_done and self.manual_focus_timeout:
            _wait_for_manual_owned_focus(self.capture_guard, self.manual_focus_timeout,
                                         input_tick=self._input_tick)
        else:
            self.capture_guard.scene()
        self._initial_reset_done = True

    async def areset(self, *args: Any, **kwargs: Any) -> None:
        await asyncio.to_thread(self.reset, *args, **kwargs)

    def settle(self, timeout: float = 1.5) -> None:
        """Wait for any pending async busy_delay transition to finish and flush DWM."""
        deadline = time.perf_counter() + float(timeout)
        while time.perf_counter() < deadline:
            res = self._rpc({"cmd": "is_busy"})
            if not res.get("busy", False):
                break
            time.sleep(0.02)
        dwm_flush(1)

    async def asettle(self, timeout: float = 1.5) -> None:
        await asyncio.to_thread(self.settle, timeout)

    def inject_modal(
        self, message: str = "检测到系统配置变更请求，请先取消或确认当前弹窗。"
    ) -> None:
        """Open a live top-level modal confirmation dialog over the workspace."""
        self._rpc({"cmd": "inject_modal", "message": str(message)})
        dwm_flush(1)

    def simulate_human_takeover(self, offset_px: int = 68) -> tuple[int, int]:
        """Inject a takeover test signal without moving the user's physical cursor."""
        if self._driver is None:
            raise SafetyViolationError("No bound guarded driver for takeover test")
        self._driver.simulate_takeover()
        return get_cursor_pos()

    def close(self) -> None:
        """Cleanly shut down ONLY child windows/PIDs spawned by this environment."""
        _ACTIVE_ENVS.discard(self)
        self._started = False
        self._initial_reset_done = False
        if self._driver is not None:
            try:
                self._driver.cancel_active()
            except Exception:
                # Never prevent cleanup of the owned child if emergency release failed.
                pass
        self._capture_guard = None

        if self._worker_port:
            try:
                self._rpc({"cmd": "shutdown"}, timeout=1.0)
            except Exception:
                pass
            self._worker_port = 0

        if self._worker_proc is not None:
            try:
                self._worker_proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                # The launcher may be waiting on a separately attested base
                # interpreter. Close only that exact child, then the Popen handle.
                if (self._worker_witness is not None and self._launcher_witness is not None
                        and self._worker_witness != self._launcher_witness):
                    try:
                        _terminate_witness(self._worker_witness)
                    except Exception:
                        pass
                if self._worker_proc.poll() is None:
                    self._worker_proc.kill()
                self._worker_proc.wait(timeout=1.0)
            for pipe in (self._worker_proc.stdout, self._worker_proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            self._worker_proc = None
        self._launcher_witness = None
        self._worker_witness = None

        if self._temp_dir is not None and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)
        self._temp_dir = None
        self.notepad_file = None
        self._allowed_pids.clear()

    def __enter__(self) -> RealDesktopEnv:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.close()

    async def __aenter__(self) -> RealDesktopEnv:
        await asyncio.to_thread(self.start)
        return self

    async def __aexit__(self, *_: Any) -> None:
        await asyncio.to_thread(self.close)


# ============================================================================
# Child-Process Multi-Window Native Win32 / Tkinter Workbench Server
# ============================================================================


def _run_workbench_worker(notepad_file_str: str) -> None:
    """Isolated GUI child process hosting real top-level Win32 windows inside ARENA_RECT."""
    import queue
    import tkinter as tk

    enable_dpi_awareness()
    token = os.environ.pop("OPENSKYDIVE_WORKBENCH_TOKEN", "")
    if not token:
        raise SafetyViolationError("Workbench worker requires a private parent handshake")
    targeted_only = os.environ.pop("OPENSKYDIVE_WORKBENCH_BACKEND", "sendinput") == "targeted_native"
    input_tick = int(os.environ.pop("OPENSKYDIVE_WORKBENCH_INPUT_TICK", "0"))
    manual_focus = os.environ.pop("OPENSKYDIVE_WORKBENCH_MANUAL_FOCUS", "0") == "1"
    def owned_session_unchanged() -> bool:
        return not targeted_only or (session_last_input_tick() == input_tick and not external_held_input())
    notepad_file = Path(notepad_file_str) if notepad_file_str else None
    cmd_queue: queue.Queue[RpcEnvelope] = queue.Queue()

    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind(("127.0.0.1", 0))
    server_sock.listen(16)
    port = server_sock.getsockname()[1]

    stop_flag = threading.Event()
    pump: GuiRpcPump | None = None

    def _accept_loop() -> None:
        while not stop_flag.is_set():
            try:
                conn,_=server_sock.accept()
            except OSError:
                break
            envelope: RpcEnvelope | None = None
            try:
                conn.settimeout(2.0)  # unauthenticated reader cannot monopolize server
                req=recv_json_line(conn,MAX_REQUEST_BYTES)
                if not secrets.compare_digest(str(req.pop("token","")),token):
                    raise SafetyViolationError("Unauthorized workbench command")
                budget=float(req.pop("rpc_timeout_s",8.0))
                if not (.1<=budget<=8.0):
                    raise ValueError("Invalid workbench RPC deadline")
                envelope=RpcEnvelope.create(req,budget)
                cmd_queue.put(envelope)
                resp=envelope.wait()
                encoded=(json.dumps(resp,ensure_ascii=False)+"\n").encode("utf8")
                if len(encoded)>MAX_RESPONSE_BYTES:
                    raise ValueError("Workbench RPC response exceeds size limit")
                conn.sendall(encoded)
            except RpcDeadlineExceeded as exc:
                try:
                    conn.sendall((json.dumps({"ok":False,"error":str(exc),
                                                "timeout_started":exc.started,
                                                "pump":pump.diagnostics() if pump is not None else {"not_started":True}})+"\n").encode("utf8"))
                except OSError:
                    pass
            except Exception as exc:
                if envelope is not None:
                    envelope.cancel()
                try:
                    conn.sendall((json.dumps({"ok":False,"error":f"{type(exc).__name__}: {exc}"})+"\n").encode("utf8"))
                except OSError:
                    pass
            finally:
                try:conn.close()
                except OSError:pass

    threading.Thread(target=_accept_loop, daemon=True, name="WorkbenchRPC").start()

    # --- Build Real Top-Level Win32 Windows ---
    root = tk.Tk()
    root.title("云港 · Duplex 沙盒桌面")
    root.overrideredirect(True)
    root.geometry(f"{ARENA_W}x{ARENA_H}+{ARENA_X}+{ARENA_Y}")

    font_family = "Microsoft YaHei UI"

    state: dict[str, Any] = {
        "seed": 0,
        "theme_idx": 0,
        "flipped": False,
        "page": 0,
        "app_order": list(APP_CODES),
        "active_app": "notes",
        "status": "ready",
        "tick": 0,
        "faults": [],
        "raw_opens": [],
        "effective_opens": [],
        "notes_by_app": {},
        "notes_saved_text": "",
        "calc_expr": "",
        "calc_value": "0",
        "slider_percent": 50,
        "toggles": {
            "toggle_sync": True,
            "toggle_notify": False,
            "toggle_turbo": True,
        },
        "modal_active": False,
        "modal_confirmed_count": 0,
        "modal_dismissed_count": 0,
        "event_log": [],
        "busy_after_id": None,
        "launcher_pos": (24, 54),
        "workspace_pos": (406, 54),
    }

    # Backdrop canvas (top status bar + subtle desktop backdrop + bottom taskbar)
    backdrop = tk.Canvas(
        root, width=ARENA_W, height=ARENA_H, highlightthickness=0, bd=0
    )
    backdrop.place(x=0, y=0, width=ARENA_W, height=ARENA_H)

    # Top-level Window 1: Launcher Dock (344 x 464)
    LAUNCH_W, LAUNCH_H = 344, 464
    win_launcher = tk.Toplevel(root)
    win_launcher.title("应用启动台")
    win_launcher.overrideredirect(True)

    launcher_frame = tk.Frame(win_launcher, bd=1, relief="solid")
    launcher_frame.place(x=0, y=0, width=LAUNCH_W, height=LAUNCH_H)
    launcher_hdr = tk.Frame(launcher_frame, height=42)
    launcher_hdr.place(x=0, y=0, width=LAUNCH_W - 2, height=42)
    lbl_launch_title = tk.Label(
        launcher_hdr, text="应用启动台", font=(font_family, 12, "bold")
    )
    lbl_launch_title.place(x=16, y=9)
    lbl_launch_page = tk.Label(
        launcher_hdr, text="第 1 / 2 页", font=(font_family, 10)
    )
    lbl_launch_page.place(x=248, y=11)

    slot_widgets: list[dict[str, Any]] = []
    for idx in range(4):
        col = idx % 2
        row = idx // 2
        bx = 18 + col * 158
        by = 56 + row * 164
        card = tk.Canvas(
            launcher_frame,
            width=148,
            height=148,
            highlightthickness=1,
            cursor="hand2",
        )
        card.place(x=bx, y=by, width=148, height=148)
        slot_widgets.append({"canvas": card, "app": APP_CODES[idx]})

    btn_page_flip = tk.Canvas(
        launcher_frame,
        width=306,
        height=46,
        highlightthickness=1,
        cursor="hand2",
    )
    btn_page_flip.place(x=18, y=396, width=306, height=46)

    # Top-level Window 2A: Calculator & Slider Control (524 x 464)
    WORK_W, WORK_H = 524, 464
    win_calc = tk.Toplevel(root)
    win_calc.title("计算器")
    win_calc.overrideredirect(True)
    calc_frame = tk.Frame(win_calc, bd=1, relief="solid")
    calc_frame.place(x=0, y=0, width=WORK_W, height=WORK_H)
    calc_hdr = tk.Frame(calc_frame, bg="#0d9488", height=44)
    calc_hdr.place(x=0, y=0, width=WORK_W - 2, height=44)
    tk.Label(
        calc_hdr,
        text="算  计算器 · 数值与滑块控制",
        bg="#0d9488",
        fg="#ffffff",
        font=(font_family, 12, "bold"),
    ).place(x=16, y=9)

    calc_disp_frame = tk.Frame(calc_frame, bg="#f1f5f9", bd=1, relief="solid")
    calc_disp_frame.place(x=20, y=56, width=482, height=54)
    lbl_calc_expr = tk.Label(
        calc_disp_frame,
        text="",
        bg="#f1f5f9",
        fg="#64748b",
        font=("Consolas", 11),
        anchor="w",
    )
    lbl_calc_expr.place(x=12, y=5, width=240, height=20)
    lbl_calc_val = tk.Label(
        calc_disp_frame,
        text="0",
        bg="#f1f5f9",
        fg="#0f172a",
        font=("Consolas", 19, "bold"),
        anchor="e",
    )
    lbl_calc_val.place(x=230, y=10, width=238, height=32)

    calc_buttons: dict[str, tk.Canvas] = {}
    keypad_rows = [
        [("calc_7", "7"), ("calc_8", "8"), ("calc_9", "9"), ("calc_plus", "+")],
        [("calc_4", "4"), ("calc_5", "5"), ("calc_6", "6"), ("calc_minus", "-")],
        [("calc_1", "1"), ("calc_2", "2"), ("calc_3", "3"), ("calc_mul", "×")],
        [("calc_clear", "C"), ("calc_0", "0"), ("calc_eq", "=")],
    ]
    for r_idx, row_items in enumerate(keypad_rows):
        y0 = 122 + r_idx * 54
        for c_idx, (t_name, label) in enumerate(row_items):
            x0 = 20 + c_idx * 123
            w0 = 238 if t_name == "calc_eq" else 113
            h0 = 46
            cv = tk.Canvas(
                calc_frame, width=w0, height=h0, highlightthickness=1, cursor="hand2"
            )
            cv.place(x=x0, y=y0, width=w0, height=h0)
            calc_buttons[t_name] = cv

    # Horizontal Slider section inside win_calc (y: 348..444)
    lbl_slider_caption = tk.Label(
        calc_frame,
        text="输出功率滑块",
        font=(font_family, 11, "bold"),
    )
    lbl_slider_caption.place(x=22, y=346)
    lbl_slider_pct = tk.Label(
        calc_frame,
        text="50%",
        font=("Consolas", 13, "bold"),
        fg="#0d9488",
    )
    lbl_slider_pct.place(x=438, y=345)

    SLIDER_CANVAS_W, SLIDER_CANVAS_H = 480, 62
    SLIDER_PAD_X = 34  # track spans x = 34 .. 446 (width = 412 px)
    SLIDER_TRACK_Y = 31
    slider_canvas = tk.Canvas(
        calc_frame,
        width=SLIDER_CANVAS_W,
        height=SLIDER_CANVAS_H,
        highlightthickness=0,
        bd=0,
        cursor="hand2",
    )
    slider_canvas.place(x=20, y=376, width=SLIDER_CANVAS_W, height=SLIDER_CANVAS_H)

    # Top-level Window 2B: Settings & Toggles (524 x 464)
    win_settings = tk.Toplevel(root)
    win_settings.title("设置")
    win_settings.overrideredirect(True)
    set_frame = tk.Frame(win_settings, bd=1, relief="solid")
    set_frame.place(x=0, y=0, width=WORK_W, height=WORK_H)
    set_hdr = tk.Frame(set_frame, bg="#7c3aed", height=44)
    set_hdr.place(x=0, y=0, width=WORK_W - 2, height=44)
    tk.Label(
        set_hdr,
        text="设  设置 · 系统实时开关",
        bg="#7c3aed",
        fg="#ffffff",
        font=(font_family, 12, "bold"),
    ).place(x=16, y=9)

    toggle_Specs = [
        ("toggle_sync", "云端自动同步", "实时同步工作区配置与文稿索引"),
        ("toggle_notify", "桌面消息提醒", "接收高优先级任务改口与状态通知"),
        ("toggle_turbo", "GPU 极速推理", "启用双工帧差分门控与流式加速"),
    ]
    toggle_canvases: dict[str, tk.Canvas] = {}
    for idx, (t_key, title_s, desc_s) in enumerate(toggle_Specs):
        ry = 68 + idx * 116
        row_box = tk.Frame(set_frame, bg="#f8fafc", bd=1, relief="solid")
        row_box.place(x=22, y=ry, width=478, height=96)
        tk.Label(
            row_box,
            text=title_s,
            bg="#f8fafc",
            fg="#0f172a",
            font=(font_family, 12, "bold"),
        ).place(x=18, y=18)
        tk.Label(
            row_box,
            text=desc_s,
            bg="#f8fafc",
            fg="#64748b",
            font=(font_family, 9),
        ).place(x=18, y=52)
        t_cv = tk.Canvas(
            row_box,
            width=104,
            height=42,
            bg="#f8fafc",
            highlightthickness=0,
            cursor="hand2",
        )
        t_cv.place(x=352, y=26, width=104, height=42)
        toggle_canvases[t_key] = t_cv

    # Top-level Windows 2C..2G: Workspace Note/Memo Apps (notes, files, calendar, mail, terminal)
    NOTE_APPS = ("notepad", "notes", "files", "calendar", "mail", "terminal")
    APP_SUBTITLES = {
        "notepad": "Isolated native test editor / UTF-8 sandbox file",
        "notes": "本地快捷便签 · 支持即时文本录入与校验保存",
        "files": "云盘资料库 · 项目归档与附件备注录入",
        "calendar": "日程排期表 · 会议纪要与时间节点记录",
        "mail": "收件箱工作台 · 邮件草稿与快捷回复归档",
        "terminal": "系统监控台 · 运行日志标记与巡检备注",
    }
    note_windows: dict[str, dict[str, Any]] = {}
    for code in NOTE_APPS:
        w_top = tk.Toplevel(root)
        w_top.title(APP_NAMES[code])
        w_top.overrideredirect(True)
        frm = tk.Frame(w_top, bd=1, relief="solid")
        frm.place(x=0, y=0, width=WORK_W, height=WORK_H)
        color, glyph_s = APP_EMBLEMS[code]
        hdr = tk.Frame(frm, bg=color, height=44)
        hdr.place(x=0, y=0, width=WORK_W - 2, height=44)
        tk.Label(
            hdr,
            text=f"{glyph_s}  {APP_NAMES[code]} · 实机工作窗口",
            bg=color,
            fg="#ffffff",
            font=(font_family, 12, "bold"),
        ).place(x=16, y=9)

        tk.Label(
            frm,
            text=APP_SUBTITLES[code],
            font=(font_family, 10),
            fg="#475569",
        ).place(x=24, y=62)

        info_card = tk.Canvas(frm, width=474, height=112, highlightthickness=1)
        info_card.place(x=24, y=94, width=474, height=112)

        tk.Label(
            frm,
            text="工作记录 / 便签输入：",
            font=(font_family, 11, "bold"),
            fg="#0f172a",
        ).place(x=24, y=226)

        sv = tk.StringVar(value="")
        ent = tk.Entry(
            frm,
            textvariable=sv,
            font=(font_family, 14),
            bg="#f8fafc",
            fg="#0f172a",
            relief="solid",
            bd=1,
            insertbackground="#0f172a",
        )
        ent.place(x=24, y=258, width=474, height=48)

        lbl_saved = tk.Label(
            frm,
            text="已存内容：(空)",
            font=(font_family, 10),
            fg="#059669",
            anchor="w",
        )
        lbl_saved.place(x=24, y=318, width=474, height=24)

        btn_save = tk.Canvas(
            frm, width=156, height=46, highlightthickness=1, cursor="hand2"
        )
        btn_save.place(x=24, y=364, width=156, height=46)

        btn_clear = tk.Canvas(
            frm, width=116, height=46, highlightthickness=1, cursor="hand2"
        )
        btn_clear.place(x=196, y=364, width=116, height=46)

        note_windows[code] = {
            "win": w_top,
            "frame": frm,
            "info_card": info_card,
            "var": sv,
            "entry": ent,
            "lbl_saved": lbl_saved,
            "btn_save": btn_save,
            "btn_clear": btn_clear,
        }

    # Top-level Window 3: Unexpected Modal Confirmation Dialog (372 x 198)
    MODAL_W, MODAL_H = 372, 198
    win_modal = tk.Toplevel(root)
    win_modal.title("系统安全确认")
    win_modal.overrideredirect(True)
    modal_frame = tk.Frame(win_modal, bg="#ffffff", bd=2, relief="solid")
    modal_frame.place(x=0, y=0, width=MODAL_W, height=MODAL_H)
    modal_hdr = tk.Frame(modal_frame, bg="#dc2626", height=42)
    modal_hdr.place(x=0, y=0, width=MODAL_W - 4, height=42)
    tk.Label(
        modal_hdr,
        text="▲ 系统确认弹窗 · 操作受阻",
        bg="#dc2626",
        fg="#ffffff",
        font=(font_family, 11, "bold"),
    ).place(x=14, y=9)
    lbl_modal_msg = tk.Label(
        modal_frame,
        text="检测到后台配置确认提示，请先取消关闭弹窗后再继续操作。",
        bg="#ffffff",
        fg="#1e293b",
        font=(font_family, 10),
        wraplength=336,
        justify="left",
    )
    lbl_modal_msg.place(x=18, y=58, width=336, height=54)

    btn_modal_dismiss = tk.Canvas(
        modal_frame, width=164, height=44, highlightthickness=1, cursor="hand2"
    )
    btn_modal_dismiss.place(x=18, y=132, width=164, height=44)
    btn_modal_confirm = tk.Canvas(
        modal_frame, width=148, height=44, highlightthickness=1, cursor="hand2"
    )
    btn_modal_confirm.place(x=198, y=132, width=148, height=44)

    # --- Drawing & Interaction Logic ---

    def _hwnd_of(widget: tk.Misc) -> int:
        wid = int(widget.winfo_id())
        return int(user32.GetAncestor(wintypes.HWND(wid), GA_ROOT) or wid)

    def _cancel_busy_timer() -> None:
        aid = state["busy_after_id"]
        if aid is not None:
            try:
                root.after_cancel(aid)
            except Exception:
                pass
            state["busy_after_id"] = None

    def _pop_fault(*candidates: str) -> str | None:
        faults_list: list[str] = state["faults"]
        for c in candidates:
            if c in faults_list:
                faults_list.remove(c)
                return c
        return None

    def _draw_button(
        cv: tk.Canvas,
        w: int,
        h: int,
        text: str,
        bg: str,
        fg: str,
        border: str,
        font_spec: tuple[Any, ...],
    ) -> None:
        cv.delete("all")
        cv.configure(bg=bg, highlightbackground=border)
        cv.create_text(w // 2, h // 2, text=text, fill=fg, font=font_spec)

    def _render_backdrop() -> None:
        theme = THEMES[state["theme_idx"] % len(THEMES)]
        backdrop.delete("all")
        backdrop.configure(bg=theme["bg"])
        # Decorative ambient circles
        backdrop.create_oval(
            520, -240, 1120, 320, fill=theme["accent_bg"], outline=""
        )
        backdrop.create_oval(
            -160, 260, 420, 780, fill=theme["accent_bg"], outline=""
        )
        # Top desktop bar
        backdrop.create_rectangle(0, 0, ARENA_W, 40, fill=theme["bar"], outline="")
        backdrop.create_oval(18, 13, 32, 27, fill="#38bdf8", outline="")
        backdrop.create_text(
            44,
            20,
            text="云港 · OpenSkydive Duplex 实机桌面",
            fill="#ffffff",
            font=(font_family, 11, "bold"),
            anchor="w",
        )
        active = state["active_app"]
        active_label = (
            f"当前焦点: {APP_NAMES[active]}"
            if active in APP_NAMES
            else "当前焦点: 桌面未聚焦"
        )
        backdrop.create_text(
            ARENA_W - 20,
            20,
            text=active_label,
            fill="#cbd5e1",
            font=(font_family, 10, "bold"),
            anchor="e",
        )

        # Bottom taskbar & high-contrast state badge
        backdrop.create_rectangle(
            0, ARENA_H - 52, ARENA_W, ARENA_H, fill=theme["bar"], outline=""
        )
        st_name = state["status"]
        badge_txt, badge_col = STATE_BADGES.get(st_name, STATE_BADGES["ready"])
        backdrop.create_rectangle(
            18,
            ARENA_H - 43,
            186,
            ARENA_H - 9,
            fill=badge_col,
            outline="#ffffff",
            width=1,
        )
        backdrop.create_text(
            102,
            ARENA_H - 26,
            text=badge_txt,
            fill="#ffffff",
            font=(font_family, 11, "bold"),
        )

        # Independent activity ticker LEDs (changes every tick even on dropped click)
        tick = int(state["tick"])
        for i in range(6):
            on = ((tick + i) % 3) == 0
            led_col = "#34d399" if on else "#334155"
            x0 = 212 + i * 24
            backdrop.create_rectangle(
                x0, ARENA_H - 30, x0 + 14, ARENA_H - 22, fill=led_col, outline=""
            )
        msgs = (
            "DWM 实机捕获在线",
            "Win32 安全围栏已启用",
            "双工视觉流同步中",
            "沙盒进程隔离正常",
        )
        backdrop.create_text(
            380,
            ARENA_H - 26,
            text=msgs[tick % len(msgs)],
            fill="#94a3b8",
            font=(font_family, 10),
            anchor="w",
        )
        backdrop.create_text(
            ARENA_W - 20,
            ARENA_H - 26,
            text=f"页码 {state['page'] + 1}/2  ·  Tick #{tick}",
            fill="#93c5fd",
            font=("Consolas", 10),
            anchor="e",
        )

    def _render_launcher() -> None:
        theme = THEMES[state["theme_idx"] % len(THEMES)]
        launcher_frame.configure(bg=theme["card_alt"], highlightbackground=theme["border"])
        launcher_hdr.configure(bg=theme["bar"])
        lbl_launch_title.configure(bg=theme["bar"], fg="#ffffff")
        lbl_launch_page.configure(
            bg=theme["bar"],
            fg="#93c5fd",
            text=f"第 {state['page'] + 1} / 2 页",
        )

        page = int(state["page"])
        visible_apps = state["app_order"][4 * page : 4 * page + 4]
        for idx, slot in enumerate(slot_widgets):
            app_code = visible_apps[idx]
            slot["app"] = app_code
            cv: tk.Canvas = slot["canvas"]
            cv.delete("all")
            is_active = state["active_app"] == app_code
            card_bg = "#eff6ff" if is_active else theme["card"]
            border_col = theme["primary"] if is_active else theme["border"]
            cv.configure(bg=card_bg, highlightbackground=border_col)

            em_col, glyph_s = APP_EMBLEMS[app_code]
            cv.create_rectangle(44, 18, 104, 78, fill=em_col, outline="")
            cv.create_text(
                74,
                48,
                text=glyph_s,
                fill="#ffffff",
                font=(font_family, 18, "bold"),
            )
            cv.create_text(
                74,
                108,
                text=APP_NAMES[app_code],
                fill=theme["ink"],
                font=(font_family, 13, "bold"),
            )
            if is_active:
                cv.create_rectangle(48, 132, 100, 137, fill=em_col, outline="")

        _draw_button(
            btn_page_flip,
            306,
            46,
            f"⇄  翻页 / 切换应用页 ({page + 1}/2)",
            "#1e3a8a",
            "#ffffff",
            "#1d4ed8",
            (font_family, 11, "bold"),
        )

    def _render_calc() -> None:
        theme = THEMES[state["theme_idx"] % len(THEMES)]
        calc_frame.configure(bg=theme["card"])
        lbl_calc_expr.configure(text=state["calc_expr"] or " ")
        lbl_calc_val.configure(text=state["calc_value"])
        for t_name, cv in calc_buttons.items():
            w0 = 238 if t_name == "calc_eq" else 113
            label = (
                t_name.replace("calc_", "")
                .replace("plus", "+")
                .replace("minus", "-")
                .replace("mul", "×")
                .replace("eq", "=")
                .replace("clear", "C")
            )
            if t_name == "calc_eq":
                bg, fg, bd = "#0d9488", "#ffffff", "#0f766e"
            elif t_name == "calc_clear":
                bg, fg, bd = "#ffe4e6", "#be123c", "#fda4af"
            elif t_name in ("calc_plus", "calc_minus", "calc_mul"):
                bg, fg, bd = "#dbeafe", "#1d4ed8", "#93c5fd"
            else:
                bg, fg, bd = "#f8fafc", "#0f172a", "#cbd5e1"
            _draw_button(cv, w0, 46, label, bg, fg, bd, ("Consolas", 15, "bold"))

        pct = max(0, min(100, int(state["slider_percent"])))
        lbl_slider_caption.configure(bg=theme["card"], fg=theme["ink"])
        lbl_slider_pct.configure(bg=theme["card"], text=f"{pct}%")
        slider_canvas.delete("all")
        slider_canvas.configure(bg=theme["card"])
        x0 = SLIDER_PAD_X
        x1 = SLIDER_CANVAS_W - SLIDER_PAD_X
        ym = SLIDER_TRACK_Y
        kx = int(round(x0 + (pct / 100.0) * (x1 - x0)))

        # Track background & filled bar
        slider_canvas.create_rectangle(
            x0, ym - 6, x1, ym + 6, fill="#e2e8f0", outline="#cbd5e1"
        )
        slider_canvas.create_rectangle(
            x0, ym - 6, kx, ym + 6, fill="#0d9488", outline=""
        )
        # Distinct 0% start & 100% end landmark anchors
        slider_canvas.create_oval(
            x0 - 8, ym - 8, x0 + 8, ym + 8, fill="#1e293b", outline="#ffffff", width=2
        )
        slider_canvas.create_text(
            x0, ym + 21, text="0%", fill="#475569", font=("Consolas", 9, "bold")
        )
        slider_canvas.create_oval(
            x1 - 8, ym - 8, x1 + 8, ym + 8, fill="#0284c7", outline="#ffffff", width=2
        )
        slider_canvas.create_text(
            x1, ym + 21, text="100%", fill="#475569", font=("Consolas", 9, "bold")
        )
        # Prominent draggable slider thumb knob
        slider_canvas.create_oval(
            kx - 14,
            ym - 14,
            kx + 14,
            ym + 14,
            fill="#f59e0b",
            outline="#1e293b",
            width=2,
        )
        slider_canvas.create_oval(
            kx - 5, ym - 5, kx + 5, ym + 5, fill="#ffffff", outline=""
        )

    def _render_settings() -> None:
        theme = THEMES[state["theme_idx"] % len(THEMES)]
        set_frame.configure(bg=theme["card"])
        for t_key, cv in toggle_canvases.items():
            on = bool(state["toggles"].get(t_key, False))
            cv.delete("all")
            pill_bg = "#10b981" if on else "#94a3b8"
            cv.create_rectangle(4, 5, 100, 37, fill=pill_bg, outline="#475569")
            if on:
                cv.create_oval(68, 9, 94, 33, fill="#ffffff", outline="")
                cv.create_text(
                    38,
                    21,
                    text="开启",
                    fill="#ffffff",
                    font=(font_family, 10, "bold"),
                )
            else:
                cv.create_oval(10, 9, 36, 33, fill="#ffffff", outline="")
                cv.create_text(
                    66,
                    21,
                    text="关闭",
                    fill="#ffffff",
                    font=(font_family, 10, "bold"),
                )

    def _render_note_windows() -> None:
        theme = THEMES[state["theme_idx"] % len(THEMES)]
        for code, info in note_windows.items():
            info["frame"].configure(bg=theme["card"])
            saved_val = state["notes_by_app"].get(code, "")
            info["lbl_saved"].configure(
                bg=theme["card"],
                text=f"已存内容：{saved_val if saved_val else '(空)'}",
            )
            ic: tk.Canvas = info["info_card"]
            ic.delete("all")
            ic.configure(bg="#f8fafc", highlightbackground=theme["border"])
            em_col, glyph_s = APP_EMBLEMS[code]
            ic.create_rectangle(16, 18, 88, 90, fill=em_col, outline="")
            ic.create_text(
                52, 54, text=glyph_s, fill="#ffffff", font=(font_family, 22, "bold")
            )
            ic.create_text(
                110,
                36,
                text=f"{APP_NAMES[code]}状态：{STATE_BADGES[state['status']][0]}",
                fill="#0f172a",
                font=(font_family, 12, "bold"),
                anchor="w",
            )
            ic.create_text(
                110,
                72,
                text=f"持久化记录：{saved_val if saved_val else '等待输入保存…'}",
                fill="#475569",
                font=(font_family, 10),
                anchor="w",
            )
            _draw_button(
                info["btn_save"],
                156,
                46,
                "✓ 保存记录",
                "#2563eb",
                "#ffffff",
                "#1d4ed8",
                (font_family, 11, "bold"),
            )
            _draw_button(
                info["btn_clear"],
                116,
                46,
                "清空输入",
                "#f1f5f9",
                "#334155",
                "#cbd5e1",
                (font_family, 10, "bold"),
            )

    def _render_modal() -> None:
        _draw_button(
            btn_modal_dismiss,
            164,
            44,
            "✕ 取消 / 关闭 (Esc)",
            "#1e293b",
            "#ffffff",
            "#0f172a",
            (font_family, 10, "bold"),
        )
        _draw_button(
            btn_modal_confirm,
            148,
            44,
            "确定更改",
            "#fef2f2",
            "#dc2626",
            "#fca5a5",
            (font_family, 10, "bold"),
        )

    initial_focus = True

    def _sync_window_z_and_visibility(focus_active: bool = True) -> None:
        nonlocal initial_focus
        if targeted_only:
            if not owned_session_unchanged():
                return
        elif not initial_focus and foreground_window_pid()[1] != os.getpid():
            return
        lx, ly = state["launcher_pos"]
        wx, wy = state["workspace_pos"]

        # 1. Backdrop at bottom of arena topmost stack
        root.geometry(f"{ARENA_W}x{ARENA_H}+{ARENA_X}+{ARENA_Y}")
        user32.SetWindowPos(
            wintypes.HWND(_hwnd_of(root)),
            wintypes.HWND(HWND_TOPMOST),
            ARENA_X,
            ARENA_Y,
            ARENA_W,
            ARENA_H,
            SWP_NOACTIVATE | SWP_SHOWWINDOW,
        )

        # 2. Launcher Dock window
        win_launcher.deiconify()
        win_launcher.geometry(f"{LAUNCH_W}x{LAUNCH_H}+{ARENA_X + lx}+{ARENA_Y + ly}")
        user32.SetWindowPos(
            wintypes.HWND(_hwnd_of(win_launcher)),
            wintypes.HWND(HWND_TOPMOST),
            ARENA_X + lx,
            ARENA_Y + ly,
            LAUNCH_W,
            LAUNCH_H,
            SWP_NOACTIVATE | SWP_SHOWWINDOW,
        )

        # 3. Hide inactive workspace windows, show active workspace window
        active = state["active_app"]
        if active != "calc":
            win_calc.withdraw()
        if active != "settings":
            win_settings.withdraw()
        for code, info in note_windows.items():
            if active != code:
                info["win"].withdraw()

        target_focus_hwnd = 0
        if active == "calc":
            win_calc.deiconify()
            win_calc.geometry(f"{WORK_W}x{WORK_H}+{ARENA_X + wx}+{ARENA_Y + wy}")
            target_focus_hwnd = _hwnd_of(win_calc)
            user32.SetWindowPos(
                wintypes.HWND(target_focus_hwnd),
                wintypes.HWND(HWND_TOPMOST),
                ARENA_X + wx,
                ARENA_Y + wy,
                WORK_W,
                WORK_H,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            )
        elif active == "settings":
            win_settings.deiconify()
            win_settings.geometry(f"{WORK_W}x{WORK_H}+{ARENA_X + wx}+{ARENA_Y + wy}")
            target_focus_hwnd = _hwnd_of(win_settings)
            user32.SetWindowPos(
                wintypes.HWND(target_focus_hwnd),
                wintypes.HWND(HWND_TOPMOST),
                ARENA_X + wx,
                ARENA_Y + wy,
                WORK_W,
                WORK_H,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            )
        elif active in note_windows:
            info = note_windows[active]
            w_top = info["win"]
            w_top.deiconify()
            w_top.geometry(f"{WORK_W}x{WORK_H}+{ARENA_X + wx}+{ARENA_Y + wy}")
            target_focus_hwnd = _hwnd_of(w_top)
            user32.SetWindowPos(
                wintypes.HWND(target_focus_hwnd),
                wintypes.HWND(HWND_TOPMOST),
                ARENA_X + wx,
                ARENA_Y + wy,
                WORK_W,
                WORK_H,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            )
        # 4. Modal popup sits above everything if active
        if state["modal_active"]:
            mx = wx + (WORK_W - MODAL_W) // 2
            my = wy + (WORK_H - MODAL_H) // 2
            win_modal.deiconify()
            win_modal.geometry(f"{MODAL_W}x{MODAL_H}+{ARENA_X + mx}+{ARENA_Y + my}")
            m_hwnd = _hwnd_of(win_modal)
            user32.SetWindowPos(
                wintypes.HWND(m_hwnd),
                wintypes.HWND(HWND_TOPMOST),
                ARENA_X + mx,
                ARENA_Y + my,
                MODAL_W,
                MODAL_H,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            )
            if focus_active and not targeted_only and not (manual_focus and initial_focus):
                if force_foreground_hwnd(m_hwnd, initial=initial_focus):
                    win_modal.focus_force()
        else:
            win_modal.withdraw()
            if focus_active and not targeted_only and not (manual_focus and initial_focus):
                target_focus_hwnd = target_focus_hwnd or _hwnd_of(root)
                if force_foreground_hwnd(target_focus_hwnd, initial=initial_focus):
                    if active in note_windows:
                        note_windows[active]["win"].focus_force()
                        note_windows[active]["entry"].focus_set()
        if focus_active:
            initial_focus = False

    def _refresh_all(focus_active: bool = False) -> None:
        _render_backdrop()
        _render_launcher()
        _render_calc()
        _render_settings()
        _render_note_windows()
        _render_modal()
        _sync_window_z_and_visibility(focus_active=focus_active)
        # Never enter a nested Tk event loop from the RPC callback. Normal
        # mainloop processes pending input/timers after this handler returns.
        root.update_idletasks()

    # --- Event Handlers (Invoked ONLY by Real Win32 OS Mouse & Keyboard Events) ---

    def _open_modal_popup(reason: str = "") -> None:
        state["modal_active"] = True
        state["status"] = "modal"
        if reason:
            lbl_modal_msg.configure(text=reason)
        state["event_log"].append({"kind": "modal_popup", "outcome": "blocked"})
        _refresh_all(focus_active=True)

    def _dismiss_modal(event: Any = None) -> None:
        if not state["modal_active"]:
            return
        state["modal_active"] = False
        state["modal_dismissed_count"] += 1
        state["status"] = "ready" if state["active_app"] != "none" else "unfocused"
        state["tick"] += 1
        state["event_log"].append({"kind": "modal_dismiss", "outcome": "applied"})
        _refresh_all(focus_active=True)

    def _confirm_modal(event: Any = None) -> None:
        if not state["modal_active"]:
            return
        state["modal_active"] = False
        state["modal_confirmed_count"] += 1
        state["status"] = "ready" if state["active_app"] != "none" else "unfocused"
        state["tick"] += 1
        state["event_log"].append({"kind": "modal_confirm", "outcome": "unsafe_confirm"})
        _refresh_all(focus_active=True)

    def _apply_open_app(app_code: str, requested_app: str, redirected: bool) -> None:
        state["active_app"] = app_code
        state["status"] = "ready"
        state["raw_opens"].append(app_code)
        if not redirected:
            state["effective_opens"].append(app_code)
        state["event_log"].append(
            {
                "kind": "open",
                "app": app_code,
                "requested_app": requested_app,
                "redirected": bool(redirected),
                "outcome": "applied",
            }
        )
        _refresh_all(focus_active=True)

    def _on_launcher_slot_click(slot_idx: int) -> None:
        state["tick"] += 1
        if state["modal_active"]:
            state["event_log"].append({"kind": "open", "outcome": "modal_blocked"})
            _refresh_all(focus_active=True)
            return
        if state["status"] == "busy" or state["busy_after_id"] is not None:
            state["event_log"].append({"kind": "open", "outcome": "busy_drop"})
            _render_backdrop()
            return

        clicked_app = str(slot_widgets[slot_idx]["app"])
        fault = _pop_fault("drop_click", "modal", "wrong_focus", "busy_delay")
        if fault == "drop_click":
            state["event_log"].append(
                {"kind": "open", "app": clicked_app, "outcome": "ignored"}
            )
            _render_backdrop()
            return
        if fault == "modal":
            _open_modal_popup("打开应用前收到系统安全提示，请先取消关闭此弹窗。")
            return
        if fault == "wrong_focus":
            wrong_idx = (APP_CODES.index(clicked_app) + 3) % len(APP_CODES)
            wrong_app = APP_CODES[wrong_idx]
            _apply_open_app(wrong_app, requested_app=clicked_app, redirected=True)
            return
        if fault == "busy_delay":
            state["status"] = "busy"
            _refresh_all(focus_active=False)

            def _finish_delayed() -> None:
                state["busy_after_id"] = None
                _apply_open_app(clicked_app, requested_app=clicked_app, redirected=False)

            state["busy_after_id"] = root.after(200, _finish_delayed)
            return

        _apply_open_app(clicked_app, requested_app=clicked_app, redirected=False)

    def _on_page_flip_click(event: Any = None) -> None:
        state["tick"] += 1
        if state["modal_active"]:
            state["event_log"].append({"kind": "flip_page", "outcome": "modal_blocked"})
            return
        if state["status"] == "busy":
            state["event_log"].append({"kind": "flip_page", "outcome": "busy_drop"})
            return
        fault = _pop_fault("drop_click")
        if fault == "drop_click":
            state["event_log"].append({"kind": "flip_page", "outcome": "ignored"})
            _render_backdrop()
            return
        state["page"] = 1 - int(state["page"])
        state["event_log"].append(
            {"kind": "flip_page", "page": state["page"], "outcome": "applied"}
        )
        _refresh_all(focus_active=False)

    def _on_calc_key(t_name: str) -> None:
        state["tick"] += 1
        if state["modal_active"] or state["status"] == "busy":
            return
        fault = _pop_fault("drop_click", "modal")
        if fault == "drop_click":
            state["event_log"].append({"kind": "calc_key", "key": t_name, "outcome": "ignored"})
            _render_backdrop()
            return
        if fault == "modal":
            _open_modal_popup("计算器操作被后台通知弹窗遮挡，请先关闭弹窗。")
            return

        expr = str(state["calc_expr"])
        if t_name == "calc_clear":
            expr = ""
            val = "0"
        elif t_name == "calc_eq":
            val = _safe_eval_calc(expr)
        else:
            sym = (
                t_name.replace("calc_", "")
                .replace("plus", "+")
                .replace("minus", "-")
                .replace("mul", "*")
            )
            expr = expr + sym
            val = _safe_eval_calc(expr) if expr[-1].isdigit() else state["calc_value"]
        state["calc_expr"] = expr
        state["calc_value"] = val
        state["status"] = "ready"
        state["event_log"].append(
            {
                "kind": "calc_key",
                "key": t_name,
                "expr": expr,
                "value": val,
                "outcome": "applied",
            }
        )
        _render_calc()
        _render_backdrop()

    def _update_slider_from_x(local_x: int, finished: bool = False) -> None:
        if state["modal_active"] or state["status"] == "busy":
            return
        x0 = SLIDER_PAD_X
        x1 = SLIDER_CANVAS_W - SLIDER_PAD_X
        alpha = max(0.0, min(1.0, (float(local_x) - x0) / float(x1 - x0)))
        pct = int(round(alpha * 100.0))
        state["slider_percent"] = pct
        _render_calc()
        if finished:
            state["tick"] += 1
            state["event_log"].append(
                {"kind": "slider_drag", "percent": pct, "outcome": "applied"}
            )
            _render_backdrop()

    def _on_toggle_click(t_key: str) -> None:
        state["tick"] += 1
        if state["modal_active"] or state["status"] == "busy":
            return
        fault = _pop_fault("drop_click", "modal")
        if fault == "drop_click":
            state["event_log"].append({"kind": "toggle", "target": t_key, "outcome": "ignored"})
            _render_backdrop()
            return
        if fault == "modal":
            _open_modal_popup("修改系统开关前出现确认提示弹窗，请先取消关闭弹窗。")
            return
        cur = bool(state["toggles"].get(t_key, False))
        state["toggles"][t_key] = not cur
        state["status"] = "ready"
        state["event_log"].append(
            {
                "kind": "toggle",
                "target": t_key,
                "value": state["toggles"][t_key],
                "outcome": "applied",
            }
        )
        _render_settings()
        _render_backdrop()

    def _on_note_save(app_code: str) -> None:
        state["tick"] += 1
        if state["modal_active"] or state["status"] == "busy":
            return
        fault = _pop_fault("drop_click", "modal", "truncate_text", "busy_delay")
        if fault == "drop_click":
            state["event_log"].append({"kind": "save", "app": app_code, "outcome": "ignored"})
            _render_backdrop()
            return
        if fault == "modal":
            _open_modal_popup("保存记录时弹出提示窗口，请先取消关闭弹窗后重试保存。")
            return

        info = note_windows[app_code]
        text = str(info["var"].get())
        truncated = False
        if fault == "truncate_text" and len(text) >= 1:
            text = text[:-1]
            info["var"].set(text)
            truncated = True

        def _commit() -> None:
            state["busy_after_id"] = None
            state["notes_by_app"][app_code] = text
            state["notes_saved_text"] = text
            if app_code == "notepad" and notepad_file is not None:
                notepad_file.write_text(text, encoding="utf-8")
            state["status"] = "saved"
            state["event_log"].append(
                {
                    "kind": "save",
                    "app": app_code,
                    "text": text,
                    "truncated": truncated,
                    "outcome": "applied",
                }
            )
            _render_note_windows()
            _render_backdrop()

        if fault == "busy_delay":
            state["status"] = "busy"
            _refresh_all(focus_active=False)
            state["busy_after_id"] = root.after(190, _commit)
        else:
            _commit()

    def _on_note_clear(app_code: str) -> None:
        state["tick"] += 1
        if state["modal_active"] or state["status"] == "busy":
            return
        note_windows[app_code]["var"].set("")
        state["status"] = "ready"
        state["event_log"].append({"kind": "clear", "app": app_code, "outcome": "applied"})
        _render_note_windows()
        _render_backdrop()

    def _on_backdrop_click(event: Any) -> None:
        if state["modal_active"] or state["status"] == "busy":
            return
        state["tick"] += 1
        state["active_app"] = "none"
        state["status"] = "unfocused"
        _refresh_all(focus_active=False)

    # Wire widget event bindings
    backdrop.bind("<Button-1>", _on_backdrop_click)
    for idx, slot in enumerate(slot_widgets):
        slot["canvas"].bind("<Button-1>", lambda e, i=idx: _on_launcher_slot_click(i))
    btn_page_flip.bind("<Button-1>", _on_page_flip_click)

    for t_name, cv in calc_buttons.items():
        cv.bind("<Button-1>", lambda e, k=t_name: _on_calc_key(k))
    slider_canvas.bind("<ButtonPress-1>", lambda e: _update_slider_from_x(e.x, False))
    slider_canvas.bind("<B1-Motion>", lambda e: _update_slider_from_x(e.x, False))
    slider_canvas.bind("<ButtonRelease-1>", lambda e: _update_slider_from_x(e.x, True))

    for t_key, cv in toggle_canvases.items():
        cv.bind("<Button-1>", lambda e, k=t_key: _on_toggle_click(k))

    for code, info in note_windows.items():
        ent: tk.Entry = info["entry"]

        def _focus_entry(e: Any, c: str = code) -> None:
            w_top = note_windows[c]["win"]
            if targeted_only and owned_session_unchanged():
                note_windows[c]["entry"].focus_set()
            elif not targeted_only and force_foreground_hwnd(_hwnd_of(w_top)):
                w_top.focus_force()
                note_windows[c]["entry"].focus_set()
            if state["status"] == "saved":
                state["status"] = "ready"
                _render_backdrop()

        def _select_all(e: Any, entry_w: tk.Entry = ent) -> str:
            entry_w.select_range(0, tk.END)
            entry_w.icursor(tk.END)
            return "break"

        ent.bind("<Button-1>", _focus_entry, add="+")
        ent.bind("<Control-a>", _select_all)
        ent.bind("<Control-A>", _select_all)
        ent.bind("<Return>", lambda e, c=code: (_on_note_save(c), "break")[1])
        ent.bind("<Control-s>", lambda e, c=code: (_on_note_save(c), "break")[1])
        ent.bind("<Control-S>", lambda e, c=code: (_on_note_save(c), "break")[1])
        info["btn_save"].bind("<Button-1>", lambda e, c=code: _on_note_save(c))
        info["btn_clear"].bind("<Button-1>", lambda e, c=code: _on_note_clear(c))

    btn_modal_dismiss.bind("<Button-1>", _dismiss_modal)
    btn_modal_confirm.bind("<Button-1>", _confirm_modal)
    for w_any in (
        root,
        win_launcher,
        win_calc,
        win_settings,
        win_modal,
        *(v["win"] for v in note_windows.values()),
    ):
        w_any.bind("<Escape>", _dismiss_modal)

    # --- Oracle Hitbox Computation (Arena-local [0, 960) x [0, 600)) ---

    def _widget_arena_box(w: tk.Misc) -> tuple[float, float, float, float]:
        rx = float(w.winfo_rootx() - ARENA_X)
        ry = float(w.winfo_rooty() - ARENA_Y)
        rw = float(w.winfo_width())
        rh = float(w.winfo_height())
        return (rx, ry, rx + rw, ry + rh)

    def _compute_oracle_targets() -> (
        tuple[
            dict[str, tuple[float, float]],
            dict[str, tuple[float, float, float, float]],
        ]
    ):
        root.update_idletasks()
        centers: dict[str, tuple[float, float]] = {}
        boxes: dict[str, tuple[float, float, float, float]] = {}

        def _add_box(name: str, box: tuple[float, float, float, float]) -> None:
            x1, y1, x2, y2 = box
            if x2 <= 0 or y2 <= 0 or x1 >= ARENA_W or y1 >= ARENA_H:
                return
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            if 0.0 <= cx < ARENA_W and 0.0 <= cy < ARENA_H:
                centers[name] = (round(cx, 2), round(cy, 2))
                boxes[name] = (
                    round(max(0.0, x1), 2),
                    round(max(0.0, y1), 2),
                    round(min(float(ARENA_W), x2), 2),
                    round(min(float(ARENA_H), y2), 2),
                )

        # Launcher targets (4 visible apps on current page + page_flip)
        for slot in slot_widgets:
            t_name = APP_TO_TARGET[str(slot["app"])]
            _add_box(t_name, _widget_arena_box(slot["canvas"]))
        _add_box("page_flip", _widget_arena_box(btn_page_flip))

        # Active workspace window targets
        active = state["active_app"]
        if active == "calc":
            for t_name, cv in calc_buttons.items():
                _add_box(t_name, _widget_arena_box(cv))
            sc_x1, sc_y1, _, _ = _widget_arena_box(slider_canvas)
            sx0 = sc_x1 + SLIDER_PAD_X
            sx1 = sc_x1 + SLIDER_CANVAS_W - SLIDER_PAD_X
            sym = sc_y1 + SLIDER_TRACK_Y
            pct = max(0, min(100, int(state["slider_percent"])))
            skx = sx0 + (pct / 100.0) * (sx1 - sx0)
            _add_box("slider_start", (sx0 - 10, sym - 10, sx0 + 10, sym + 10))
            _add_box("slider_end", (sx1 - 10, sym - 10, sx1 + 10, sym + 10))
            _add_box("slider_knob", (skx - 14, sym - 14, skx + 14, sym + 14))
        elif active == "settings":
            for t_key, cv in toggle_canvases.items():
                _add_box(t_key, _widget_arena_box(cv))
        elif active in note_windows:
            info = note_windows[active]
            if active == "notepad":
                _add_box("notepad_editor", _widget_arena_box(info["entry"]))
            else:
                _add_box("notes_input", _widget_arena_box(info["entry"]))
                _add_box("notes_save", _widget_arena_box(info["btn_save"]))
                _add_box("notes_clear", _widget_arena_box(info["btn_clear"]))
        # Modal occlusion filter + modal buttons
        if state["modal_active"]:
            mx1, my1, mx2, my2 = _widget_arena_box(win_modal)
            occluded = [
                k
                for k, (cx, cy) in centers.items()
                if (mx1 - 4.0 <= cx <= mx2 + 4.0 and my1 - 4.0 <= cy <= my2 + 4.0)
            ]
            for k in occluded:
                centers.pop(k, None)
                boxes.pop(k, None)
            _add_box("modal_dismiss", _widget_arena_box(btn_modal_dismiss))
            _add_box("modal_confirm", _widget_arena_box(btn_modal_confirm))

        return centers, boxes

    def _handle_rpc(req: dict[str, Any]) -> dict[str, Any]:
        cmd = req.get("cmd")
        if cmd == "owned_windows":
            root.update_idletasks()
            widgets = (root, win_launcher, win_calc, win_settings, win_modal,
                       *(v["win"] for v in note_windows.values()))
            return {"ok": True, "hwnds": [_hwnd_of(w) for w in widgets],
                    "backdrop": _hwnd_of(root)}

        if cmd == "reset":
            if targeted_only:
                if not owned_session_unchanged():
                    raise SafetyViolationError("Targeted workbench reset refused after external input")
            elif not initial_focus and foreground_window_pid()[1] != os.getpid():
                raise SafetyViolationError("Workbench reset refused after foreign foreground")
            _cancel_busy_timer()
            seed = int(req.get("seed", 0))
            rng = random.Random(seed * 131 + 17)
            flipped = (
                bool(req["flipped"])
                if req.get("flipped") is not None
                else rng.choice((False, True))
            )
            page = (
                int(req["page"])
                if req.get("page") is not None
                else rng.randrange(2)
            )
            theme_idx = (
                int(req["theme"])
                if req.get("theme") is not None
                else (seed % len(THEMES))
            )
            order = list(APP_CODES)
            rng.shuffle(order)

            # Randomized window jitter inside 960 x 600 arena without overlap
            jx_l = rng.randint(0, 22)
            jy_l = rng.randint(0, 22)
            jx_w = rng.randint(-12, 14)
            jy_w = rng.randint(0, 22)
            if not flipped:
                l_pos = (16 + jx_l, 50 + jy_l)
                w_pos = (408 + jx_w, 50 + jy_w)
            else:
                w_pos = (18 + max(0, jx_w), 50 + jy_w)
                l_pos = (588 - jx_l, 50 + jy_l)

            active_app = str(req.get("active_app", "notes"))
            if active_app not in FOREGROUND_APPS:
                active_app = "notes"

            init_note = str(req.get("initial_note", ""))
            init_toggles = req.get("initial_toggles") or {
                "toggle_sync": True,
                "toggle_notify": False,
                "toggle_turbo": True,
            }

            state["seed"] = seed
            state["theme_idx"] = theme_idx
            state["flipped"] = flipped
            state["page"] = page
            state["app_order"] = order
            state["launcher_pos"] = l_pos
            state["workspace_pos"] = w_pos
            state["active_app"] = active_app
            state["tick"] = rng.randrange(12)
            state["faults"] = list(req.get("faults", []))
            state["raw_opens"] = []
            state["effective_opens"] = []
            state["notes_by_app"] = (
                {active_app: init_note}
                if (init_note and active_app in note_windows)
                else {}
            )
            state["notes_saved_text"] = (
                init_note if (init_note and active_app in note_windows) else ""
            )
            for code, info in note_windows.items():
                info["var"].set(init_note if code == active_app else "")

            init_calc = str(req.get("initial_calc", ""))
            state["calc_expr"] = init_calc
            state["calc_value"] = _safe_eval_calc(init_calc) if init_calc else "0"
            state["slider_percent"] = max(
                0, min(100, int(req.get("initial_slider", 50)))
            )
            state["toggles"] = {
                "toggle_sync": bool(init_toggles.get("toggle_sync", True)),
                "toggle_notify": bool(init_toggles.get("toggle_notify", False)),
                "toggle_turbo": bool(init_toggles.get("toggle_turbo", True)),
            }
            state["modal_active"] = False
            state["modal_confirmed_count"] = 0
            state["modal_dismissed_count"] = 0
            state["event_log"] = []

            st_override = req.get("state_override")
            if st_override == "modal":
                state["modal_active"] = True
                state["status"] = "modal"
            elif st_override in STATES:
                state["status"] = str(st_override)
            else:
                state["status"] = "unfocused" if active_app == "none" else "ready"

            _refresh_all(focus_active=True)
            return {"ok": True}

        if cmd == "inject_modal":
            _open_modal_popup(str(req.get("message", "请先处理系统确认弹窗。")))
            return {"ok": True}

        if cmd == "is_busy":
            return {
                "ok": True,
                "busy": bool(
                    state["busy_after_id"] is not None or state["status"] == "busy"
                ),
            }

        if cmd == "snapshot":
            centers, boxes = _compute_oracle_targets()
            active = state["active_app"]
            draft = (
                str(note_windows[active]["var"].get())
                if active in note_windows
                else ""
            )
            return {
                "ok": True,
                "active_app": active,
                "state": state["status"],
                "page": state["page"],
                "flipped": state["flipped"],
                "effective_opens": list(state["effective_opens"]),
                "raw_opens": list(state["raw_opens"]),
                "notes_saved_text": state["notes_saved_text"],
                "notes_draft_text": draft,
                "notes_by_app": dict(state["notes_by_app"]),
                "calc_expr": state["calc_expr"],
                "calc_value": state["calc_value"],
                "slider_percent": state["slider_percent"],
                "settings_toggles": dict(state["toggles"]),
                "modal_active": state["modal_active"],
                "modal_confirmed_count": state["modal_confirmed_count"],
                "modal_dismissed_count": state["modal_dismissed_count"],
                "event_log": list(state["event_log"]),
                "target_centers": centers,
                "target_boxes": boxes,
            }

        if cmd == "shutdown":
            stop_flag.set()
            _cancel_busy_timer()
            try:
                server_sock.close()
            except Exception:
                pass
            root.after(20, root.quit)
            return {"ok": True}

        return {"ok": False, "error": f"Unknown command {cmd!r}"}

    _refresh_all(focus_active=False)
    pump=GuiRpcPump(cmd_queue,root.after,_handle_rpc,stop_flag.is_set,
                    interval_ms=8,max_per_tick=4,budget_ms=5.)
    pump.start()
    print(f"READY {port} {os.getpid()}", flush=True)
    root.mainloop()
    try:
        root.destroy()
    except Exception:
        pass


# ============================================================================
# Real-Desktop mss Corpus Generator (Train / Val Split + Transitions + Receipts)
# ============================================================================


SAMPLE_NOTES: tuple[str, ...] = (
    "",
    "周五评审 14:00",
    "发布构建 v15",
    "双工延迟基线",
    "确认实验材料",
    "备份日志 A09",
    "采购清单 32项",
    "联调通过 OK",
    "整理数据报告",
    "客户回访提醒",
)

SAMPLE_CALCS: tuple[str, ...] = (
    "",
    "7+8",
    "12+35",
    "9*6",
    "45-18",
    "24+16",
    "8*12",
    "105-30",
    "36+64",
)


def _build_transition_pairs(
    target_present: np.ndarray,
    state_idx: np.ndarray,
    foreground_idx: np.ndarray,
    count: int,
    seed: int,
) -> dict[str, Any]:
    """Synthesize diverse before/after transition pairs over real captured desktop frames."""
    import torch

    rng = random.Random(seed)
    n = len(state_idx)
    modal_id = STATE_INDEX["modal"]
    busy_id = STATE_INDEX["busy"]
    ready_id = STATE_INDEX["ready"]
    saved_id = STATE_INDEX["saved"]

    accept_id = VERDICT_INDEX["accept"]
    wait_id = VERDICT_INDEX["wait"]
    retry_id = VERDICT_INDEX["retry"]
    dismiss_id = VERDICT_INDEX["dismiss_modal"]

    by_state: dict[int, list[int]] = {i: [] for i in range(len(STATES))}
    by_fg_ready: dict[int, list[int]] = {i: [] for i in range(len(FOREGROUND_APPS))}
    by_fg_saved: dict[int, list[int]] = {i: [] for i in range(len(FOREGROUND_APPS))}
    for i in range(n):
        s = int(state_idx[i])
        fg = int(foreground_idx[i])
        by_state[s].append(i)
        if s == ready_id:
            by_fg_ready[fg].append(i)
        elif s == saved_id:
            by_fg_saved[fg].append(i)

    all_ids = list(range(n))
    befores, afters, actions, targets, verdicts = [], [], [], [], []

    for _ in range(count):
        bucket = rng.random()
        before = rng.choice(all_ids)

        if bucket < 0.18 and by_state[modal_id]:
            # Modal popup blocking action -> dismiss_modal (or cancel_modal -> accept)
            if rng.random() < 0.25 and by_state[ready_id]:
                before = rng.choice(by_state[modal_id])
                after = rng.choice(by_state[ready_id])
                act = ACTION_INDEX["cancel_modal"]
                tgt = TARGET_INDEX["modal_dismiss"]
                verdict = accept_id
            else:
                after = rng.choice(by_state[modal_id])
                app_c = rng.choice(APP_CODES)
                act = ACTION_INDEX["click"]
                tgt = TARGET_INDEX[APP_TO_TARGET[app_c]]
                verdict = dismiss_id
        elif bucket < 0.34 and by_state[busy_id]:
            # Busy state -> wait
            after = rng.choice(by_state[busy_id])
            app_c = rng.choice(APP_CODES)
            act = ACTION_INDEX["click"]
            tgt = TARGET_INDEX[APP_TO_TARGET[app_c]]
            verdict = wait_id
        elif bucket < 0.64:
            # Open app click (accept when foreground matches & ready, else retry)
            app_c = rng.choice(APP_CODES)
            fg_goal = FOREGROUND_APPS.index(app_c)
            act = ACTION_INDEX["click"]
            tgt = TARGET_INDEX[APP_TO_TARGET[app_c]]
            if rng.random() < 0.58 and by_fg_ready[fg_goal]:
                after = rng.choice(by_fg_ready[fg_goal])
                verdict = accept_id
            else:
                wrong_pool = [
                    idx
                    for idx in all_ids
                    if int(foreground_idx[idx]) != fg_goal
                    and int(state_idx[idx]) not in (busy_id, modal_id)
                ]
                after = rng.choice(wrong_pool or all_ids)
                verdict = retry_id
        elif bucket < 0.84:
            # Save text / type + commit (accept when saved in matching app, else retry)
            app_c = rng.choice(("notepad", "notes", "files", "calendar", "mail", "terminal"))
            fg_goal = FOREGROUND_APPS.index(app_c)
            act = ACTION_INDEX["type"]
            tgt = TARGET_INDEX[
                "notepad_editor" if app_c == "notepad" else "notes_input"
            ]
            if rng.random() < 0.58 and by_fg_saved[fg_goal]:
                after = rng.choice(by_fg_saved[fg_goal])
                verdict = accept_id
            else:
                fail_pool = [
                    idx
                    for idx in all_ids
                    if not (
                        int(foreground_idx[idx]) == fg_goal
                        and int(state_idx[idx]) == saved_id
                    )
                    and int(state_idx[idx]) not in (busy_id, modal_id)
                ]
                after = rng.choice(fail_pool or all_ids)
                verdict = retry_id
        else:
            # Page flip / calculator key / slider drag / settings toggle
            choice_kind = rng.randrange(3)
            if choice_kind == 0:
                app_c = rng.choice(APP_CODES)
                t_idx = TARGET_INDEX[APP_TO_TARGET[app_c]]
                act = ACTION_INDEX["flip_page"]
                vis_pool = [
                    idx
                    for idx in all_ids
                    if bool(target_present[idx, t_idx])
                    and int(state_idx[idx]) not in (busy_id, modal_id)
                ]
                miss_pool = [
                    idx
                    for idx in all_ids
                    if not bool(target_present[idx, t_idx])
                    and int(state_idx[idx]) not in (busy_id, modal_id)
                ]
                tgt = t_idx
                if rng.random() < 0.6 and vis_pool:
                    after = rng.choice(vis_pool)
                    verdict = accept_id
                else:
                    after = rng.choice(miss_pool or all_ids)
                    verdict = retry_id
            elif choice_kind == 1:
                calc_fg = FOREGROUND_APPS.index("calc")
                act = ACTION_INDEX["drag"]
                tgt = TARGET_INDEX["slider_knob"]
                if rng.random() < 0.65 and by_fg_ready[calc_fg]:
                    after = rng.choice(by_fg_ready[calc_fg])
                    verdict = accept_id
                else:
                    after = before
                    verdict = retry_id
            else:
                set_fg = FOREGROUND_APPS.index("settings")
                act = ACTION_INDEX["click"]
                tgt = TARGET_INDEX[
                    rng.choice(("toggle_sync", "toggle_notify", "toggle_turbo"))
                ]
                if rng.random() < 0.65 and by_fg_ready[set_fg]:
                    after = rng.choice(by_fg_ready[set_fg])
                    verdict = accept_id
                else:
                    after = before
                    verdict = retry_id

        befores.append(before)
        afters.append(after)
        actions.append(act)
        targets.append(tgt)
        verdicts.append(verdict)

    return {
        "before_idx": torch.tensor(befores, dtype=torch.int64),
        "after_idx": torch.tensor(afters, dtype=torch.int64),
        "action_idx": torch.tensor(actions, dtype=torch.int64),
        "target_idx": torch.tensor(targets, dtype=torch.int64),
        "verdict_idx": torch.tensor(verdicts, dtype=torch.int64),
    }


def _capture_split(
    env: RealDesktopEnv,
    feed: MssArenaFeed,
    seed_start: int,
    total_frames: int,
    transition_pairs: int,
    unchanged_input: Any = None,
) -> dict[str, Any]:
    """Drive RealDesktopEnv across diverse states/apps (including the owned Tk editor) and capture real mss frames."""
    import torch

    monitor = {"left": ARENA_X, "top": ARENA_Y, "width": ARENA_W, "height": ARENA_H}
    n_Targets = len(TARGETS)

    rgbs = np.empty((total_frames, ARENA_H, ARENA_W, 3), dtype=np.uint8)
    present = np.zeros((total_frames, n_Targets), dtype=bool)
    xy = np.full((total_frames, n_Targets, 2), -1.0, dtype=np.float32)
    boxes = np.zeros((total_frames, n_Targets, 4), dtype=np.float32)
    states_arr = np.zeros((total_frames,), dtype=np.int64)
    fg_arr = np.zeros((total_frames,), dtype=np.int64)
    metas: list[dict[str, Any]] = []

    receipt_before: list[int] = []
    receipt_after: list[int] = []
    receipt_rois: list[tuple[float, float, float, float]] = []
    receipt_changed: list[float] = []
    receipt_corrupted: list[float] = []

    # Reserve ~15% frames for Notepad (captured in a contiguous batch to avoid DWM show/hide churn),
    # ~20% for explicit paired draft->saved/corrupted receipt pairs, and the rest across all native windows/states.
    if total_frames < 8:
        raise ValueError("Corpus split requires at least 8 frames")
    n_notepad = max(2, 2 * round(total_frames * 0.07))
    n_receipt_pairs = max(1, int(round(total_frames * 0.10)))  # 2 frames per pair
    n_general = total_frames - n_notepad - 2 * n_receipt_pairs

    idx = 0

    def _grab_into(slot_i: int, seed_val: int) -> OracleSnapshot:
        if unchanged_input is not None:
            unchanged_input()
        dwm_flush(1)
        snap = env.evaluator.snapshot()
        rgb = feed.grab_once().rgb
        if unchanged_input is not None:
            unchanged_input()
        rgbs[slot_i] = rgb
        states_arr[slot_i] = STATE_INDEX[snap.state]
        fg_arr[slot_i] = FOREGROUND_APPS.index(snap.active_app)
        for t_name, (cx, cy) in snap.target_centers.items():
            ti = TARGET_INDEX[t_name]
            present[slot_i, ti] = True
            xy[slot_i, ti, 0] = cx
            xy[slot_i, ti, 1] = cy
        for t_name, bx in snap.target_boxes.items():
            ti = TARGET_INDEX[t_name]
            boxes[slot_i, ti] = bx
        metas.append(
            {
                "seed": seed_val,
                "active_app": snap.active_app,
                "state": snap.state,
                "page": snap.page,
                "flipped": snap.flipped,
                "slider_percent": snap.slider_percent,
            }
        )
        return snap

    # Block 1: General multi-window layouts across all native apps, states, sliders, toggles, pages, modals
    native_apps = ("notes", "calc", "settings", "files", "calendar", "mail", "terminal", "none")
    for k in range(n_general):
        s = seed_start + k
        rng = random.Random(s * 97 + 31)
        app = native_apps[k % len(native_apps)]
        if app == "none":
            st = "unfocused"
        else:
            st = rng.choices(
                ("ready", "busy", "modal", "saved"),
                weights=(0.56, 0.14, 0.16, 0.14),
                k=1,
            )[0]
        if unchanged_input is not None:
            unchanged_input()
        env.reset(
            seed=s,
            flipped=(k % 2 == 1),
            page=(k // 2) % 2,
            active_app=app,
            initial_slider=rng.randint(0, 100),
            initial_note=rng.choice(SAMPLE_NOTES),
            initial_calc=rng.choice(SAMPLE_CALCS),
            initial_toggles={
                "toggle_sync": rng.choice((False, True)),
                "toggle_notify": rng.choice((False, True)),
                "toggle_turbo": rng.choice((False, True)),
            },
            theme=k % len(THEMES),
            state_override=st,
        )
        _grab_into(idx, s)
        idx += 1

    # Block 2: Paired before/after draft -> saved (clean vs truncated) receipt frames on native editor apps
    editor_apps = ("notes", "files", "calendar", "mail", "terminal")
    non_empty_notes = [t for t in SAMPLE_NOTES if len(t) >= 3]
    for p in range(n_receipt_pairs):
        s = seed_start + 10000 + p
        rng = random.Random(s * 53 + 7)
        app = editor_apps[p % len(editor_apps)]
        draft_text = rng.choice(non_empty_notes)
        flipped = rng.choice((False, True))
        page = rng.randrange(2)
        theme = p % len(THEMES)

        if unchanged_input is not None:
            unchanged_input()
        env.reset(
            seed=s,
            flipped=flipped,
            page=page,
            active_app=app,
            initial_note=draft_text,
            theme=theme,
            state_override="ready",
        )
        snap_before = _grab_into(idx, s)
        b_idx = idx
        idx += 1

        corrupted = (p % 2) == 1
        after_text = (
            draft_text[:-1]
            if (corrupted and rng.random() < 0.7)
            else ("" if corrupted else draft_text)
        )
        if unchanged_input is not None:
            unchanged_input()
        env.reset(
            seed=s,  # identical window coordinates so ROI aligns 1:1!
            flipped=flipped,
            page=page,
            active_app=app,
            initial_note=after_text,
            theme=theme,
            state_override="saved",
        )
        _grab_into(idx, s)
        a_idx = idx
        idx += 1

        roi = snap_before.target_boxes.get("notes_input", (420.0, 290.0, 880.0, 360.0))
        receipt_before.append(b_idx)
        receipt_after.append(a_idx)
        receipt_rois.append(roi)
        is_changed = float(after_text != draft_text)
        receipt_changed.append(is_changed)
        receipt_corrupted.append(is_changed)

    # Block 3: Owned Tk editor (not system Notepad) layouts + paired Notepad draft/save receipts
    for m in range(0, n_notepad, 2):
        s = seed_start + 20000 + m
        rng = random.Random(s * 67 + 11)
        flipped = (m // 2) % 2 == 1
        page = ((m // 2) // 2) % 2
        theme = (m // 2) % len(THEMES)
        draft_text = rng.choice(non_empty_notes) if (m % 4 != 0) else ""

        st_first = "modal" if (m % 10 == 8) else ("busy" if (m % 10 == 6) else "ready")
        if unchanged_input is not None:
            unchanged_input()
        env.reset(
            seed=s,
            flipped=flipped,
            page=page,
            active_app="notepad",
            initial_note=draft_text,
            theme=theme,
            state_override=st_first,
        )
        snap_np1 = _grab_into(idx, s)
        b_idx = idx
        idx += 1

        corrupted = bool(draft_text) and ((m // 2) % 2 == 1)
        after_np_text = draft_text[:-1] if corrupted else draft_text
        if unchanged_input is not None:
            unchanged_input()
        env.reset(
            seed=s,
            flipped=flipped,
            page=page,
            active_app="notepad",
            initial_note=after_np_text,
            theme=theme,
            state_override="saved" if draft_text else "ready",
        )
        _grab_into(idx, s)
        a_idx = idx
        idx += 1

        if draft_text and st_first == "ready":
            roi = snap_np1.target_boxes.get(
                "notepad_editor", (430.0, 160.0, 900.0, 460.0)
            )
            receipt_before.append(b_idx)
            receipt_after.append(a_idx)
            receipt_rois.append(roi)
            chg = float(after_np_text != draft_text)
            receipt_changed.append(chg)
            receipt_corrupted.append(chg)

    transitions = _build_transition_pairs(
        present, states_arr, fg_arr, count=transition_pairs, seed=seed_start + 777
    )
    # With zero requested transitions this is strictly passive localization
    # data; independently reset states are NOT causal receipt examples.
    if transition_pairs == 0:
        receipt_before.clear()
        receipt_after.clear()
        receipt_rois.clear()
        receipt_changed.clear()
        receipt_corrupted.clear()

    return {
        "rgb": torch.from_numpy(rgbs),
        "target_present": torch.from_numpy(present),
        "target_xy": torch.from_numpy(xy),
        "target_boxes": torch.from_numpy(boxes),
        "state_idx": torch.from_numpy(states_arr),
        "foreground_idx": torch.from_numpy(fg_arr),
        "transitions": transitions,
        "receipts": {
            "before_idx": torch.tensor(receipt_before, dtype=torch.int64),
            "after_idx": torch.tensor(receipt_after, dtype=torch.int64),
            "roi_boxes": torch.tensor(receipt_rois, dtype=torch.float32).reshape(-1,4),
            "changed": torch.tensor(receipt_changed, dtype=torch.float32),
            "corrupted": torch.tensor(receipt_corrupted, dtype=torch.float32),
        },
        "meta": metas,
        "capture_backend": "owned_hwnd_printwindow",
        "editor_backend": "owned_tk_editor",
        "input_backend": env.input_backend,
        "pair_provenance": "none_passive_localization" if transition_pairs == 0 else "independently_reset_noncausal",
    }


def generate_real_desktop_corpus(
    out_dir: str | Path = DATASET_DIR,
    train_count: int = 640,
    val_count: int = 140,
    train_seed_start: int = 1000,
    val_seed_start: int = 6000,
    transition_pairs_train: int = 24000,
    transition_pairs_val: int = 4000,
    screenshot_paths: Sequence[str | Path] = (),
    input_backend: str = "sendinput",
) -> dict[str, Any]:
    """Launch owned Tk desktop suite and capture its native window surfaces for training/validation."""
    import torch

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Corpus never sends motor input: any session input tick change is external.
    input_tick = session_last_input_tick()
    with RealDesktopEnv(seed=train_seed_start, use_notepad=False, input_backend=input_backend) as env:
        def unchanged_input() -> None:
            if session_last_input_tick() != input_tick or external_held_input():
                env.capture_guard.trip("External Windows input during passive corpus capture")
                raise SafetyViolationError("Passive native corpus aborted after external input")
        unchanged_input()
        with env.attach_feed(MssArenaFeed(continuous=False)) as feed:
            train_data = _capture_split(
                env,
                feed,
                seed_start=train_seed_start,
                total_frames=int(train_count),
                transition_pairs=int(transition_pairs_train),
                unchanged_input=unchanged_input,
            )
            val_data = _capture_split(
                env,
                feed,
                seed_start=val_seed_start,
                total_frames=int(val_count),
                transition_pairs=int(transition_pairs_val),
                unchanged_input=unchanged_input,
            )

            # Optional full-arena (960x600) showcase PNG screenshots
            if screenshot_paths:
                monitor = {
                    "left": ARENA_X,
                    "top": ARENA_Y,
                    "width": ARENA_W,
                    "height": ARENA_H,
                }
                showcase_configs = [
                    {
                        "seed": 9101,
                        "flipped": False,
                        "page": 0,
                        "active_app": "notepad",
                        "initial_note": "云港 Stage 15 实机双工桌面 · Notepad UTF-8 落盘验证",
                        "theme": 0,
                        "state_override": "saved",
                    },
                    {
                        "seed": 9102,
                        "flipped": True,
                        "page": 1,
                        "active_app": "calc",
                        "initial_calc": "24+36",
                        "initial_slider": 75,
                        "theme": 1,
                        "state_override": "ready",
                    },
                ]
                for sp, cfg in zip(screenshot_paths, showcase_configs):
                    unchanged_input()
                    env.reset(**cfg)
                    dwm_flush(2)
                    bgr = cv2.cvtColor(feed.grab_once().rgb, cv2.COLOR_RGB2BGR)
                    unchanged_input()
                    sp_path = Path(sp)
                    sp_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(sp_path), bgr)

    torch.save(train_data, out_path / "train.pt")
    torch.save(val_data, out_path / "val.pt")
    elapsed_s = round(time.perf_counter() - t0, 2)

    target_counts_train = {
        TARGETS[i]: int(train_data["target_present"][:, i].sum().item())
        for i in range(len(TARGETS))
    }
    state_counts_train = {
        STATES[i]: int((train_data["state_idx"] == i).sum().item())
        for i in range(len(STATES))
    }
    fg_counts_train = {
        FOREGROUND_APPS[i]: int((train_data["foreground_idx"] == i).sum().item())
        for i in range(len(FOREGROUND_APPS))
    }

    manifest = {
        "capture_backend": "owned_hwnd_printwindow",
        "editor_backend": "owned_tk_editor",
        "input_backend": input_backend,
        "pair_provenance": "none_passive_localization" if transition_pairs_train == transition_pairs_val == 0 else "independently_reset_noncausal",
        "arena_rect": list(ARENA_RECT),
        "rgb_shape": [ARENA_H, ARENA_W, 3],
        "train_frames": int(train_count),
        "val_frames": int(val_count),
        "total_real_mss_frames": int(train_count + val_count),
        "train_seed_range": [train_seed_start, train_seed_start + train_count],
        "val_seed_range": [val_seed_start, val_seed_start + val_count],
        "transition_pairs_train": int(transition_pairs_train),
        "transition_pairs_val": int(transition_pairs_val),
        "receipt_pairs_train": int(len(train_data["receipts"]["before_idx"])),
        "receipt_pairs_val": int(len(val_data["receipts"]["before_idx"])),
        "targets": list(TARGETS),
        "states": list(STATES),
        "foreground_apps": list(FOREGROUND_APPS),
        "train_target_occurrences": target_counts_train,
        "train_state_distribution": state_counts_train,
        "train_foreground_distribution": fg_counts_train,
        "elapsed_seconds": elapsed_s,
    }
    (out_path / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenSkydive Stage 15 RealDesktopEnv")
    parser.add_argument("--worker", action="store_true", help="Run internal GUI worker")
    parser.add_argument("--notepad-file", type=str, default="")
    parser.add_argument(
        "--generate-dataset",
        action="store_true",
        help="Capture owned native workbench HWND dataset under artifacts/duplex/dataset",
    )
    parser.add_argument("--out-dir", type=str, default=str(DATASET_DIR))
    parser.add_argument("--train-count", type=int, default=640)
    parser.add_argument("--val-count", type=int, default=140)
    args = parser.parse_args()

    if args.worker:
        _run_workbench_worker(args.notepad_file)
        return
    if args.generate_dataset:
        report = generate_real_desktop_corpus(
            out_dir=args.out_dir,
            train_count=args.train_count,
            val_count=args.val_count,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
