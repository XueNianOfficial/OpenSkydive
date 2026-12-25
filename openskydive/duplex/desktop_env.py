"""Real Windows 11 multi-window desktop workbench, private oracle evaluator, and mss corpus generator.

Policy blindness invariant:
- Runtime policies ONLY receive mss RGB frames (600, 960, 3) from MssArenaFeed and dispatch OS inputs via Win32Driver.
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
from mss import MSS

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


def force_foreground_hwnd(hwnd: int) -> None:
    """Bring an allowlisted sandbox HWND to the front even from a background console process."""
    if not hwnd or not user32.IsWindow(wintypes.HWND(hwnd)):
        return
    fg = int(user32.GetForegroundWindow() or 0)
    fg_tid = (
        int(user32.GetWindowThreadProcessId(wintypes.HWND(fg), None)) if fg else 0
    )
    cur_tid = int(kernel32.GetCurrentThreadId())
    attached = False
    if fg_tid and fg_tid != cur_tid:
        attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
    try:
        user32.BringWindowToTop(wintypes.HWND(hwnd))
        user32.SetForegroundWindow(wintypes.HWND(hwnd))
    finally:
        if attached:
            user32.AttachThreadInput(cur_tid, fg_tid, False)


def _list_notepad_windows() -> list[tuple[int, int]]:
    """Return [(hwnd, pid), ...] for all top-level Win32 Notepad windows."""
    found: list[tuple[int, int]] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def _cb(hwnd: int, _: int) -> bool:
        cls = ctypes.create_unicode_buffer(128)
        user32.GetClassNameW(hwnd, cls, 128)
        if cls.value == "Notepad":
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            found.append((int(hwnd), int(pid.value)))
        return True

    user32.EnumWindows(_cb, 0)
    return found


def _find_notepad_editor_rect(notepad_hwnd: int) -> tuple[int, int, int, int] | None:
    """Locate physical screen rect (l, t, r, b) of Notepad's editable client surface."""
    if not notepad_hwnd or not user32.IsWindow(wintypes.HWND(notepad_hwnd)):
        return None
    best: tuple[int, int, int, int] | None = None

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def _cb(ch: int, _: int) -> bool:
        nonlocal best
        cls = ctypes.create_unicode_buffer(128)
        user32.GetClassNameW(ch, cls, 128)
        if cls.value in ("RichEditD2DPT", "NotepadTextBox", "Edit"):
            rc = wintypes.RECT()
            if user32.GetWindowRect(ch, ctypes.byref(rc)):
                w = int(rc.right - rc.left)
                h = int(rc.bottom - rc.top)
                if w > 80 and h > 60:
                    # Exclude Win11 Notepad top tab+menubar (~88px) and bottom statusbar (~34px)
                    top_pad = 92 if cls.value in ("RichEditD2DPT", "NotepadTextBox") and h > 180 else 8
                    bot_pad = 36 if cls.value in ("RichEditD2DPT", "NotepadTextBox") and h > 180 else 8
                    best = (
                        int(rc.left + 12),
                        int(rc.top + top_pad),
                        int(rc.right - 12),
                        int(max(rc.top + top_pad + 32, rc.bottom - bot_pad)),
                    )
                    if cls.value == "RichEditD2DPT":
                        return False
        return True

    user32.EnumChildWindows(wintypes.HWND(notepad_hwnd), _cb, 0)
    if best is not None:
        return best
    rc = wintypes.RECT()
    if user32.GetWindowRect(wintypes.HWND(notepad_hwnd), ctypes.byref(rc)):
        return (
            int(rc.left + 24),
            int(rc.top + 104),
            int(rc.right - 24),
            int(rc.bottom - 44),
        )
    return None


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


class RealDesktopEnv:
    """Sandboxed real Windows 11 multi-window environment inside ARENA_RECT."""

    def __init__(self, seed: int = 0, use_notepad: bool = True) -> None:
        self.initial_seed = int(seed)
        self.use_notepad = bool(use_notepad)
        self._worker_proc: subprocess.Popen[str] | None = None
        self._worker_port: int = 0
        self._worker_pid: int = 0

        self._temp_dir: Path | None = None
        self.notepad_file: Path | None = None
        self._notepad_popen: subprocess.Popen[bytes] | None = None
        self._notepad_hwnd: int = 0
        self._notepad_pid: int = 0
        self._notepad_owned_pid: bool = False
        self._preexisting_notepad_hwnds: set[int] = set()
        self._preexisting_notepad_pids: set[int] = set()

        self._allowed_pids: set[int] = set()
        self._driver: Win32Driver | None = None
        self._evaluator = RealDesktopEvaluator(self)
        self._rpc_lock = threading.Lock()
        self._started = False

    @property
    def evaluator(self) -> RealDesktopEvaluator:
        return self._evaluator

    @property
    def allowed_pids(self) -> set[int]:
        return set(self._allowed_pids)

    def attach_driver(self, driver: Win32Driver) -> Win32Driver:
        """Bind a Win32Driver's PID allowlist to this environment's child PIDs."""
        self._driver = driver
        driver.set_allowed_pids(self._allowed_pids)
        return driver

    def start(self) -> RealDesktopEnv:
        if self._started:
            return self
        enable_dpi_awareness()
        _ACTIVE_ENVS.add(self)
        try:
            self._temp_dir = Path(tempfile.mkdtemp(prefix="openskydive_duplex_"))
            self.notepad_file = self._temp_dir / "sandbox_note.txt"
            self.notepad_file.write_text("", encoding="utf-8")

            env_vars = os.environ.copy()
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
            assert self._worker_proc.stdout is not None
            ready_line = self._worker_proc.stdout.readline().strip()
            if not ready_line.startswith("READY "):
                err_out = ""
                if self._worker_proc.stderr is not None:
                    try:
                        err_out = self._worker_proc.stderr.read()
                    except Exception:
                        pass
                raise RuntimeError(
                    f"Workbench worker failed to initialize: line={ready_line!r} stderr={err_out}"
                )
            _, port_s, pid_s = ready_line.split()
            self._worker_port = int(port_s)
            self._worker_pid = int(pid_s)
            self._allowed_pids.add(self._worker_pid)

            if self.use_notepad:
                self._launch_sandboxed_notepad()

            self._started = True
            self.reset(seed=self.initial_seed)
            if self._driver is not None:
                self._driver.set_allowed_pids(self._allowed_pids)
            return self
        except BaseException:
            self.close()
            raise

    def _launch_sandboxed_notepad(self) -> None:
        assert self.notepad_file is not None
        before = _list_notepad_windows()
        self._preexisting_notepad_hwnds = {h for h, _ in before}
        self._preexisting_notepad_pids = {p for _, p in before}

        self._notepad_popen = subprocess.Popen(["notepad.exe", str(self.notepad_file)])
        if self._notepad_popen.pid > 0:
            self._allowed_pids.add(int(self._notepad_popen.pid))

        hwnd = 0
        wpid = 0
        for _ in range(60):
            time.sleep(0.04)
            now_wins = [
                (h, p)
                for h, p in _list_notepad_windows()
                if h not in self._preexisting_notepad_hwnds
            ]
            if now_wins:
                hwnd, wpid = now_wins[0]
                break

        if not hwnd:
            raise RuntimeError("Timed out waiting for sandboxed Windows Notepad HWND")

        # Wait briefly until RichEditD2DPT / Edit child surface finishes layout.
        for _ in range(30):
            if _find_notepad_editor_rect(hwnd) is not None:
                break
            time.sleep(0.03)

        self._notepad_hwnd = int(hwnd)
        self._notepad_pid = int(wpid)
        self._notepad_owned_pid = wpid not in self._preexisting_notepad_pids
        self._allowed_pids.add(self._notepad_pid)
        user32.ShowWindow(wintypes.HWND(self._notepad_hwnd), SW_HIDE)
        self._rpc(
            {
                "cmd": "attach_notepad",
                "hwnd": self._notepad_hwnd,
                "pid": self._notepad_pid,
            }
        )

    def _rpc(self, payload: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
        if not self._worker_port:
            raise RuntimeError("Workbench worker is not running")
        raw_req = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        with self._rpc_lock:
            with socket.create_connection(
                ("127.0.0.1", self._worker_port), timeout=timeout
            ) as sock:
                sock.sendall(raw_req)
                chunks: list[bytes] = []
                while True:
                    buf = sock.recv(65536)
                    if not buf:
                        break
                    chunks.append(buf)
                    if b"\n" in buf:
                        break
        line = b"".join(chunks).split(b"\n", 1)[0].decode("utf-8")
        resp = json.loads(line)
        if not resp.get("ok", False):
            raise RuntimeError(f"Workbench RPC error: {resp.get('error')}")
        return resp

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
        if self._driver is not None:
            self._driver.reset_takeover()
            self._driver.set_allowed_pids(self._allowed_pids)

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
        """Move physical OS cursor >40px outside ARENA_RECT without clicking to test safe takeover."""
        if self._driver is not None:
            self._driver.arm_takeover_watch()
        tx = int(ARENA_X + ARENA_W + max(45, int(offset_px)))
        ty = int(ARENA_Y + ARENA_H // 2)
        user32.SetCursorPos(tx, ty)
        return tx, ty

    def close(self) -> None:
        """Cleanly shut down ONLY child windows/PIDs spawned by this environment."""
        _ACTIVE_ENVS.discard(self)
        self._started = False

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
                self._worker_proc.kill()
                self._worker_proc.wait(timeout=1.0)
            for pipe in (self._worker_proc.stdout, self._worker_proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            self._worker_proc = None

        if self._notepad_hwnd:
            hwnd = self._notepad_hwnd
            wpid = self._notepad_pid
            owned = self._notepad_owned_pid
            self._notepad_hwnd = 0
            self._notepad_pid = 0
            if owned and wpid > 0:
                hproc = kernel32.OpenProcess(PROCESS_TERMINATE, False, wpid)
                if hproc:
                    kernel32.TerminateProcess(hproc, 0)
                    kernel32.CloseHandle(hproc)
            elif user32.IsWindow(wintypes.HWND(hwnd)):
                # Shared user Notepad process: never kill user's PID; close only our clean window.
                user32.PostMessageW(wintypes.HWND(hwnd), WM_CLOSE, 0, 0)

        if self._notepad_popen is not None:
            if self._notepad_popen.poll() is None:
                try:
                    self._notepad_popen.terminate()
                    self._notepad_popen.wait(timeout=1.0)
                except Exception:
                    try:
                        self._notepad_popen.kill()
                    except Exception:
                        pass
            self._notepad_popen = None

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


def _send_notepad_keys_fast(notepad_hwnd: int, text: str, save: bool = True) -> None:
    """Synchronize Notepad RichEditD2DPT buffer during reset/truncate when Notepad is active."""
    from .win32_driver import (
        INPUT,
        INPUT_KEYBOARD,
        KEYBDINPUT,
        KEYEVENTF_KEYUP,
        KEYEVENTF_UNICODE,
        _send_inputs,
    )

    if not notepad_hwnd or not user32.IsWindow(wintypes.HWND(notepad_hwnd)):
        return
    force_foreground_hwnd(notepad_hwnd)
    rc = _find_notepad_editor_rect(notepad_hwnd)
    if rc is not None:
        cx, cy = (rc[0] + rc[2]) // 2, (rc[1] + rc[3]) // 2
        from .win32_driver import (
            INPUT_MOUSE,
            MOUSEEVENTF_ABSOLUTE,
            MOUSEEVENTF_LEFTDOWN,
            MOUSEEVENTF_LEFTUP,
            MOUSEEVENTF_MOVE,
            MOUSEINPUT,
            _screen_to_absolute,
        )

        ax, ay = _screen_to_absolute(cx, cy)
        clicks = []
        for flag in (
            MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
            MOUSEEVENTF_LEFTDOWN | MOUSEEVENTF_ABSOLUTE,
            MOUSEEVENTF_LEFTUP | MOUSEEVENTF_ABSOLUTE,
        ):
            m = INPUT(type=INPUT_MOUSE)
            m.u.mi = MOUSEINPUT(ax, ay, 0, flag, 0, 0)
            clicks.append(m)
        _send_inputs(clicks)
        time.sleep(0.02)

    def _vk_chord(*vks: int) -> None:
        ev = []
        for vk in vks:
            item = INPUT(type=INPUT_KEYBOARD)
            item.u.ki = KEYBDINPUT(vk, 0, 0, 0, 0)
            ev.append(item)
        for vk in reversed(vks):
            item = INPUT(type=INPUT_KEYBOARD)
            item.u.ki = KEYBDINPUT(vk, 0, KEYEVENTF_KEYUP, 0, 0)
            ev.append(item)
        _send_inputs(ev)

    _vk_chord(0x11, ord("A"))
    time.sleep(0.012)
    _vk_chord(0x2E)  # VK_DELETE
    time.sleep(0.012)
    if text:
        raw = text.encode("utf-16-le")
        units = [
            int.from_bytes(raw[i : i + 2], "little") for i in range(0, len(raw), 2)
        ]
        ev = []
        for u in units:
            kd = INPUT(type=INPUT_KEYBOARD)
            kd.u.ki = KEYBDINPUT(0, u, KEYEVENTF_UNICODE, 0, 0)
            ku = INPUT(type=INPUT_KEYBOARD)
            ku.u.ki = KEYBDINPUT(0, u, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, 0, 0)
            ev.extend((kd, ku))
        _send_inputs(ev)
        time.sleep(0.015)
    if save:
        _vk_chord(0x11, ord("S"))
        time.sleep(0.06)


def _run_workbench_worker(notepad_file_str: str) -> None:
    """Isolated GUI child process hosting real top-level Win32 windows inside ARENA_RECT."""
    import queue
    import tkinter as tk

    enable_dpi_awareness()
    notepad_file = Path(notepad_file_str) if notepad_file_str else None
    cmd_queue: queue.Queue[tuple[dict[str, Any], queue.Queue[dict[str, Any]]]] = (
        queue.Queue()
    )

    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind(("127.0.0.1", 0))
    server_sock.listen(16)
    port = server_sock.getsockname()[1]

    stop_flag = threading.Event()

    def _accept_loop() -> None:
        while not stop_flag.is_set():
            try:
                conn, _ = server_sock.accept()
            except OSError:
                break
            try:
                data = b""
                while b"\n" not in data:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                if data:
                    req = json.loads(data.split(b"\n", 1)[0].decode("utf-8"))
                    reply_q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
                    cmd_queue.put((req, reply_q))
                    resp = reply_q.get(timeout=8.0)
                    conn.sendall(
                        (json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8")
                    )
            except Exception as exc:
                try:
                    conn.sendall(
                        (
                            json.dumps({"ok": False, "error": str(exc)}) + "\n"
                        ).encode("utf-8")
                    )
                except Exception:
                    pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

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
        "notepad_hwnd": 0,
        "notepad_pid": 0,
        "notepad_dirty": False,
        "notepad_last_mtime": 0,
        "notepad_suppress_poll_until": 0.0,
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
    NOTE_APPS = ("notes", "files", "calendar", "mail", "terminal")
    APP_SUBTITLES = {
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

    def _sync_window_z_and_visibility(focus_active: bool = True) -> None:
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

        np_hwnd = int(state["notepad_hwnd"])
        if np_hwnd and user32.IsWindow(wintypes.HWND(np_hwnd)) and active != "notepad":
            user32.ShowWindow(wintypes.HWND(np_hwnd), SW_HIDE)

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
        elif active == "notepad" and np_hwnd and user32.IsWindow(wintypes.HWND(np_hwnd)):
            user32.ShowWindow(wintypes.HWND(np_hwnd), SW_RESTORE)
            user32.SetWindowPos(
                wintypes.HWND(np_hwnd),
                wintypes.HWND(HWND_TOPMOST),
                ARENA_X + wx,
                ARENA_Y + wy,
                WORK_W,
                WORK_H,
                SWP_SHOWWINDOW,
            )
            target_focus_hwnd = np_hwnd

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
                SWP_SHOWWINDOW,
            )
            if focus_active:
                force_foreground_hwnd(m_hwnd)
                win_modal.focus_force()
        else:
            win_modal.withdraw()
            if focus_active and target_focus_hwnd:
                force_foreground_hwnd(target_focus_hwnd)
                if active in note_windows:
                    note_windows[active]["win"].focus_force()
                    note_windows[active]["entry"].focus_set()

    def _refresh_all(focus_active: bool = False) -> None:
        _render_backdrop()
        _render_launcher()
        _render_calc()
        _render_settings()
        _render_note_windows()
        _render_modal()
        _sync_window_z_and_visibility(focus_active=focus_active)
        root.update_idletasks()
        root.update()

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
        if app_code == "notepad":
            state["notepad_dirty"] = True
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
            force_foreground_hwnd(_hwnd_of(w_top))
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
            _add_box("notes_input", _widget_arena_box(info["entry"]))
            _add_box("notes_save", _widget_arena_box(info["btn_save"]))
            _add_box("notes_clear", _widget_arena_box(info["btn_clear"]))
        elif active == "notepad" and state["notepad_hwnd"]:
            rc = _find_notepad_editor_rect(int(state["notepad_hwnd"]))
            if rc is not None:
                _add_box(
                    "notepad_editor",
                    (
                        float(rc[0] - ARENA_X),
                        float(rc[1] - ARENA_Y),
                        float(rc[2] - ARENA_X),
                        float(rc[3] - ARENA_Y),
                    ),
                )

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

    # --- Poll Real Notepad Disk Save & RPC Commands ---

    def _poll_notepad_save() -> None:
        if (
            notepad_file is not None
            and state["active_app"] == "notepad"
            and time.perf_counter() >= state["notepad_suppress_poll_until"]
        ):
            try:
                st = notepad_file.stat()
                if st.st_mtime_ns != state["notepad_last_mtime"]:
                    state["notepad_last_mtime"] = st.st_mtime_ns
                    txt = notepad_file.read_text(encoding="utf-8")
                    truncated = False
                    if _pop_fault("truncate_text") == "truncate_text" and len(txt) >= 1:
                        bad = txt[:-1]
                        state["notepad_suppress_poll_until"] = (
                            time.perf_counter() + 0.35
                        )
                        _send_notepad_keys_fast(
                            int(state["notepad_hwnd"]), bad, save=True
                        )
                        notepad_file.write_text(bad, encoding="utf-8")
                        state["notepad_last_mtime"] = notepad_file.stat().st_mtime_ns
                        txt = bad
                        truncated = True
                    state["status"] = "saved"
                    state["tick"] += 1
                    state["event_log"].append(
                        {
                            "kind": "save",
                            "app": "notepad",
                            "text": txt,
                            "truncated": truncated,
                            "outcome": "applied",
                        }
                    )
                    _render_backdrop()
            except OSError:
                pass
        if not stop_flag.is_set():
            root.after(25, _poll_notepad_save)

    def _handle_rpc(req: dict[str, Any]) -> dict[str, Any]:
        cmd = req.get("cmd")
        if cmd == "attach_notepad":
            state["notepad_hwnd"] = int(req["hwnd"])
            state["notepad_pid"] = int(req["pid"])
            return {"ok": True}

        if cmd == "reset":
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

            # Clean Notepad buffer if it was used in previous episode or starts active
            np_hwnd = int(state["notepad_hwnd"])
            if np_hwnd and (state["notepad_dirty"] or active_app == "notepad"):
                target_np_text = init_note if active_app == "notepad" else ""
                state["notepad_suppress_poll_until"] = time.perf_counter() + 0.4
                user32.ShowWindow(wintypes.HWND(np_hwnd), SW_RESTORE)
                user32.SetWindowPos(
                    wintypes.HWND(np_hwnd),
                    wintypes.HWND(HWND_TOPMOST),
                    ARENA_X + w_pos[0],
                    ARENA_Y + w_pos[1],
                    WORK_W,
                    WORK_H,
                    SWP_SHOWWINDOW,
                )
                _send_notepad_keys_fast(np_hwnd, target_np_text, save=True)
                if notepad_file is not None and notepad_file.exists():
                    state["notepad_last_mtime"] = notepad_file.stat().st_mtime_ns
                state["notepad_dirty"] = active_app == "notepad"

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

            if notepad_file is not None and notepad_file.exists():
                state["notepad_last_mtime"] = notepad_file.stat().st_mtime_ns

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

    def _drain_rpc() -> None:
        while True:
            try:
                req, reply_q = cmd_queue.get_nowait()
            except queue.Empty:
                break
            try:
                reply_q.put(_handle_rpc(req))
            except Exception as exc:
                reply_q.put({"ok": False, "error": str(exc)})
        if not stop_flag.is_set():
            root.after(8, _drain_rpc)

    _refresh_all(focus_active=False)
    root.after(8, _drain_rpc)
    root.after(25, _poll_notepad_save)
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
    sct: MSS,
    seed_start: int,
    total_frames: int,
    transition_pairs: int,
) -> dict[str, Any]:
    """Drive RealDesktopEnv across diverse states/apps (including Notepad) and capture real mss frames."""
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
    n_notepad = max(16, int(round(total_frames * 0.14)))
    if n_notepad % 2 == 1:
        n_notepad += 1
    n_receipt_pairs = max(12, int(round(total_frames * 0.10)))  # 2 frames per pair
    n_general = total_frames - n_notepad - 2 * n_receipt_pairs

    idx = 0

    def _grab_into(slot_i: int, seed_val: int) -> OracleSnapshot:
        dwm_flush(1)
        raw = sct.grab(monitor)
        rgb = cv2.cvtColor(np.asarray(raw), cv2.COLOR_BGRA2RGB)
        snap = env.evaluator.snapshot()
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

    # Block 3: Real Windows 11 Notepad (notepad.exe) layouts + paired Notepad draft/save receipts
    for m in range(0, n_notepad, 2):
        s = seed_start + 20000 + m
        rng = random.Random(s * 67 + 11)
        flipped = (m // 2) % 2 == 1
        page = ((m // 2) // 2) % 2
        theme = (m // 2) % len(THEMES)
        draft_text = rng.choice(non_empty_notes) if (m % 4 != 0) else ""

        st_first = "modal" if (m % 10 == 8) else ("busy" if (m % 10 == 6) else "ready")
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
            "roi_boxes": torch.tensor(receipt_rois, dtype=torch.float32),
            "changed": torch.tensor(receipt_changed, dtype=torch.float32),
            "corrupted": torch.tensor(receipt_corrupted, dtype=torch.float32),
        },
        "meta": metas,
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
) -> dict[str, Any]:
    """Launch real Windows 11 desktop suite + notepad.exe and capture real mss training/val splits."""
    import torch

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    with RealDesktopEnv(seed=train_seed_start, use_notepad=True) as env:
        with MSS() as sct:
            train_data = _capture_split(
                env,
                sct,
                seed_start=train_seed_start,
                total_frames=int(train_count),
                transition_pairs=int(transition_pairs_train),
            )
            val_data = _capture_split(
                env,
                sct,
                seed_start=val_seed_start,
                total_frames=int(val_count),
                transition_pairs=int(transition_pairs_val),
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
                    env.reset(**cfg)
                    dwm_flush(2)
                    bgr = np.asarray(sct.grab(monitor))[:, :, :3]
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
        help="Capture real Windows 11 mss dataset under artifacts/duplex/dataset",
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
