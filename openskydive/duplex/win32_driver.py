"""Real Windows 11 mss arena capture and safety-guarded Win32 SendInput driver."""

from __future__ import annotations

import asyncio
import ctypes
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from time import perf_counter as now
from typing import Any

import cv2
import numpy as np
from mss import MSS

from ..studio.capture import Frame
from . import (
    ARENA_H,
    ARENA_RECT,
    ARENA_W,
    HUMAN_TAKEOVER_MARGIN_PX,
    KILL_CORNER_PX,
    ActionCommand,
    StepOutcome,
)

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

# Win32 constants
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
INPUT_HARDWARE = 2

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

GA_ROOT = 2

VK_MAP: dict[str, int] = {
    "backspace": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "shift": 0x10,
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "menu": 0x12,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "insert": 0x2D,
    "delete": 0x2E,
    "del": 0x2E,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
}
EXTENDED_VKS = {0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E}

ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUT_UNION),
    ]


class SafetyViolationError(RuntimeError):
    """Raised when an OS input request violates arena bounds or PID allowlist."""


class HumanTakeoverError(RuntimeError):
    """Raised when the physical OS cursor moves outside the arena margin or hits kill corner."""


_DPI_MODE: str | None = None


def enable_dpi_awareness() -> str:
    """Enable Per-Monitor v2 DPI awareness so physical pixels match mss 1:1."""
    global _DPI_MODE
    if _DPI_MODE is not None:
        return _DPI_MODE
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            _DPI_MODE = "per_monitor_v2"
            return _DPI_MODE
    except Exception:
        pass
    try:
        shcore = ctypes.windll.shcore
        hr = shcore.SetProcessDpiAwareness(2)
        if hr in (0, -2147024891):  # S_OK or E_ACCESSDENIED (already set)
            _DPI_MODE = "per_monitor_v1"
            return _DPI_MODE
    except Exception:
        pass
    try:
        if user32.SetProcessDPIAware():
            _DPI_MODE = "system_dpi_aware"
            return _DPI_MODE
    except Exception:
        pass
    _DPI_MODE = "already_configured"
    return _DPI_MODE


enable_dpi_awareness()


def get_cursor_pos() -> tuple[int, int]:
    """Return physical OS cursor (sx, sy)."""
    pt = wintypes.POINT()
    if not user32.GetCursorPos(ctypes.byref(pt)):
        raise ctypes.WinError()
    return int(pt.x), int(pt.y)


def window_pids_at_point(sx: int, sy: int) -> tuple[int, int, int, int]:
    """Return (hwnd, root_hwnd, pid, root_pid) at physical screen point (sx, sy)."""
    pt = wintypes.POINT(int(sx), int(sy))
    hwnd = int(user32.WindowFromPoint(pt) or 0)
    if not hwnd:
        return 0, 0, 0, 0
    root_hwnd = int(user32.GetAncestor(wintypes.HWND(hwnd), GA_ROOT) or hwnd)
    pid = wintypes.DWORD(0)
    root_pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
    user32.GetWindowThreadProcessId(wintypes.HWND(root_hwnd), ctypes.byref(root_pid))
    return hwnd, root_hwnd, int(pid.value), int(root_pid.value)


def foreground_window_pid() -> tuple[int, int]:
    """Return (foreground_hwnd, foreground_pid)."""
    fg = int(user32.GetForegroundWindow() or 0)
    if not fg:
        return 0, 0
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(wintypes.HWND(fg), ctypes.byref(pid))
    return fg, int(pid.value)


def _screen_to_absolute(sx: int, sy: int) -> tuple[int, int]:
    """Convert primary-screen physical pixel coordinates to [0, 65535] SendInput space."""
    sw = max(2, int(user32.GetSystemMetrics(0)))
    sh = max(2, int(user32.GetSystemMetrics(1)))
    ax = int(round(sx * 65535.0 / (sw - 1)))
    ay = int(round(sy * 65535.0 / (sh - 1)))
    return max(0, min(65535, ax)), max(0, min(65535, ay))


def _resolve_vk(key: str) -> int:
    k = key.strip().lower()
    if k in VK_MAP:
        return VK_MAP[k]
    if len(k) == 1 and ("a" <= k <= "z" or "0" <= k <= "9"):
        return ord(k.upper())
    raise ValueError(f"Unsupported virtual key {key!r}")


def _send_inputs(items: list[INPUT]) -> int:
    if not items:
        return 0
    arr = (INPUT * len(items))(*items)
    sent = int(user32.SendInput(len(items), arr, ctypes.sizeof(INPUT)))
    if sent != len(items):
        raise RuntimeError(f"Win32 SendInput dispatched {sent}/{len(items)} events")
    return sent


class MssArenaFeed:
    """Dedicated high-FPS mss producer capturing ARENA_RECT into Frame(seq, start, end, rgb)."""

    def __init__(
        self,
        rect: tuple[int, int, int, int] = ARENA_RECT,
        fps: float = 60.0,
    ) -> None:
        self.left, self.top, self.width, self.height = (int(v) for v in rect)
        self.monitor = {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }
        self.fps = max(1.0, float(fps))
        self.interval = 1.0 / self.fps
        self.latest: Frame | None = None
        self.count = 0

        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._async_waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self._waiters_lock = threading.Lock()
        self._capture_ms: deque[float] = deque(maxlen=512)
        self._first_ts: float = 0.0
        self._last_ts: float = 0.0
        self._ondemand_lock = threading.Lock()

    def start(self) -> MssArenaFeed:
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._error = None
        ready = threading.Event()

        def _producer() -> None:
            winmm = getattr(ctypes.windll, "winmm", None)
            if winmm is not None:
                try:
                    winmm.timeBeginPeriod(1)
                except Exception:
                    winmm = None
            try:
                with MSS() as sct:
                    while not self._stop_event.is_set():
                        t0 = now()
                        raw = sct.grab(self.monitor)
                        rgb = cv2.cvtColor(np.asarray(raw), cv2.COLOR_BGRA2RGB)
                        rgb.setflags(write=False)
                        t1 = now()
                        with self._cond:
                            self.count += 1
                            frame = Frame(self.count, t0, t1, rgb)
                            self.latest = frame
                            self._capture_ms.append(frame.ms)
                            if self._first_ts == 0.0:
                                self._first_ts = t1
                            self._last_ts = t1
                            self._cond.notify_all()
                        ready.set()
                        self._notify_async_waiters()
                        delay = self.interval - (now() - t0)
                        if delay > 0.001:
                            self._stop_event.wait(delay)
            except BaseException as exc:
                with self._cond:
                    self._error = exc
                    self._cond.notify_all()
                ready.set()
                self._notify_async_waiters()
            finally:
                if winmm is not None:
                    try:
                        winmm.timeEndPeriod(1)
                    except Exception:
                        pass

        self._thread = threading.Thread(
            target=_producer, name="MssArenaFeed", daemon=True
        )
        self._thread.start()
        ready.wait(timeout=2.0)
        if self._error is not None:
            raise RuntimeError(f"MssArenaFeed failed to start: {self._error}") from self._error
        return self

    def stop(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        self._notify_async_waiters()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _notify_async_waiters(self) -> None:
        with self._waiters_lock:
            waiters = list(self._async_waiters)
        for loop, ev in waiters:
            try:
                loop.call_soon_threadsafe(ev.set)
            except RuntimeError:
                pass

    def __enter__(self) -> MssArenaFeed:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.stop()

    async def __aenter__(self) -> MssArenaFeed:
        await asyncio.to_thread(self.start)
        return self

    async def __aexit__(self, *_: Any) -> None:
        await asyncio.to_thread(self.stop)

    def grab_once(self) -> Frame:
        """Capture a single fresh frame synchronously (used by on-demand mode and corpus capture)."""
        with self._ondemand_lock:
            t0 = now()
            with MSS() as sct:
                raw = sct.grab(self.monitor)
                rgb = cv2.cvtColor(np.asarray(raw), cv2.COLOR_BGRA2RGB)
            rgb.setflags(write=False)
            t1 = now()
            with self._cond:
                self.count += 1
                frame = Frame(self.count, t0, t1, rgb)
                self.latest = frame
                self._capture_ms.append(frame.ms)
                self._cond.notify_all()
            self._notify_async_waiters()
            return frame

    async def acquire(self) -> np.ndarray:
        """Compatibility helper matching studio.capture.Latest.acquire() for serial_ondemand."""
        frame = await asyncio.to_thread(self.grab_once)
        return frame.rgb

    def get_sync(self, after: float = 0.0, seq: int = 0, timeout: float = 4.0) -> Frame:
        """Wait for a frame whose capture started >= after and seq > seq."""
        deadline = now() + float(timeout)
        with self._cond:
            while True:
                f = self.latest
                if f is not None and f.seq > seq and f.start >= after:
                    return f
                if self._error is not None:
                    raise RuntimeError("Capture worker failed") from self._error
                if self._stop_event.is_set():
                    raise EOFError("MssArenaFeed stopped")
                rem = deadline - now()
                if rem <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for mss frame after={after:.3f}, seq>{seq}"
                    )
                self._cond.wait(timeout=min(rem, 0.05))

    async def get(self, after: float = 0.0, seq: int = 0, timeout: float = 4.0) -> Frame:
        """Async causal wait: returns newest frame with frame.start >= after and frame.seq > seq."""
        f = self.latest
        if f is not None and f.seq > seq and f.start >= after:
            return f
        loop = asyncio.get_running_loop()
        ev = asyncio.Event()
        key = (loop, ev)
        with self._waiters_lock:
            self._async_waiters.add(key)
        try:
            async with asyncio.timeout(timeout):
                while True:
                    f = self.latest
                    if f is not None and f.seq > seq and f.start >= after:
                        return f
                    if self._error is not None:
                        raise RuntimeError("Capture worker failed") from self._error
                    if self._stop_event.is_set() and (
                        self._thread is None or not self._thread.is_alive()
                    ):
                        raise EOFError("MssArenaFeed stopped")
                    ev.clear()
                    f = self.latest
                    if f is not None and f.seq > seq and f.start >= after:
                        return f
                    await ev.wait()
        finally:
            with self._waiters_lock:
                self._async_waiters.discard(key)

    def stats(self) -> dict[str, Any]:
        samples = list(self._capture_ms)
        if not samples:
            return {"frames": 0, "p50_ms": 0.0, "p95_ms": 0.0, "fps": 0.0}
        p50, p95 = np.percentile(samples, [50, 95]).tolist()
        elapsed = max(1e-6, self._last_ts - self._first_ts)
        fps = (self.count - 1) / elapsed if self.count > 1 and self._first_ts > 0 else 0.0
        return {
            "frames": int(self.count),
            "p50_ms": round(float(p50), 3),
            "p95_ms": round(float(p95), 3),
            "fps": round(float(fps), 2),
        }


class Win32Driver:
    """Real Win32 SendInput driver with hard arena bounds, PID allowlist, and takeover kill-switch."""

    def __init__(
        self,
        allowed_pids: Iterable[int] | None = None,
        rect: tuple[int, int, int, int] = ARENA_RECT,
        enforce_allowlist: bool = True,
        enforce_human_takeover: bool = True,
        takeover_margin_px: int = HUMAN_TAKEOVER_MARGIN_PX,
        kill_corner_px: int = KILL_CORNER_PX,
    ) -> None:
        self.left, self.top, self.width, self.height = (int(v) for v in rect)
        self.right = self.left + self.width
        self.bottom = self.top + self.height
        self.enforce_allowlist = bool(enforce_allowlist)
        self.enforce_human_takeover = bool(enforce_human_takeover)
        self.takeover_margin_px = int(takeover_margin_px)
        self.kill_corner_px = int(kill_corner_px)

        self._lock = threading.RLock()
        self._allowed_pids: set[int] = (
            {int(p) for p in allowed_pids if int(p) > 0} if allowed_pids else set()
        )
        self._held_mouse_buttons: set[str] = set()
        self._held_vks: set[int] = set()
        self._cancel_epoch: int = 0
        self._tracking_cursor: bool = False
        self._last_cursor_screen: tuple[int, int] | None = None
        self.paused_by_user: bool = False
        self.in_flight_event = threading.Event()
        self.on_mid_action: Callable[[], None] | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Win32Writer")
        self._input_latencies_ms: deque[float] = deque(maxlen=512)

    @property
    def allowed_pids(self) -> set[int]:
        with self._lock:
            return set(self._allowed_pids)

    def set_allowed_pids(self, pids: Iterable[int]) -> None:
        with self._lock:
            self._allowed_pids = {int(p) for p in pids if int(p) > 0}

    def register_pid(self, pid: int) -> None:
        if int(pid) > 0:
            with self._lock:
                self._allowed_pids.add(int(pid))

    def unregister_pid(self, pid: int) -> None:
        with self._lock:
            self._allowed_pids.discard(int(pid))

    def held_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mouse_buttons": sorted(self._held_mouse_buttons),
                "modifier_vks": sorted(self._held_vks),
            }

    def arm_takeover_watch(self) -> None:
        """Explicitly arm cursor takeover monitoring prior to next step."""
        with self._lock:
            self._tracking_cursor = True

    def reset_takeover(self) -> None:
        """Clear paused_by_user flag and disarm cursor tracking for a new episode."""
        with self._lock:
            self.paused_by_user = False
            self._tracking_cursor = False
            self._last_cursor_screen = None

    def close(self) -> None:
        self.cancel_active()
        self._executor.shutdown(wait=False)

    # --- Safety Guardrails ---

    def validate_arena_xy(self, x: float, y: float) -> tuple[int, int]:
        """Validate arena-local (x, y) in [0, width) x [0, height) and return physical (sx, sy)."""
        fx, fy = float(x), float(y)
        if not (0.0 <= fx < float(self.width) and 0.0 <= fy < float(self.height)):
            raise SafetyViolationError(
                f"Arena coordinate ({fx:.1f}, {fy:.1f}) outside [0, {self.width}) x [0, {self.height})"
            )
        sx = int(round(self.left + fx))
        sy = int(round(self.top + fy))
        return self.validate_screen_xy(sx, sy)

    def validate_screen_xy(self, sx: float, sy: float) -> tuple[int, int]:
        """Validate physical screen (sx, sy) falls strictly inside ARENA_RECT."""
        ix, iy = int(round(float(sx))), int(round(float(sy)))
        if not (self.left <= ix < self.right and self.top <= iy < self.bottom):
            raise SafetyViolationError(
                f"Screen coordinate ({ix}, {iy}) outside ARENA_RECT "
                f"({self.left}, {self.top}, {self.width}, {self.height})"
            )
        return ix, iy

    def check_point_allowlist(self, sx: int, sy: int) -> int:
        """Ensure the OS window under physical (sx, sy) belongs to an allowlisted child PID."""
        if not self.enforce_allowlist:
            return 0
        allowed = self.allowed_pids
        if not allowed:
            raise SafetyViolationError(
                "Win32Driver PID allowlist is empty; refusing OS input injection"
            )
        hwnd, root_hwnd, pid, root_pid = window_pids_at_point(sx, sy)
        if pid in allowed:
            return pid
        if root_pid in allowed:
            return root_pid
        raise SafetyViolationError(
            f"Window at ({sx}, {sy}) hwnd={hwnd}/root={root_hwnd} has PID {pid}/{root_pid}, "
            f"not in allowlist {sorted(allowed)}"
        )

    def check_foreground_allowlist(self) -> int:
        """Ensure current foreground window belongs to an allowlisted child PID before keyboard input."""
        if not self.enforce_allowlist:
            return 0
        allowed = self.allowed_pids
        if not allowed:
            raise SafetyViolationError(
                "Win32Driver PID allowlist is empty; refusing keyboard injection"
            )
        fg_hwnd, fg_pid = foreground_window_pid()
        if fg_pid in allowed:
            return fg_pid
        raise SafetyViolationError(
            f"Foreground window hwnd={fg_hwnd} has PID {fg_pid}, not in allowlist {sorted(allowed)}"
        )

    def check_human_takeover(self) -> None:
        """Halt without fighting user cursor if physical mouse hits kill corner or exits arena margin."""
        if not self.enforce_human_takeover:
            return
        if self.paused_by_user:
            raise HumanTakeoverError("Driver is paused due to prior human mouse takeover")
        cx, cy = get_cursor_pos()
        if 0 <= cx <= self.kill_corner_px and 0 <= cy <= self.kill_corner_px:
            self.paused_by_user = True
            self.cancel_active()
            raise HumanTakeoverError(
                f"Kill-switch top-left screen corner triggered at ({cx}, {cy})"
            )
        if self._tracking_cursor:
            m = self.takeover_margin_px
            outside = (
                cx < self.left - m
                or cx >= self.right + m
                or cy < self.top - m
                or cy >= self.bottom + m
            )
            if outside:
                self.paused_by_user = True
                self.cancel_active()
                raise HumanTakeoverError(
                    f"Human mouse takeover detected: cursor at ({cx}, {cy}) exceeds "
                    f"ARENA_RECT by >{m}px"
                )

    def cancel_active(self) -> dict[str, Any]:
        """Thread-safe emergency stop: bump cancel epoch and release any held mouse buttons/keys."""
        t0 = now()
        with self._lock:
            self._cancel_epoch += 1
            epoch = self._cancel_epoch
            held_mouse = sorted(self._held_mouse_buttons)
            held_vks = sorted(self._held_vks)
            self._held_mouse_buttons.clear()
            self._held_vks.clear()

        release_inputs: list[INPUT] = []
        for btn in held_mouse:
            flag = {
                "left": MOUSEEVENTF_LEFTUP,
                "right": MOUSEEVENTF_RIGHTUP,
                "middle": MOUSEEVENTF_MIDDLEUP,
            }.get(btn, MOUSEEVENTF_LEFTUP)
            item = INPUT(type=INPUT_MOUSE)
            item.u.mi = MOUSEINPUT(0, 0, 0, flag, 0, 0)
            release_inputs.append(item)

        for vk in reversed(held_vks):
            flags = KEYEVENTF_KEYUP | (KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0)
            item = INPUT(type=INPUT_KEYBOARD)
            item.u.ki = KEYBDINPUT(vk, 0, flags, 0, 0)
            release_inputs.append(item)

        if release_inputs:
            _send_inputs(release_inputs)

        elapsed_ms = (now() - t0) * 1000.0
        return {
            "cancelled_epoch": epoch,
            "released_mouse": held_mouse,
            "released_vks": held_vks,
            "elapsed_ms": round(elapsed_ms, 3),
        }

    # --- Low-level Safe Win32 Primitives ---

    def _mouse_move_abs(self, sx: int, sy: int) -> None:
        ax, ay = _screen_to_absolute(sx, sy)
        item = INPUT(type=INPUT_MOUSE)
        item.u.mi = MOUSEINPUT(ax, ay, 0, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, 0, 0)
        _send_inputs([item])
        with self._lock:
            self._tracking_cursor = True
            self._last_cursor_screen = (sx, sy)

    def _click_at_screen(self, sx: int, sy: int, double: bool = False) -> None:
        self.check_human_takeover()
        sx, sy = self.validate_screen_xy(sx, sy)
        self.check_point_allowlist(sx, sy)
        t0 = now()
        ax, ay = _screen_to_absolute(sx, sy)

        def _tap() -> list[INPUT]:
            move = INPUT(type=INPUT_MOUSE)
            move.u.mi = MOUSEINPUT(ax, ay, 0, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, 0, 0)
            down = INPUT(type=INPUT_MOUSE)
            down.u.mi = MOUSEINPUT(
                ax, ay, 0, MOUSEEVENTF_LEFTDOWN | MOUSEEVENTF_ABSOLUTE, 0, 0
            )
            up = INPUT(type=INPUT_MOUSE)
            up.u.mi = MOUSEINPUT(
                ax, ay, 0, MOUSEEVENTF_LEFTUP | MOUSEEVENTF_ABSOLUTE, 0, 0
            )
            return [move, down, up]

        _send_inputs(_tap())
        with self._lock:
            self._tracking_cursor = True
            self._last_cursor_screen = (sx, sy)
        if double:
            time.sleep(0.035)
            self.check_human_takeover()
            self.check_point_allowlist(sx, sy)
            _send_inputs(_tap())
        self._input_latencies_ms.append((now() - t0) * 1000.0)

    def click(self, x: float, y: float) -> tuple[int, int]:
        """Click arena-local (x, y) in [0, 960) x [0, 600)."""
        sx, sy = self.validate_arena_xy(x, y)
        self._click_at_screen(sx, sy, double=False)
        return sx, sy

    def double_click(self, x: float, y: float) -> tuple[int, int]:
        """Double-click arena-local (x, y) in [0, 960) x [0, 600)."""
        sx, sy = self.validate_arena_xy(x, y)
        self._click_at_screen(sx, sy, double=True)
        return sx, sy

    def click_screen(self, sx: float, sy: float) -> tuple[int, int]:
        """Click physical screen (sx, sy); rejected if outside ARENA_RECT."""
        ix, iy = self.validate_screen_xy(sx, sy)
        self._click_at_screen(ix, iy, double=False)
        return ix, iy

    def drag(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        steps: int = 12,
        step_delay: float = 0.007,
        valid: Callable[[], bool] | None = None,
    ) -> bool:
        """Drag smoothly between arena-local points; safely releases button on preemption/takeover."""
        self.check_human_takeover()
        sx1, sy1 = self.validate_arena_xy(x1, y1)
        sx2, sy2 = self.validate_arena_xy(x2, y2)
        self.check_point_allowlist(sx1, sy1)
        self.check_point_allowlist(sx2, sy2)

        with self._lock:
            epoch = self._cancel_epoch
        if valid is not None and not valid():
            return False

        t0 = now()
        self._mouse_move_abs(sx1, sy1)
        ax1, ay1 = _screen_to_absolute(sx1, sy1)
        with self._lock:
            if self._cancel_epoch != epoch:
                return False
            self._held_mouse_buttons.add("left")
            down = INPUT(type=INPUT_MOUSE)
            down.u.mi = MOUSEINPUT(
                ax1, ay1, 0, MOUSEEVENTF_LEFTDOWN | MOUSEEVENTF_ABSOLUTE, 0, 0
            )
            _send_inputs([down])

        self.in_flight_event.set()
        n_steps = max(2, int(steps))
        completed = False
        try:
            for i in range(1, n_steps + 1):
                if valid is not None and not valid():
                    self.cancel_active()
                    return False
                with self._lock:
                    if self._cancel_epoch != epoch:
                        return False
                self.check_human_takeover()
                alpha = i / n_steps
                cx = int(round(sx1 + alpha * (sx2 - sx1)))
                cy = int(round(sy1 + alpha * (sy2 - sy1)))
                self.validate_screen_xy(cx, cy)
                self._mouse_move_abs(cx, cy)
                if i == 1 and self.on_mid_action is not None:
                    self.on_mid_action()
                if step_delay > 0 and i < n_steps:
                    time.sleep(step_delay)
            completed = True
            return True
        finally:
            self.in_flight_event.clear()
            with self._lock:
                still_held = "left" in self._held_mouse_buttons
                if still_held:
                    self._held_mouse_buttons.discard("left")
                    up = INPUT(type=INPUT_MOUSE)
                    up.u.mi = MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTUP, 0, 0)
                    _send_inputs([up])
            if completed:
                self._input_latencies_ms.append((now() - t0) * 1000.0)

    def type_text(
        self,
        text: str,
        xy: tuple[float, float] | None = None,
        select_all_first: bool = False,
        char_delay: float = 0.003,
        valid: Callable[[], bool] | None = None,
    ) -> bool:
        """UTF-16 surrogate-safe KEYEVENTF_UNICODE typing without touching user clipboard or IME."""
        self.check_human_takeover()
        if xy is not None:
            self.click(xy[0], xy[1])
            time.sleep(0.025)
        self.check_foreground_allowlist()

        with self._lock:
            epoch = self._cancel_epoch
        if valid is not None and not valid():
            return False

        if select_all_first:
            self.hotkey("ctrl", "a")
            time.sleep(0.015)
            self.hotkey("delete")
            time.sleep(0.015)

        t0 = now()
        self.in_flight_event.set()
        try:
            for idx, ch in enumerate(text):
                if valid is not None and not valid():
                    return False
                with self._lock:
                    if self._cancel_epoch != epoch:
                        return False
                self.check_human_takeover()
                self.check_foreground_allowlist()

                if ch == "\r":
                    continue
                if ch == "\n":
                    self.hotkey("enter")
                else:
                    # Encode character as 1 or 2 UTF-16LE code units (keeps surrogate pairs atomic).
                    raw = ch.encode("utf-16-le")
                    units = [
                        int.from_bytes(raw[j : j + 2], "little")
                        for j in range(0, len(raw), 2)
                    ]
                    events: list[INPUT] = []
                    for u in units:
                        kd = INPUT(type=INPUT_KEYBOARD)
                        kd.u.ki = KEYBDINPUT(0, u, KEYEVENTF_UNICODE, 0, 0)
                        ku = INPUT(type=INPUT_KEYBOARD)
                        ku.u.ki = KEYBDINPUT(
                            0, u, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, 0, 0
                        )
                        events.extend((kd, ku))
                    _send_inputs(events)

                if idx == 0 and self.on_mid_action is not None:
                    self.on_mid_action()
                if char_delay > 0 and idx + 1 < len(text):
                    time.sleep(char_delay)
            self._input_latencies_ms.append((now() - t0) * 1000.0)
            return True
        finally:
            self.in_flight_event.clear()

    def hotkey(self, *keys: str) -> None:
        """Press and release a virtual key combination safely, tracking held modifiers."""
        if not keys:
            return
        self.check_human_takeover()
        self.check_foreground_allowlist()
        vks = [_resolve_vk(k) for k in keys]
        t0 = now()
        try:
            for vk in vks:
                flags = KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0
                with self._lock:
                    self._held_vks.add(vk)
                    item = INPUT(type=INPUT_KEYBOARD)
                    item.u.ki = KEYBDINPUT(vk, 0, flags, 0, 0)
                    _send_inputs([item])
            for vk in reversed(vks):
                flags = KEYEVENTF_KEYUP | (
                    KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0
                )
                with self._lock:
                    if vk in self._held_vks:
                        self._held_vks.discard(vk)
                        item = INPUT(type=INPUT_KEYBOARD)
                        item.u.ki = KEYBDINPUT(vk, 0, flags, 0, 0)
                        _send_inputs([item])
        finally:
            # Guarantee zero stuck modifiers even if an exception occurred mid-chord.
            with self._lock:
                leftover = [vk for vk in vks if vk in self._held_vks]
                for vk in reversed(leftover):
                    self._held_vks.discard(vk)
                    flags = KEYEVENTF_KEYUP | (
                        KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0
                    )
                    item = INPUT(type=INPUT_KEYBOARD)
                    item.u.ki = KEYBDINPUT(vk, 0, flags, 0, 0)
                    _send_inputs([item])
        self._input_latencies_ms.append((now() - t0) * 1000.0)

    # --- High-level ActionCommand Executor ---

    def execute(
        self,
        cmd: ActionCommand,
        valid: Callable[[], bool] | None = None,
        preview_sync: Callable[[], None] | None = None,
    ) -> StepOutcome:
        """Execute one ActionCommand synchronously with full safety checks and StepOutcome timing."""
        started = now()
        if valid is not None and not valid():
            return StepOutcome(
                command=cmd,
                dispatched=False,
                started_at=started,
                sent_at=now(),
                interrupted=True,
            )
        try:
            kind = cmd.kind
            if kind in ("click", "flip_page"):
                if cmd.xy is None:
                    raise ValueError(f"{kind} requires cmd.xy")
                self.click(cmd.xy[0], cmd.xy[1])
            elif kind == "double_click":
                if cmd.xy is None:
                    raise ValueError("double_click requires cmd.xy")
                self.double_click(cmd.xy[0], cmd.xy[1])
            elif kind == "cancel_modal":
                if cmd.xy is not None:
                    self.click(cmd.xy[0], cmd.xy[1])
                else:
                    self.hotkey("escape")
            elif kind == "drag":
                if cmd.xy is None or cmd.end_xy is None:
                    raise ValueError("drag requires both cmd.xy and cmd.end_xy")
                steps = int(cmd.meta.get("steps", 12))
                step_delay = float(cmd.meta.get("step_delay", 0.007))
                ok = self.drag(
                    cmd.xy[0],
                    cmd.xy[1],
                    cmd.end_xy[0],
                    cmd.end_xy[1],
                    steps=steps,
                    step_delay=step_delay,
                    valid=valid,
                )
                if not ok:
                    return StepOutcome(
                        command=cmd,
                        dispatched=False,
                        started_at=started,
                        sent_at=now(),
                        interrupted=True,
                    )
            elif kind == "type":
                payload = cmd.text or ""
                select_all = bool(cmd.meta.get("select_all", True))
                char_delay = float(cmd.meta.get("char_delay", 0.003))
                ok = self.type_text(
                    payload,
                    xy=cmd.xy,
                    select_all_first=select_all,
                    char_delay=char_delay,
                    valid=valid,
                )
                if not ok:
                    return StepOutcome(
                        command=cmd,
                        dispatched=False,
                        started_at=started,
                        sent_at=now(),
                        interrupted=True,
                    )
                if preview_sync is not None:
                    preview_sync()
                if valid is not None and not valid():
                    return StepOutcome(
                        command=cmd,
                        dispatched=False,
                        started_at=started,
                        sent_at=now(),
                        interrupted=True,
                    )
                commit_keys = cmd.keys or tuple(cmd.meta.get("commit_keys", ()))
                if commit_keys:
                    self.hotkey(*commit_keys)
            elif kind == "hotkey":
                if not cmd.keys:
                    raise ValueError("hotkey requires cmd.keys")
                if cmd.xy is not None:
                    self.click(cmd.xy[0], cmd.xy[1])
                    time.sleep(0.02)
                self.hotkey(*cmd.keys)
            else:
                raise ValueError(f"Unsupported ActionCommand.kind: {kind!r}")

            return StepOutcome(
                command=cmd,
                dispatched=True,
                started_at=started,
                sent_at=now(),
            )
        except HumanTakeoverError as exc:
            return StepOutcome(
                command=cmd,
                dispatched=False,
                started_at=started,
                sent_at=now(),
                interrupted=True,
                paused_by_user=True,
                error=str(exc),
            )
        except SafetyViolationError as exc:
            return StepOutcome(
                command=cmd,
                dispatched=False,
                started_at=started,
                sent_at=now(),
                safety_blocked=True,
                error=str(exc),
            )

    async def dispatch(
        self,
        cmd: ActionCommand,
        valid: Callable[[], bool] | None = None,
        preview: Callable[[], Awaitable[None]] | None = None,
    ) -> StepOutcome:
        """Async single-writer dispatch supporting optional draft preview before commit hotkey."""
        loop = asyncio.get_running_loop()

        def _preview_bridge() -> None:
            if preview is None:
                return
            fut = asyncio.run_coroutine_threadsafe(preview(), loop)
            fut.result(timeout=2.0)

        return await loop.run_in_executor(
            self._executor,
            self.execute,
            cmd,
            valid,
            _preview_bridge if preview is not None else None,
        )

    def stats(self) -> dict[str, Any]:
        samples = list(self._input_latencies_ms)
        if not samples:
            return {"actions": 0, "p50_ms": 0.0, "p95_ms": 0.0}
        p50, p95 = np.percentile(samples, [50, 95]).tolist()
        return {
            "actions": len(samples),
            "p50_ms": round(float(p50), 3),
            "p95_ms": round(float(p95), 3),
        }


__all__ = [
    "HumanTakeoverError",
    "MssArenaFeed",
    "SafetyViolationError",
    "Win32Driver",
    "enable_dpi_awareness",
    "foreground_window_pid",
    "get_cursor_pos",
    "window_pids_at_point",
]
