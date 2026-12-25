"""Owned Windows workbench surface capture and guarded Win32 SendInput driver."""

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
from .native_guard import OwnedDesktopGuard, SafetyViolationError, CaptureChanged, external_held_input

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


class _InterruptedInput(RuntimeError):
    """An obsolete command must not emit further inputs."""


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
    left = int(user32.GetSystemMetrics(76))
    top = int(user32.GetSystemMetrics(77))
    sw = max(2, int(user32.GetSystemMetrics(78)))
    sh = max(2, int(user32.GetSystemMetrics(79)))
    ax = int(round((sx-left) * 65535.0 / (sw - 1)))
    ay = int(round((sy-top) * 65535.0 / (sh - 1)))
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
        raise SafetyViolationError(f"Win32 SendInput accepted {sent}/{len(items)} events")
    return sent


class MssArenaFeed:
    """Owned-window native capture producer; no desktop screenshot fallback."""

    def __init__(
        self,
        rect: tuple[int, int, int, int] = ARENA_RECT,
        fps: float = 60.0,
        continuous: bool = True,
        guard: OwnedDesktopGuard | None = None,
    ) -> None:
        self.left, self.top, self.width, self.height = (int(v) for v in rect)
        self.monitor = {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }
        self.continuous = bool(continuous)
        self._guard = guard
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

    def bind_guard(self, guard: OwnedDesktopGuard) -> None:
        if guard.bounds != (self.left, self.top, self.left+self.width, self.top+self.height):
            raise SafetyViolationError("Capture arena differs from registered workbench")
        if self._thread is not None:
            raise SafetyViolationError("Cannot rebind an active capture feed")
        self._guard = guard

    def _capture(self) -> np.ndarray:
        if self._guard is None:
            raise SafetyViolationError("No owned HWND capture guard bound; desktop capture forbidden")
        if self._error is not None:
            raise SafetyViolationError("Capture feed is latched after a prior guard failure")
        try:
            return self._guard.capture()
        except CaptureChanged:
            raise
        except BaseException as exc:
            self._guard.trip("Native capture failed ownership or rendering validation")
            with self._cond:
                self.latest = None
                self._error = exc
                self._cond.notify_all()
            self._notify_async_waiters()
            raise

    def _capture_bounded(self, timeout: float = 2.0) -> np.ndarray:
        """Passive fresh captures must not hang the caller in PrintWindow."""
        result: list[np.ndarray] = []
        errors: list[BaseException] = []
        completed = threading.Event()

        def run() -> None:
            try:
                result.append(self._capture())
            except BaseException as exc:
                errors.append(exc)
            finally:
                completed.set()

        threading.Thread(target=run, daemon=True, name="OwnedWindowCapture").start()
        if not completed.wait(timeout):
            if self._guard is not None:
                self._guard.trip("Owned window capture deadline exceeded")
            with self._cond:
                self.latest = None
                self._error = SafetyViolationError("Owned native capture deadline exceeded")
                self._cond.notify_all()
            self._notify_async_waiters()
            raise self._error
        if errors:
            raise errors[0]
        return result[0]

    def start(self) -> MssArenaFeed:
        if self._guard is None:
            raise SafetyViolationError("No owned HWND capture guard bound")
        if not self.continuous:
            self._stop_event.clear()
            self._error = None
            self.grab_once()
            return self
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
                while not self._stop_event.is_set():
                    t0 = now()
                    try:
                        rgb = self._capture()
                    except CaptureChanged:
                        self._stop_event.wait(0.005)
                        continue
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
                    self.latest = None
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
        if not ready.wait(timeout=2.0):
            self._guard.trip("Initial continuous native capture deadline exceeded")
            self.stop()
            raise SafetyViolationError("Owned capture did not become ready in time")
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
            for attempt in range(3):
                try:
                    rgb = self._capture_bounded()
                    break
                except CaptureChanged:
                    if attempt == 2:
                        raise
                    time.sleep(.005)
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
        if not self.continuous:
            if after > now():
                await asyncio.sleep(after-now())
            return await asyncio.to_thread(self.grab_once)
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
        except TimeoutError:
            if self._guard is not None:
                self._guard.trip("Causal native capture deadline exceeded")
            self._stop_event.set()
            raise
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
    """Win32 SendInput driver with exact window ownership, epoch gate and takeover kill-switch."""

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
        self._held_unicode: set[int] = set()
        self._guard: OwnedDesktopGuard | None = None
        self._command_lock = threading.Lock()
        self._active_events: list[dict[str, Any]] | None = None
        self._notified_input = False
        self._last_release_at = 0.0
        self.on_input_sent: Callable[[dict[str, Any]], None] | None = None
        self._cancel_epoch: int = 0
        self._tracking_cursor: bool = False
        self._last_cursor_screen: tuple[int, int] | None = None
        self.paused_by_user: bool = False
        self._simulated_takeover = False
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
                "unicode_units": sorted(self._held_unicode),
            }

    def arm_takeover_watch(self) -> None:
        """Explicitly arm cursor takeover monitoring prior to next step."""
        with self._lock:
            self._tracking_cursor = True

    def reset_takeover(self) -> None:
        """Clear paused_by_user flag and disarm cursor tracking for a new episode."""
        with self._lock:
            if self._guard is not None:
                self._guard.require_live_session()
            self.paused_by_user = False
            self._simulated_takeover = False
            self._tracking_cursor = False
            self._last_cursor_screen = None

    def close(self) -> None:
        try:
            self.cancel_active()
        finally:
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

    # --- Exact test-window safety boundary ---

    def bind_guard(self, guard: OwnedDesktopGuard) -> None:
        if getattr(guard, "targeted_only", False):
            raise SafetyViolationError("Global SendInput cannot bind a targeted-only guard")
        if guard.bounds != (self.left, self.top, self.right, self.bottom):
            raise SafetyViolationError("Driver arena differs from registered workbench")
        with self._lock:
            self._guard = guard

    def _owned(self) -> OwnedDesktopGuard:
        if self._guard is None:
            raise SafetyViolationError("No exact owner HWND guard bound; PID-only injection is forbidden")
        return self._guard

    def check_point_allowlist(self, sx: int, sy: int) -> int:
        return self._owned().point(*self.validate_screen_xy(sx, sy))

    def check_foreground_allowlist(self) -> int:
        return self._owned().foreground()

    def simulate_takeover(self) -> None:
        """Benchmark-only cancellation signal; does not move the physical cursor."""
        with self._lock:
            self._simulated_takeover = True
            self.paused_by_user = True
            self.cancel_active()

    def _trip_user(self, reason: str) -> None:
        self.paused_by_user = True
        self._simulated_takeover = False
        if self._guard is not None:
            self._guard.trip(reason)
        self.cancel_active()
        raise HumanTakeoverError(reason)

    def check_human_takeover(self) -> None:
        if self.paused_by_user:
            raise HumanTakeoverError("Driver is paused due to human takeover or simulated stop")
        # This boundary cannot be disabled for native input even if a caller
        # supplied a legacy enforce_human_takeover=False flag.
        cx, cy = get_cursor_pos()
        m = self.takeover_margin_px
        corner = 0 <= cx <= self.kill_corner_px and 0 <= cy <= self.kill_corner_px
        outside = self._tracking_cursor and (
            cx < self.left - m or cx >= self.right + m
            or cy < self.top - m or cy >= self.bottom + m
        )
        moved = self._last_cursor_screen is not None and (
            max(abs(cx-self._last_cursor_screen[0]), abs(cy-self._last_cursor_screen[1])) > 2
        )
        if corner or outside or moved:
            self._trip_user("Human cursor movement / kill-corner takeover; native session stopped")
        if self._external_input_present():
            self._trip_user("External held mouse button or modifier; native session stopped")

    def _external_input_present(self) -> bool:
        if not external_held_input(self._held_vks, self._held_mouse_buttons):
            return False
        deadline = self._last_release_at + .030
        while now() < deadline:
            time.sleep(.001)
            if not external_held_input(self._held_vks, self._held_mouse_buttons):
                return False
        return True

    def _record(self, kind: str, count: int, cleanup: bool = False,
                issued_at: float | None = None) -> None:
        at = now()
        event = {"at": at, "issued_at": at if issued_at is None else issued_at,
                 "type": kind, "count": count, "cleanup": cleanup}
        if self._active_events is not None:
            self._active_events.append(event)
        if not cleanup and kind != "mouse_move" and not self._notified_input:
            self._notified_input = True
            cb = self.on_input_sent
            if cb is not None:
                cb(event.copy())

    def _emit(
        self, item: INPUT, kind: str, epoch: int,
        valid: Callable[[], bool] | None,
        point: tuple[int, int] | None = None,
        target: int | None = None,
        require_target_fg: bool = False,
        cursor_match: bool = False,
    ) -> None:
        """Revalidate every subevent, then serialize one SendInput with cancellation."""
        with self._lock:
            if epoch != self._cancel_epoch or (valid is not None and not valid()):
                raise _InterruptedInput("Action invalidated before input")
            self.check_human_takeover()
            guard = self._owned()
            # Includes overlay/backdrop check, not merely the target point.
            guard.scene()
            guard.foreground(target if require_target_fg else None)
            if point is not None:
                guard.point(*point, expected=target)
                if cursor_match:
                    actual = get_cursor_pos()
                    if max(abs(actual[0] - point[0]), abs(actual[1] - point[1])) > 2:
                        self._trip_user("Cursor changed after guarded move")
                    guard.point(*actual, expected=target)
            # Final epoch/focus check directly before injection; no coordinate or
            # foreign focus changes are attempted by this path.
            if epoch != self._cancel_epoch or (valid is not None and not valid()):
                raise _InterruptedInput("Action invalidated at final input gate")
            guard.foreground(target if require_target_fg else None)
            if point is not None:
                guard.point(*point, expected=target)
                if cursor_match:
                    actual = get_cursor_pos()
                    if max(abs(actual[0] - point[0]), abs(actual[1] - point[1])) > 2:
                        self._trip_user("Cursor changed at final gate")
                    guard.point(*actual, expected=target)
            if item.type == INPUT_KEYBOARD:
                if target is None:
                    raise SafetyViolationError("Keyboard target is not fixed")
                guard.keyboard(target)
            if self._external_input_present():
                self._trip_user("External held input appeared at final gate")
            # The bounded release wait above may have yielded: repeat final focus,
            # exact target, and cancellation checks immediately before SendInput.
            if epoch != self._cancel_epoch or (valid is not None and not valid()):
                raise _InterruptedInput("Action invalidated at input release wait")
            guard.foreground(target if require_target_fg else None)
            if item.type == INPUT_KEYBOARD:
                guard.keyboard(target)
            if point is not None:
                guard.point(*point, expected=target)
                if cursor_match:
                    actual = get_cursor_pos()
                    if max(abs(actual[0]-point[0]), abs(actual[1]-point[1])) > 2:
                        self._trip_user("Cursor changed during final gate")
                    guard.point(*actual, expected=target)
            if epoch != self._cancel_epoch or (valid is not None and not valid()):
                raise _InterruptedInput("Action invalidated at immediate SendInput boundary")
            # Retire only the manual handoff's first-input witness immediately
            # before the first OS injection, after every ordinary guard check.
            first_begin = guard.begin_physical_input() if hasattr(guard, "begin_physical_input") else False
            if epoch != self._cancel_epoch or (valid is not None and not valid()):
                if hasattr(guard, "cancel_unissued_physical_begin"):
                    guard.cancel_unissued_physical_begin(first_begin)
                raise _InterruptedInput("Action invalidated at physical send boundary")
            issued_at = now()
            try:
                count = _send_inputs([item])
            except SafetyViolationError:
                if hasattr(guard, "trip"):
                    guard.trip("Physical SendInput acceptance failed")
                raise
            # Update held-state before notifying an observer (which can preempt).
            if kind == "mouse_down":
                self._held_mouse_buttons.add("left")
            elif kind == "mouse_up":
                self._held_mouse_buttons.discard("left")
                self._last_release_at = now()
            elif kind in ("key_down", "key_up"):
                if kind.endswith("down"):
                    self._held_vks.add(int(item.u.ki.wVk))
                else:
                    self._held_vks.discard(int(item.u.ki.wVk))
                    self._last_release_at = now()
            elif kind in ("unicode_down", "unicode_up"):
                if kind.endswith("down"):
                    self._held_unicode.add(int(item.u.ki.wScan))
                else:
                    self._held_unicode.discard(int(item.u.ki.wScan))
                    self._last_release_at = now()
            self._record(kind, count, issued_at=issued_at)

    @staticmethod
    def _mouse_item(flags: int, point: tuple[int, int] | None = None) -> INPUT:
        ax, ay = _screen_to_absolute(*point) if point is not None else (0, 0)
        item = INPUT(type=INPUT_MOUSE)
        if point is not None:
            flags |= MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
        item.u.mi = MOUSEINPUT(ax, ay, 0, flags, 0, 0)
        return item

    @staticmethod
    def _key_item(vk: int, up: bool = False, unicode: bool = False) -> INPUT:
        flags = KEYEVENTF_KEYUP if up else 0
        if unicode:
            flags |= KEYEVENTF_UNICODE
        elif vk in EXTENDED_VKS:
            flags |= KEYEVENTF_EXTENDEDKEY
        item = INPUT(type=INPUT_KEYBOARD)
        item.u.ki = KEYBDINPUT(0 if unicode else vk, vk if unicode else 0, flags, 0, 0)
        return item

    def _release_held(self) -> tuple[list[str], list[int]]:
        """Release only our accepted held inputs, never new down/move/typing.

        On focus loss ordinary input is blocked. Emergency key/button-up is the
        only exception, to avoid leaving global modifiers/drag state stuck.
        """
        held_mouse = sorted(self._held_mouse_buttons)
        held_vks = sorted(self._held_vks)
        for btn in held_mouse:
            flag = {"left": MOUSEEVENTF_LEFTUP, "right": MOUSEEVENTF_RIGHTUP,
                    "middle": MOUSEEVENTF_MIDDLEUP}[btn]
            self._record("cleanup_mouse_up", _send_inputs([self._mouse_item(flag)]), True)
            self._held_mouse_buttons.discard(btn)
            self._last_release_at = now()
        for vk in reversed(held_vks):
            self._record("cleanup_key_up", _send_inputs([self._key_item(vk, up=True)]), True)
            self._held_vks.discard(vk)
            self._last_release_at = now()
        for unit in list(self._held_unicode):
            self._record("cleanup_unicode_up", _send_inputs([self._key_item(unit, up=True, unicode=True)]), True)
            self._held_unicode.discard(unit)
            self._last_release_at = now()
        return held_mouse, held_vks

    def cancel_active(self) -> dict[str, Any]:
        t0 = now()
        with self._lock:
            self._cancel_epoch += 1
            epoch = self._cancel_epoch
            held_mouse, held_vks = self._release_held()
        return {"cancelled_epoch": epoch, "released_mouse": held_mouse,
                "released_vks": held_vks, "elapsed_ms": round((now() - t0) * 1000.0, 3)}

    def _mouse_move_abs(self, sx: int, sy: int, epoch: int,
                        valid: Callable[[], bool] | None, target: int,
                        require_target_fg: bool = False) -> None:
        point = self.validate_screen_xy(sx, sy)
        previous = get_cursor_pos()
        self._emit(self._mouse_item(MOUSEEVENTF_MOVE, point), "mouse_move",
                   epoch, valid, point, target, require_target_fg)
        until = now() + .040
        while True:
            actual = get_cursor_pos()
            if max(abs(actual[0]-point[0]), abs(actual[1]-point[1])) <= 2:
                break
            if (max(abs(actual[0]-previous[0]), abs(actual[1]-previous[1])) > 2
                    or now() > until):
                self._trip_user("Cursor did not arrive at the owned target")
            time.sleep(.001)
        with self._lock:
            self._tracking_cursor = True
            self._last_cursor_screen = actual

    def _mouse_down(self, point: tuple[int, int], epoch: int,
                    valid: Callable[[], bool] | None, target: int) -> None:
        with self._lock:
            self._emit(self._mouse_item(MOUSEEVENTF_LEFTDOWN), "mouse_down", epoch,
                       valid, point, target, cursor_match=True)

    def _mouse_up(self, point: tuple[int, int], epoch: int,
                  valid: Callable[[], bool] | None, target: int,
                  require_target_fg: bool = False) -> None:
        with self._lock:
            self._emit(self._mouse_item(MOUSEEVENTF_LEFTUP), "mouse_up", epoch,
                       valid, point, target, require_target_fg, cursor_match=True)

    def _click_at_screen(self, sx: int, sy: int, double: bool = False, *,
                         epoch: int | None = None, valid: Callable[[], bool] | None = None) -> None:
        t0 = now()
        epoch = self._cancel_epoch if epoch is None else epoch
        point = self.validate_screen_xy(sx, sy)
        target = self.check_point_allowlist(*point)
        try:
            for tap in range(2 if double else 1):
                if tap:
                    time.sleep(0.035)
                self._mouse_move_abs(*point, epoch, valid, target)
                self._mouse_down(point, epoch, valid, target)
                self._mouse_up(point, epoch, valid, target)
        finally:
            with self._lock:
                self._release_held()
        self._input_latencies_ms.append((now() - t0) * 1000.0)

    def click(self, x: float, y: float, *, epoch: int | None = None,
              valid: Callable[[], bool] | None = None) -> tuple[int, int]:
        sx, sy = self.validate_arena_xy(x, y)
        self._click_at_screen(sx, sy, epoch=epoch, valid=valid)
        return sx, sy

    def double_click(self, x: float, y: float, *, epoch: int | None = None,
                     valid: Callable[[], bool] | None = None) -> tuple[int, int]:
        sx, sy = self.validate_arena_xy(x, y)
        self._click_at_screen(sx, sy, True, epoch=epoch, valid=valid)
        return sx, sy

    def click_screen(self, sx: float, sy: float, *, epoch: int | None = None,
                     valid: Callable[[], bool] | None = None) -> tuple[int, int]:
        point = self.validate_screen_xy(sx, sy)
        self._click_at_screen(*point, epoch=epoch, valid=valid)
        return point

    def drag(self, x1: float, y1: float, x2: float, y2: float, steps: int = 12,
             step_delay: float = 0.007, valid: Callable[[], bool] | None = None,
             *, epoch: int | None = None) -> bool:
        epoch = self._cancel_epoch if epoch is None else epoch
        start = self.validate_arena_xy(x1, y1)
        end = self.validate_arena_xy(x2, y2)
        target = self.check_point_allowlist(*start)
        n = min(256, max(2, int(steps)))
        points = [tuple(round(start[j] + (end[j] - start[j]) * i / n) for j in range(2))
                  for i in range(1, n + 1)]
        # Preflight every segment point as well as checking each at dispatch.
        for p in points:
            self._owned().point(*p, expected=target)
        t0 = now()
        self.in_flight_event.set()
        try:
            self._mouse_move_abs(*start, epoch, valid, target)
            self._mouse_down(start, epoch, valid, target)
            # Drag is confined to one exact foreground root.
            for i, p in enumerate(points):
                self._mouse_move_abs(*p, epoch, valid, target, require_target_fg=True)
                if i == 0 and self.on_mid_action is not None:
                    self.on_mid_action()
                if step_delay > 0 and i + 1 < len(points):
                    time.sleep(min(0.05, step_delay))
            self._mouse_up(end, epoch, valid, target, True)
            self._input_latencies_ms.append((now() - t0) * 1000.0)
            return True
        finally:
            self.in_flight_event.clear()
            with self._lock:
                self._release_held()

    def _key_pair(self, vk: int, epoch: int, valid: Callable[[], bool] | None,
                  target: int, unicode: bool = False) -> None:
        label = "unicode" if unicode else "key"
        with self._lock:
            self._emit(self._key_item(vk, unicode=unicode), f"{label}_down", epoch,
                       valid, target=target, require_target_fg=True)
        with self._lock:
            self._emit(self._key_item(vk, up=True, unicode=unicode), f"{label}_up", epoch,
                       valid, target=target, require_target_fg=True)

    def type_text(self, text: str, xy: tuple[float, float] | None = None,
                  select_all_first: bool = False, char_delay: float = 0.003,
                  valid: Callable[[], bool] | None = None, *, epoch: int | None = None) -> bool:
        epoch = self._cancel_epoch if epoch is None else epoch
        if xy is not None:
            target = self.check_point_allowlist(*self.validate_arena_xy(*xy))
            self.click(*xy, epoch=epoch, valid=valid)
            time.sleep(0.025)
            self._owned().foreground(target)
        else:
            target = self.check_foreground_allowlist()
        t0 = now()
        self.in_flight_event.set()
        try:
            if select_all_first:
                self.hotkey("ctrl", "a", epoch=epoch, valid=valid, target=target)
                self.hotkey("delete", epoch=epoch, valid=valid, target=target)
            for idx, ch in enumerate(text):
                if ch == "\r":
                    continue
                if ch == "\n":
                    self.hotkey("enter", epoch=epoch, valid=valid, target=target)
                else:
                    raw = ch.encode("utf-16-le")
                    for i in range(0, len(raw), 2):
                        self._key_pair(int.from_bytes(raw[i:i+2], "little"), epoch, valid, target, True)
                if idx == 0 and self.on_mid_action is not None:
                    self.on_mid_action()
                if char_delay > 0 and idx + 1 < len(text):
                    time.sleep(min(0.05, char_delay))
            self._input_latencies_ms.append((now() - t0) * 1000.0)
            return True
        finally:
            self.in_flight_event.clear()
            with self._lock:
                self._release_held()

    def hotkey(self, *keys: str, epoch: int | None = None,
               valid: Callable[[], bool] | None = None, target: int | None = None) -> None:
        # The benchmark does not need system-level shortcuts or Alt/Win/F keys.
        vks = [_resolve_vk(k) for k in keys]
        allowed = {(0x11, ord("A")), (0x11, ord("S")), (0x08,), (0x0D,), (0x1B,),
                   (0x2E,), (0x09,), (0x23,), (0x24,), (0x25,), (0x26,), (0x27,), (0x28,)}
        if tuple(vks) not in allowed:
            raise SafetyViolationError("Hotkey not permitted by the test workbench")
        epoch = self._cancel_epoch if epoch is None else epoch
        target = self.check_foreground_allowlist() if target is None else target
        t0 = now()
        try:
            for vk in vks:
                with self._lock:
                    self._emit(self._key_item(vk), "key_down", epoch, valid,
                               target=target, require_target_fg=True)
            for vk in reversed(vks):
                with self._lock:
                    self._emit(self._key_item(vk, up=True), "key_up", epoch, valid,
                               target=target, require_target_fg=True)
        finally:
            with self._lock:
                self._release_held()
        self._input_latencies_ms.append((now() - t0) * 1000.0)

    def execute(self, cmd: ActionCommand, valid: Callable[[], bool] | None = None,
                preview_sync: Callable[[], None] | None = None) -> StepOutcome:
        """One guarded command, with real OS-accepted input timestamps."""
        with self._command_lock:
            started = now()
            events: list[dict[str, Any]] = []
            with self._lock:
                epoch = self._cancel_epoch
                self._active_events = events
                self._notified_input = False
            outcome = StepOutcome(command=cmd, dispatched=False, started_at=started)
            try:
                if valid is not None and not valid():
                    raise _InterruptedInput("Action invalidated before dispatch")
                k = cmd.kind
                if k in ("click", "flip_page", "double_click"):
                    if cmd.xy is None:
                        raise ValueError(f"{k} requires cmd.xy")
                    fn = self.double_click if k == "double_click" else self.click
                    fn(*cmd.xy, epoch=epoch, valid=valid)
                elif k == "cancel_modal":
                    if cmd.xy is not None:
                        self.click(*cmd.xy, epoch=epoch, valid=valid)
                    else:
                        self.hotkey("escape", epoch=epoch, valid=valid)
                elif k == "drag":
                    if cmd.xy is None or cmd.end_xy is None:
                        raise ValueError("drag requires two points")
                    self.drag(*cmd.xy, *cmd.end_xy, steps=int(cmd.meta.get("steps", 12)),
                              step_delay=float(cmd.meta.get("step_delay", .007)), valid=valid, epoch=epoch)
                elif k == "type":
                    target = (self.check_point_allowlist(*self.validate_arena_xy(*cmd.xy))
                              if cmd.xy is not None else self.check_foreground_allowlist())
                    self.type_text(cmd.text or "", cmd.xy, bool(cmd.meta.get("select_all", True)),
                                   float(cmd.meta.get("char_delay", .003)), valid, epoch=epoch)
                    if preview_sync is not None:
                        preview_sync()
                    if valid is not None and not valid():
                        raise _InterruptedInput("Action invalidated before commit")
                    commit_keys = cmd.keys or tuple(cmd.meta.get("commit_keys", ()))
                    if commit_keys:
                        self.hotkey(*commit_keys, epoch=epoch, valid=valid, target=target)
                elif k == "hotkey":
                    if not cmd.keys:
                        raise ValueError("hotkey requires cmd.keys")
                    target = self.check_foreground_allowlist()
                    if cmd.xy is not None:
                        target = self.check_point_allowlist(*self.validate_arena_xy(*cmd.xy))
                        self.click(*cmd.xy, epoch=epoch, valid=valid)
                        time.sleep(.02)
                    self.hotkey(*cmd.keys, epoch=epoch, valid=valid, target=target)
                else:
                    raise ValueError(f"Unsupported ActionCommand.kind: {k!r}")
                outcome.dispatched = any(not ev["cleanup"] for ev in events)
            except _InterruptedInput as exc:
                outcome.interrupted = True
                outcome.error = str(exc)
            except HumanTakeoverError as exc:
                self.paused_by_user = True
                if not self._simulated_takeover and self._guard is not None:
                    self._guard.trip(str(exc))
                outcome.interrupted = outcome.paused_by_user = True
                outcome.error = str(exc)
            except SafetyViolationError as exc:
                outcome.safety_blocked = True
                outcome.error = str(exc)
            finally:
                with self._lock:
                    self._release_held()
                    self._active_events = None
                actual = [ev for ev in events if not ev["cleanup"]]
                outcome.sent_at = now()
                outcome.details.update({
                    "input_events": events,
                    "first_input_at": actual[0]["at"] if actual else None,
                    "last_input_at": actual[-1]["at"] if actual else None,
                    "first_effect_input_at": next((ev["at"] for ev in actual if ev["type"] != "mouse_move"), None),
                    "accepted_input_events": sum(ev["count"] for ev in actual),
                    "partial_input": bool(actual) and not outcome.dispatched,
                })
            return outcome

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
