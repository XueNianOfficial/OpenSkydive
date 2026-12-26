"""Fail-closed ownership boundary for the native workbench.

The arena is assembled from only the explicitly registered worker window surfaces;
no screen/monitor capture fallback is permitted. A foreign foreground, occlusion,
destroyed/reused handle, or uncovered arena is a hard stop.
"""
from __future__ import annotations

import ctypes
import threading
from ctypes import wintypes
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from .guard_diagnostics import GuardReason, SafetyViolationError

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
GA_ROOT = 2

# HWND/HDC are pointer-sized. Declare all pointer-returning functions used here.
user32.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
user32.GetAncestor.restype = wintypes.HWND
user32.GetForegroundWindow.restype = wintypes.HWND
user32.WindowFromPoint.argtypes = (wintypes.POINT,)
user32.WindowFromPoint.restype = wintypes.HWND
user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.GetWindowRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
user32.GetWindowRect.restype = wintypes.BOOL
user32.IsWindow.argtypes = (wintypes.HWND,)
user32.IsWindow.restype = wintypes.BOOL
user32.IsWindowVisible.argtypes = (wintypes.HWND,)
user32.IsWindowVisible.restype = wintypes.BOOL
user32.IsIconic.argtypes = (wintypes.HWND,)
user32.IsIconic.restype = wintypes.BOOL
user32.GetDC.argtypes = (wintypes.HWND,)
user32.GetDC.restype = wintypes.HDC
user32.ReleaseDC.argtypes = (wintypes.HWND, wintypes.HDC)
user32.PrintWindow.argtypes = (wintypes.HWND, wintypes.HDC, wintypes.UINT)
user32.PrintWindow.restype = wintypes.BOOL
gdi32.CreateCompatibleDC.argtypes = (wintypes.HDC,)
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.CreateDIBSection.restype = wintypes.HBITMAP
gdi32.SelectObject.argtypes = (wintypes.HDC, wintypes.HGDIOBJ)
gdi32.SelectObject.restype = wintypes.HGDIOBJ
gdi32.DeleteObject.argtypes = (wintypes.HGDIOBJ,)
gdi32.DeleteDC.argtypes = (wintypes.HDC,)


class CaptureChanged(RuntimeError):
    """Only owned window geometry/z-order changed during a candidate snapshot."""


@dataclass(frozen=True)
class WindowIdentity:
    hwnd: int
    pid: int
    tid: int


def window_identity(hwnd: int) -> WindowIdentity | None:
    if not hwnd or not user32.IsWindow(hwnd):
        return None
    pid = wintypes.DWORD()
    tid = int(user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)))
    if not pid.value or not tid:
        return None
    return WindowIdentity(int(hwnd), int(pid.value), tid)


def root_of(hwnd: int) -> int:
    return int(user32.GetAncestor(hwnd, GA_ROOT) or 0) if hwnd else 0


def window_rect(hwnd: int) -> tuple[int, int, int, int]:
    rc = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rc)):
        raise SafetyViolationError("Unable to verify test window bounds")
    return rc.left, rc.top, rc.right, rc.bottom


def visible_window(hwnd: int) -> bool:
    if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
        return False
    # UWP windows on other virtual desktops can be marked visible but cloaked.
    try:
        cloaked = wintypes.DWORD()
        if ctypes.windll.dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd), 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
        ) == 0 and cloaked.value:
            return False
    except Exception:
        pass
    return True


def top_level_windows() -> list[int]:
    result: list[int] = []
    proto = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    @proto
    def collect(hwnd: int, _: int) -> bool:
        result.append(int(hwnd))
        return True
    if not user32.EnumWindows(collect, 0):
        raise SafetyViolationError("Unable to verify window z-order")
    return result


def child_windows(hwnd: int) -> list[int]:
    result: list[int] = []
    proto = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    @proto
    def collect(child: int, _: int) -> bool:
        result.append(int(child))
        return True
    user32.EnumChildWindows(wintypes.HWND(hwnd), collect, 0)
    return result


def overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD), ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


def print_owned_surface(hwnd: int, rect: tuple[int, int, int, int]) -> np.ndarray:
    """Obtain the HWND's own pixels via PrintWindow; never read desktop pixels."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    if w <= 0 or h <= 0 or w > 4096 or h > 4096:
        raise SafetyViolationError("Invalid test window surface dimensions")
    # A memory DC with no screen source. PrintWindow draws into the DIB, it
    # does not read an occluding window, unlike desktop BitBlt / MSS.
    dc = gdi32.CreateCompatibleDC(None)
    if not dc:
        raise SafetyViolationError("Could not allocate native memory DC")
    bitmap = old = None
    try:
        info = _BITMAPINFOHEADER()
        info.biSize = ctypes.sizeof(info)
        info.biWidth, info.biHeight = w, -h
        info.biPlanes, info.biBitCount = 1, 32
        gdi32.CreateDIBSection.argtypes = (
            wintypes.HDC, ctypes.POINTER(_BITMAPINFOHEADER), wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
        )
        bits = ctypes.c_void_p()
        bitmap = gdi32.CreateDIBSection(dc, ctypes.byref(info), 0, ctypes.byref(bits), None, 0)
        if not bitmap or not bits.value:
            raise SafetyViolationError("Could not allocate native window bitmap")
        old = gdi32.SelectObject(dc, bitmap)
        if not old:
            raise SafetyViolationError("Could not select native window bitmap")
        # Initialize the target and fail if the app produced no content.
        ctypes.memset(bits.value, 0, w * h * 4)
        if not user32.PrintWindow(hwnd, dc, 2):
            raise SafetyViolationError("Owned window cannot render into native capture buffer")
        raw = np.ctypeslib.as_array((ctypes.c_ubyte * (w * h * 4)).from_address(bits.value))
        rgb = raw.reshape(h, w, 4)[:, :, 2::-1].copy()
        if not rgb.any():
            raise SafetyViolationError("Owned window rendered an empty native capture surface")
        return rgb
    finally:
        if old:
            gdi32.SelectObject(dc, old)
        if bitmap:
            gdi32.DeleteObject(bitmap)
        gdi32.DeleteDC(dc)


class _GUITHREADINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("flags", wintypes.DWORD),
                ("hwndActive", wintypes.HWND), ("hwndFocus", wintypes.HWND),
                ("hwndCapture", wintypes.HWND), ("hwndMenuOwner", wintypes.HWND),
                ("hwndMoveSize", wintypes.HWND), ("hwndCaret", wintypes.HWND),
                ("rcCaret", wintypes.RECT)]


def focused_window(tid: int) -> int:
    info = _GUITHREADINFO()
    info.cbSize = ctypes.sizeof(info)
    if not user32.GetGUIThreadInfo(wintypes.DWORD(tid), ctypes.byref(info)):
        raise SafetyViolationError("Cannot verify actual keyboard focus")
    return int(info.hwndFocus or 0)


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


def session_last_input_tick() -> int:
    info = _LASTINPUTINFO()
    info.cbSize = ctypes.sizeof(info)
    if not user32.GetLastInputInfo(ctypes.byref(info)):
        raise SafetyViolationError("Cannot verify Windows input-session idle state")
    return int(info.dwTime)


def session_input_idle_ms() -> int:
    last = session_last_input_tick()
    kernel32 = ctypes.windll.kernel32
    kernel32.GetTickCount.restype = wintypes.DWORD
    return (int(kernel32.GetTickCount()) - last) & 0xffffffff


def external_held_input(own_keys: Iterable[int] = (), own_buttons: Iterable[str] = ()) -> bool:
    # Assess only down-state to block unsafe collisions; never log key contents.
    own = set(own_keys)
    for generic, left in ((0x10, 0xA0), (0x11, 0xA2), (0x12, 0xA4)):
        if generic in own:
            own.add(left)
    for button, code in {"left": 1, "right": 2, "middle": 4}.items():
        if button in own_buttons:
            own.add(code)
    # Physical system/keyboard modifiers and all normal mouse buttons.
    watched = (1, 2, 4, 5, 6, 0x10, 0x11, 0x12, 0x5B, 0x5C,
               0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5)
    return any((int(user32.GetAsyncKeyState(vk)) & 0x8000) != 0
               for vk in watched if vk not in own)



class OwnedDesktopGuard:
    """Exact root HWND + process/thread identities attested by a child we own.

    No method opportunistically admits handles by PID. The backdrop must wholly
    cover the arena, and every top-level visible surface above it intersecting
    the arena must be registered. Mouse capture also checks the child HWND's
    owner, since native HWND reparenting does not share a PID by necessity.
    """

    def __init__(
        self, hwnds: Iterable[int], backdrop: int, owner_pid: int,
        rect: tuple[int, int, int, int], alive: Callable[[], bool],
        *, targeted_only: bool = False, input_tick: int | None = None,
    ) -> None:
        self.owner_pid = int(owner_pid)
        self.alive = alive
        self.targeted_only = bool(targeted_only)
        self.input_tick = input_tick
        if self.targeted_only and self.input_tick is None:
            raise SafetyViolationError("Targeted native guard requires a passive input-session witness")
        self.backdrop = int(backdrop)
        x, y, w, h = (int(v) for v in rect)
        self.bounds = (x, y, x + w, y + h)
        self.identities: dict[int, WindowIdentity] = {}
        self._fault: str | None = None
        self._fault_code = GuardReason.EXACT_GUARD_OTHER
        self._manual_input_tick: int | None = None
        self._physical_input_started = False
        self._fault_lock = threading.Lock()
        for value in hwnds:
            hwnd = int(value)
            ident = window_identity(hwnd)
            if not ident or ident.pid != self.owner_pid or root_of(hwnd) != hwnd:
                raise SafetyViolationError("Worker returned an invalid or foreign root HWND")
            self.identities[hwnd] = ident
        if self.backdrop not in self.identities or not self.identities or not self.alive():
            raise SafetyViolationError("No live registered workbench backdrop")

    def trip(self, reason: str, code: GuardReason = GuardReason.EXACT_GUARD_OTHER) -> None:
        with self._fault_lock:
            if self._fault is None:
                self._fault = reason
                self._fault_code = code

    def require_live_session(self) -> None:
        with self._fault_lock:
            if self._fault is not None:
                raise SafetyViolationError("Native session stopped after a prior safety boundary failure", reason=self._fault_code)
        if self.targeted_only and (
            session_last_input_tick() != self.input_tick or external_held_input()
        ):
            self._deny("External Windows input during targeted native workbench", GuardReason.INPUT_CHANGED)
        if self._manual_input_tick is not None and not self._physical_input_started:
            if session_last_input_tick() != self._manual_input_tick or external_held_input():
                self._deny("External Windows input after manual focus confirmation", GuardReason.INPUT_CHANGED)
    
    def _deny(self, reason: str, code: GuardReason = GuardReason.EXACT_GUARD_OTHER) -> None:
        self.trip(reason, code)
        raise SafetyViolationError(reason, reason=code)

    def require_root(self, hwnd: int, *, intersecting_visible: bool = False) -> WindowIdentity:
        self.require_live_session()
        if not self.alive():
            self._deny("Owned worker/window is no longer live", GuardReason.OWNED_WORKER_NOT_LIVE)
        if root_of(hwnd) != hwnd:
            self._deny("Owned worker/window is no longer live", GuardReason.ROOT_NOT_EXACT)
        identity = self.identities.get(hwnd)
        if identity is None:
            # Preserve the original short circuit: never query an unregistered
            # HWND's PID/TID to classify this refusal.
            code = GuardReason.FOREIGN_INTERSECTING_ROOT if intersecting_visible else GuardReason.REGISTERED_ROOT_ABSENT
            self._deny("Window is not an exact registered workbench identity", code)
        observed = window_identity(hwnd)
        if observed != identity:
            code = GuardReason.REGISTERED_IDENTITY_UNAVAILABLE if observed is None else GuardReason.REGISTERED_IDENTITY_CHANGED
            self._deny("Window is not an exact registered workbench identity", code)
        return identity

    def foreground(self, expected: int | None = None) -> int:
        hwnd = int(user32.GetForegroundWindow() or 0)
        self.require_root(hwnd)
        if not visible_window(hwnd) or (expected is not None and hwnd != expected):
            self._deny("Workbench foreground changed")
        return hwnd

    def keyboard(self, expected: int) -> None:
        if self.foreground(expected) != expected:
            self._deny("Keyboard foreground changed")
        root_id = self.require_root(expected)
        child_hwnd = focused_window(root_id.tid)
        child = window_identity(child_hwnd)
        if root_of(child_hwnd) != expected or not child or (
            child.pid != root_id.pid or child.tid != root_id.tid
        ):
            self._deny("Keyboard focus no longer belongs to the registered workbench")

    def point(self, sx: int, sy: int, expected: int | None = None) -> int:
        l, t, r, b = self.bounds
        if not (l <= sx < r and t <= sy < b):
            raise SafetyViolationError("Point lies outside the owned arena")
        hwnd = int(user32.WindowFromPoint(wintypes.POINT(sx, sy)) or 0)
        root = root_of(hwnd)
        identity = self.require_root(root)
        child = window_identity(hwnd)
        if not child or child.pid != identity.pid or child.tid != identity.tid:
            self._deny("Hit-test child differs from the registered owner")
        if not visible_window(root) or (expected is not None and root != expected):
            self._deny("Point no longer hits its original workbench window")
        return root

    def probe_manual_focus(self, expected: int, pointer: tuple[int,int]) -> bool:
        """Nonlatching *read-only* proof for an explicit manual handoff wait.

        Until the operator's deliberate focus is established, the foreign
        foreground or an owned window being shown/hidden is expected. This
        probe checks the same identity, visibility and occlusion boundaries,
        but never captures pixels or sends any input. Once confirmed the
        ordinary scene/foreground methods remain latching.
        """
        if self.targeted_only:
            raise SafetyViolationError("Manual physical handoff does not accept a targeted-only guard")
        self.require_live_session()
        if not self.alive():
            self._deny("Owned worker exited while awaiting manual focus")
        def exact_visible(hwnd: int) -> bool:
            ident = self.identities.get(hwnd)
            return bool(ident and window_identity(hwnd) == ident and root_of(hwnd) == hwnd
                        and visible_window(hwnd))
        try:
            if int(user32.GetForegroundWindow() or 0) != expected or not exact_visible(expected):
                return False
            x,y=pointer
            l,t,r,b=self.bounds
            if not (l<=x<r and t<=y<b):
                return False
            hit=int(user32.WindowFromPoint(wintypes.POINT(x,y)) or 0)
            hit_root=root_of(hit)
            hit_id=window_identity(hit)
            root_id=self.identities.get(hit_root)
            if (not exact_visible(hit_root) or not hit_id or not root_id
                    or hit_id.pid!=root_id.pid or hit_id.tid!=root_id.tid):
                return False
            for hwnd in top_level_windows():
                if not visible_window(hwnd):
                    continue
                rc=window_rect(hwnd)
                if not overlaps(rc,self.bounds):
                    continue
                if not exact_visible(hwnd):
                    return False
                if hwnd==self.backdrop:
                    covers=rc[0]<=l and rc[1]<=t and rc[2]>=r and rc[3]>=b
                    return bool(covers and int(user32.GetForegroundWindow() or 0)==expected
                                and exact_visible(expected))
            return False
        except (SafetyViolationError, OSError):
            return False

    def confirm_manual_input_tick(self, tick: int) -> bool:
        """Arm a sticky post-handoff input sentinel; never permits motor input."""
        self.require_live_session()
        if self.targeted_only or self._physical_input_started:
            raise SafetyViolationError("Invalid manual physical handoff state")
        if session_last_input_tick()!=tick or external_held_input():
            return False
        self._manual_input_tick=int(tick)
        return True

    def begin_physical_input(self) -> bool:
        """Retire the initial input-tick sentinel only at the OS injection boundary."""
        if self.targeted_only:
            raise SafetyViolationError("Targeted-only guard cannot start global input")
        self.require_live_session()
        first = not self._physical_input_started
        self._physical_input_started=True
        return first

    def cancel_unissued_physical_begin(self, was_first: bool) -> None:
        """If a final epoch check cancelled the first unsent event, keep the tick sentinel."""
        if was_first:
            self._physical_input_started=False

    def targeted_child(self, sx: int, sy: int, expected: int | None = None) -> tuple[int, int]:
        if not self.targeted_only:
            raise SafetyViolationError("Direct HWND messages require targeted-only guard")
        self.scene()
        root = self.point(sx, sy, expected)
        child = int(user32.WindowFromPoint(wintypes.POINT(sx, sy)) or 0)
        ident = self.require_root(root)
        child_id = window_identity(child)
        if root_of(child) != root or not child_id or (
            child_id.pid != ident.pid or child_id.tid != ident.tid
        ):
            self._deny("Targeted child is not owned by the registered workbench")
        return child, root

    def require_targeted_child(self, hwnd: int, root: int) -> None:
        if not self.targeted_only:
            raise SafetyViolationError("Direct HWND messages require targeted-only guard")
        self.require_live_session()
        ident = self.require_root(root)
        child = window_identity(hwnd)
        if (not child or root_of(hwnd) != root or child.pid != ident.pid
                or child.tid != ident.tid or not visible_window(hwnd)):
            self._deny("Targeted HWND identity changed before native message")

    def scene(self) -> tuple[tuple[int, tuple[int, int, int, int]], ...]:
        try:
            return self._scene()
        except SafetyViolationError as exc:
            self.trip(str(exc), exc.reason)
            raise

    def _scene(self) -> tuple[tuple[int, tuple[int, int, int, int]], ...]:
        self.require_live_session()
        # Only the separate direct-HWND backend may observe its own surfaces
        # without owning the OS foreground; it never calls global SendInput.
        if not self.targeted_only:
            self.foreground()
        seen: list[tuple[int, tuple[int, int, int, int]]] = []
        for hwnd in top_level_windows():
            if not visible_window(hwnd):
                continue
            rc = window_rect(hwnd)
            if not overlaps(rc, self.bounds):
                continue
            self.require_root(hwnd, intersecting_visible=True)
            seen.append((hwnd, rc))
            if hwnd == self.backdrop:
                l, t, r, b = self.bounds
                if not (rc[0] <= l and rc[1] <= t and rc[2] >= r and rc[3] >= b):
                    self._deny("Registered backdrop does not cover arena")
                return tuple(seen)
        self._deny("Owned backdrop missing from visible window stack")

    def require_children(self, hwnd: int) -> None:
        ident = self.require_root(hwnd)
        for child in child_windows(hwnd):
            child_id = window_identity(child)
            if (not child_id or child_id.pid != ident.pid or child_id.tid != ident.tid
                    or root_of(child) != hwnd):
                self._deny("Foreign or unverified descendant on test capture surface")

    def capture(self) -> np.ndarray:
        before = self.scene()
        l, t, r, b = self.bounds
        rgb = np.empty((b - t, r - l, 3), dtype=np.uint8)
        for hwnd, rc in reversed(before):
            self.require_children(hwnd)
            surface = print_owned_surface(hwnd, rc)
            self.require_children(hwnd)
            x0, y0, x1, y1 = max(l, rc[0]), max(t, rc[1]), min(r, rc[2]), min(b, rc[3])
            rgb[y0-t:y1-t, x0-l:x1-l] = surface[y0-rc[1]:y1-rc[1], x0-rc[0]:x1-rc[0]]
        if self.scene() != before:
            raise CaptureChanged("Owned window composition changed during capture")
        return rgb

