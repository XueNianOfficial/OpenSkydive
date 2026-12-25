"""Targeted native Win32 workbench backend (NO global SendInput).

Messages are addressed to the exact child HWND of the explicitly owned Tk test
process. This is real native window control, not physical desktop emulation.
App-owned oracles and fresh owned-window capture are needed to verify effects.
"""
from __future__ import annotations

import asyncio
import ctypes
import threading
import time
from ctypes import wintypes
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as now
from typing import Any, Callable

from . import ARENA_RECT, ActionCommand, StepOutcome
from .native_guard import OwnedDesktopGuard, SafetyViolationError, visible_window

user32 = ctypes.windll.user32
WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_LBUTTONDBLCLK = 0x0200, 0x0201, 0x0202, 0x0203
WM_KEYDOWN, WM_KEYUP, WM_CHAR = 0x0100, 0x0101, 0x0102
MK_LBUTTON = 1
SMTO_BLOCK, SMTO_ABORTIFHUNG = 1, 2
ULONG_PTR = ctypes.c_size_t
user32.ScreenToClient.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.POINT))
user32.ScreenToClient.restype = wintypes.BOOL
user32.SendMessageTimeoutW.argtypes = (
    wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
    wintypes.UINT, wintypes.UINT, ctypes.POINTER(ULONG_PTR),
)
user32.SendMessageTimeoutW.restype = ctypes.c_ssize_t


def _client_lparam(hwnd: int, point: tuple[int, int]) -> int:
    pt = wintypes.POINT(*point)
    if not user32.ScreenToClient(hwnd, ctypes.byref(pt)):
        raise SafetyViolationError("Cannot map scoped target point into exact native client")
    if not (-32768 <= pt.x <= 32767 and -32768 <= pt.y <= 32767):
        raise SafetyViolationError("Native client point is unrepresentable")
    return (pt.x & 0xFFFF) | ((pt.y & 0xFFFF) << 16)


def _send_targeted(hwnd: int, msg: int, wp: int, lp: int) -> None:
    result = ULONG_PTR()
    if not user32.SendMessageTimeoutW(
        hwnd, msg, wp, lp, SMTO_BLOCK | SMTO_ABORTIFHUNG, 300, ctypes.byref(result)
    ):
        raise SafetyViolationError("Exact owned HWND did not acknowledge native message")


class _Interrupted(RuntimeError):
    pass


class TargetedNativeDriver:
    input_backend = "targeted_native"

    def __init__(self, allowed_pids: Any = None, rect: tuple[int, int, int, int] = ARENA_RECT):
        self.left, self.top, self.width, self.height = rect
        self.guard: OwnedDesktopGuard | None = None
        self._epoch = 0
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="TargetedNativeWriter")
        self._command_lock = threading.Lock()
        self._events: list[dict[str, Any]] = []
        self._notified = False
        self._last_target: tuple[int, int] | None = None
        self.paused_by_user = False
        self.in_flight_event = threading.Event()
        self.on_mid_action: Callable[[], None] | None = None
        self.on_input_sent: Callable[[dict[str, Any]], None] | None = None

    def bind_guard(self, guard: OwnedDesktopGuard) -> None:
        if not guard.targeted_only:
            raise SafetyViolationError("Targeted native driver requires a separate targeted-only guard")
        if guard.bounds != (self.left, self.top, self.left+self.width, self.top+self.height):
            raise SafetyViolationError("Targeted driver arena differs from registered workbench")
        self.guard = guard

    def _owned(self) -> OwnedDesktopGuard:
        if self.guard is None:
            raise SafetyViolationError("No exact targeted native ownership guard")
        self.guard.require_live_session()
        return self.guard

    def check_human_takeover(self) -> bool:
        try:
            self._owned().require_live_session()
        except SafetyViolationError:
            self.paused_by_user = True
            raise
        return self.paused_by_user

    def reset_takeover(self) -> None:
        self._owned().require_live_session()
        self.paused_by_user = False
        self._last_target = None

    def arm_takeover_watch(self) -> None:
        self._owned().require_live_session()

    def simulate_takeover(self) -> None:
        self.paused_by_user = True
        self.cancel_active()

    def held_state(self) -> dict[str, Any]:
        # Native HWND messages do not hold any global mouse buttons/keys.
        return {"mouse_buttons": [], "modifier_vks": [], "unicode_units": []}

    def cancel_active(self) -> dict[str, Any]:
        t0 = now()
        with self._lock:
            self._epoch += 1
            return {"cancelled_epoch": self._epoch, "released_mouse": [],
                    "released_vks": [], "elapsed_ms": (now()-t0)*1000}

    def close(self) -> None:
        self.cancel_active()
        self._executor.shutdown(wait=False)

    def _point(self, xy: tuple[float, float]) -> tuple[int, int]:
        x, y = xy
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise SafetyViolationError("Targeted native coordinate outside owned arena")
        p = round(self.left+x), round(self.top+y)
        if not (self.left <= p[0] < self.left+self.width and self.top <= p[1] < self.top+self.height):
            raise SafetyViolationError("Rounded coordinate outside owned arena")
        return p

    def _emit(self, target: tuple[int,int], msg: int, wparam: int, kind: str,
              epoch: int, valid: Callable[[], bool] | None,
              point: tuple[int,int] | None = None, lparam: int = 1) -> None:
        hwnd, root = target
        with self._lock:
            if self.paused_by_user or epoch != self._epoch or (valid is not None and not valid()):
                raise _Interrupted("Targeted action invalidated")
            guard = self._owned()
            guard.scene()
            guard.require_targeted_child(hwnd, root)
            if point is not None:
                if guard.targeted_child(*point, expected=root) != target:
                    raise SafetyViolationError("Exact targeted child changed")
                lparam = _client_lparam(hwnd, point)
            guard.require_targeted_child(hwnd, root)
            if self.paused_by_user or epoch != self._epoch or (valid is not None and not valid()):
                raise _Interrupted("Targeted action invalidated at message boundary")
            issued_at = now()
            _send_targeted(hwnd, msg, wparam, lparam)
            event = {"issued_at": issued_at, "at": now(), "type": kind, "count": 1,
                     "cleanup": False, "transport": "targeted_native"}
            self._events.append(event)
            guard.require_live_session()
            if kind != "mouse_move" and not self._notified:
                self._notified = True
                if self.on_input_sent is not None:
                    self.on_input_sent(event.copy())

    def _click(self, xy: tuple[float,float], epoch: int, valid: Callable[[],bool] | None,
               double: bool = False) -> tuple[int,int]:
        point = self._point(xy)
        guard = self._owned()
        target = guard.targeted_child(*point)
        self._last_target = target
        self._emit(target, WM_MOUSEMOVE, 0, "mouse_move", epoch, valid, point)
        self._emit(target, WM_LBUTTONDOWN, MK_LBUTTON, "mouse_down", epoch, valid, point)
        # An app may hide its own modal/root in its ButtonPress handler.
        # There is no globally held mouse button in this backend; if the
        # original child is no longer visible, send no further message.
        if visible_window(target[0]):
            if guard.targeted_child(*point) == target:
                self._emit(target, WM_LBUTTONUP, 0, "mouse_up", epoch, valid, point)
        if double:
            time.sleep(.035)
            if not visible_window(target[0]) or guard.targeted_child(*point) != target:
                raise _Interrupted("Targeted double-click destination changed")
            self._emit(target, WM_LBUTTONDBLCLK, MK_LBUTTON, "mouse_down", epoch, valid, point)
            if visible_window(target[0]) and guard.targeted_child(*point) == target:
                self._emit(target, WM_LBUTTONUP, 0, "mouse_up", epoch, valid, point)
        return target

    def _drag(self, cmd: ActionCommand, epoch: int, valid: Callable[[],bool] | None) -> None:
        if cmd.xy is None or cmd.end_xy is None:
            raise ValueError("drag requires start/end")
        start, end = self._point(cmd.xy), self._point(cmd.end_xy)
        guard = self._owned()
        target = guard.targeted_child(*start)
        self._last_target = target
        n = min(48,max(2,int(cmd.meta.get("steps",12))))
        points = [tuple(round(start[j]+(end[j]-start[j])*i/n) for j in (0,1)) for i in range(1,n+1)]
        if any(guard.targeted_child(*p, expected=target[1]) != target for p in points):
            raise SafetyViolationError("Targeted native drag crosses a child-window boundary")
        self._emit(target, WM_MOUSEMOVE, 0, "mouse_move", epoch, valid, start)
        self._emit(target, WM_LBUTTONDOWN, MK_LBUTTON, "mouse_down", epoch, valid, start)
        self.in_flight_event.set()
        try:
            for i,p in enumerate(points):
                self._emit(target, WM_MOUSEMOVE, MK_LBUTTON, "drag_move", epoch, valid, p)
                if i == 0 and self.on_mid_action:
                    self.on_mid_action()
                time.sleep(min(.03,max(0.,float(cmd.meta.get("step_delay",.007)))))
            self._emit(target, WM_LBUTTONUP, 0, "mouse_up", epoch, valid, end)
        finally:
            self.in_flight_event.clear()

    def _hotkey(self, target: tuple[int,int], keys: tuple[str,...], epoch: int,
                valid: Callable[[],bool] | None) -> None:
        # Only ordinary editor shortcuts. These messages are not physical
        # modifier state; app behavior must be verified from native pixels.
        legal = {("ctrl","a"):(0x11,0x41), ("ctrl","s"):(0x11,0x53),
                 ("delete",):(0x2e,),("enter",):(0x0d,),("escape",):(0x1b,),
                 ("backspace",):(0x08,)}
        keys = tuple(k.lower() for k in keys)
        if keys not in legal:
            raise SafetyViolationError("Unsupported targeted native editor shortcut")
        for vk in legal[keys]:
            self._emit(target,WM_KEYDOWN,vk,"key_down",epoch,valid)
        for vk in reversed(legal[keys]):
            self._emit(target,WM_KEYUP,vk,"key_up",epoch,valid,lparam=(1|(1<<30)|(1<<31)))

    def execute(self, cmd: ActionCommand, valid: Callable[[],bool] | None = None,
                preview_sync: Callable[[],None] | None = None) -> StepOutcome:
        with self._command_lock:
            epoch = self._epoch
            self._events = []
            self._notified = False
            out = StepOutcome(command=cmd,dispatched=False,started_at=now())
            try:
                if self.check_human_takeover():
                    raise _Interrupted("Targeted session paused")
                if valid is not None and not valid():
                    raise _Interrupted("Targeted action obsolete")
                kind=cmd.kind
                if kind in ("click","flip_page","double_click") or kind=="cancel_modal" and cmd.xy is not None:
                    if cmd.xy is None:
                        raise ValueError("click needs xy")
                    self._click(cmd.xy,epoch,valid,kind=="double_click")
                elif kind=="drag":
                    self._drag(cmd,epoch,valid)
                elif kind=="type":
                    if cmd.xy is None:
                        raise SafetyViolationError("Targeted typing requires exact visible own child coordinate")
                    target=self._click(cmd.xy,epoch,valid)
                    if bool(cmd.meta.get("select_all",True)):
                        self._hotkey(target,("ctrl","a"),epoch,valid)
                        self._hotkey(target,("delete",),epoch,valid)
                    self.in_flight_event.set()
                    try:
                        raw=(cmd.text or "").encode("utf-16-le")
                        for i in range(0,len(raw),2):
                            unit=int.from_bytes(raw[i:i+2],"little")
                            self._emit(target,WM_CHAR,unit,"unicode_char",epoch,valid)
                            if i==0 and self.on_mid_action:
                                self.on_mid_action()
                        if preview_sync:
                            preview_sync()
                        keys=cmd.keys or tuple(cmd.meta.get("commit_keys",()))
                        if keys:
                            self._hotkey(target,keys,epoch,valid)
                    finally:
                        self.in_flight_event.clear()
                elif kind in ("hotkey","cancel_modal"):
                    target=self._click(cmd.xy,epoch,valid) if cmd.xy is not None else self._last_target
                    if target is None:
                        raise SafetyViolationError("No exact prior own child for targeted keyboard message")
                    self._hotkey(target,cmd.keys or ("escape",),epoch,valid)
                else:
                    raise ValueError(f"Unsupported targeted command {kind}")
                out.dispatched=any(e["type"]!="mouse_move" for e in self._events)
            except _Interrupted as exc:
                out.interrupted=True
                out.paused_by_user=self.paused_by_user
                out.error=str(exc)
            except SafetyViolationError as exc:
                out.safety_blocked=True
                out.error=str(exc)
                if self.guard and self.guard._fault:
                    self.paused_by_user=True
            finally:
                out.sent_at=now()
                events=list(self._events)
                out.details.update({"input_backend":"targeted_native","semantic_effect_unverified":True,"input_events":events,
                    "first_input_at":events[0]["at"] if events else None,
                    "last_input_at":events[-1]["at"] if events else None,
                    "first_effect_input_at":next((e["at"] for e in events if e["type"]!="mouse_move"),None),
                    "accepted_input_events":len(events),
                    "partial_input":bool(events) and not out.dispatched})
            return out

    async def dispatch(self, cmd: ActionCommand, valid: Callable[[],bool] | None = None,
                       preview: Callable[[],Any] | None = None) -> StepOutcome:
        loop=asyncio.get_running_loop()
        def bridge():
            if preview:
                asyncio.run_coroutine_threadsafe(preview(),loop).result(timeout=2.)
        return await loop.run_in_executor(self._executor,self.execute,cmd,valid,bridge if preview else None)

    def stats(self) -> dict[str,Any]:
        return {"backend":"targeted_native","actions":len(self._events)}

