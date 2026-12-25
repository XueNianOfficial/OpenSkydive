"""Bounded, cancellable loopback RPC primitives for the owned Tk workbench.

This module has no desktop API or GUI dependency.  A request that expires
before the GUI handler starts cannot execute later.  If the handler has
already started, timeout poisons the session; the caller must tear down the
owned worker rather than assume either success or failure of its operation.
"""
from __future__ import annotations

import json
import queue
import socket
import threading
from dataclasses import dataclass, field
from time import monotonic
from typing import Any, Callable

MAX_REQUEST_BYTES=64*1024
MAX_RESPONSE_BYTES=8*1024*1024


class RpcDeadlineExceeded(TimeoutError):
    def __init__(self, started: bool) -> None:
        self.started=started
        super().__init__("workbench request timed out after starting; worker state unknown"
                         if started else "workbench request expired before GUI execution")


def recv_json_line(sock: socket.socket, max_bytes: int) -> dict[str, Any]:
    """Read one bounded JSON record; truncated, oversized and non-object data rejected."""
    data=bytearray()
    while b"\n" not in data:
        chunk=sock.recv(min(65536,max_bytes+1-len(data)))
        if not chunk: raise EOFError("workbench RPC peer closed before complete JSON record")
        data.extend(chunk)
        if len(data)>max_bytes: raise ValueError("workbench RPC record exceeds size limit")
    first,_,tail=bytes(data).partition(b"\n")
    if tail.strip(): raise ValueError("unexpected extra RPC data")
    payload=json.loads(first.decode("utf8"))
    if not isinstance(payload,dict): raise ValueError("workbench RPC expects a JSON object")
    return payload


@dataclass
class RpcEnvelope:
    request: dict[str, Any]
    deadline: float
    result: queue.Queue[dict[str,Any]]=field(default_factory=lambda:queue.Queue(maxsize=1))
    _lock: threading.Lock=field(default_factory=threading.Lock)
    _started: bool=False
    _cancelled: bool=False

    @classmethod
    def create(cls, request: dict[str,Any], timeout: float) -> "RpcEnvelope":
        if timeout<=0:raise ValueError("positive RPC timeout required")
        return cls(dict(request),monotonic()+timeout)

    def cancel(self) -> bool:
        """Cancel queued work; report if actual execution has begun."""
        with self._lock:
            self._cancelled=True
            return self._started

    def run(self, handler: Callable[[dict[str,Any]],dict[str,Any]]) -> bool:
        """Call only from the Tk thread. Return False if late/already handled."""
        with self._lock:
            if self._cancelled or self._started or monotonic()>=self.deadline:
                self._cancelled=True
                return False
            self._started=True
        try:
            response=handler(self.request)
        except Exception as exc:
            response={"ok":False,"error":f"{type(exc).__name__}: {exc}"}
        with self._lock:
            if self._cancelled or monotonic()>=self.deadline:
                self._cancelled=True
                return False
            self.result.put_nowait(response)
        return True

    def wait(self) -> dict[str,Any]:
        remaining=max(0.,self.deadline-monotonic())
        try:
            return self.result.get(timeout=remaining)
        except queue.Empty:
            raise RpcDeadlineExceeded(self.cancel()) from None

class GuiRpcPump:
    """Small bounded Tk-side queue pump, with cross-thread timeout telemetry.

    The scheduler is a dependency (Tk root.after in the workbench, a plain
    callback queue in tests). An unexpected envelope exception cannot silently
    prevent the next timer registration. A blocked native/Tk call still cannot
    be preempted: the existing RPC deadline poisons that owned session.
    """

    def __init__(
        self, commands: queue.Queue[RpcEnvelope],
        schedule: Callable[[int, Callable[[], None]], Any],
        handler: Callable[[dict[str, Any]], dict[str, Any]],
        stopped: Callable[[], bool], *,
        interval_ms: int = 8, max_per_tick: int = 4, budget_ms: float = 5.,
    ) -> None:
        if interval_ms < 1 or max_per_tick < 1 or budget_ms <= 0:
            raise ValueError("invalid bounded GUI pump configuration")
        self.commands=commands
        self.schedule=schedule
        self.handler=handler
        self.stopped=stopped
        self.interval_ms=interval_ms
        self.max_per_tick=max_per_tick
        self.budget_s=budget_ms/1000.
        self._diag_lock=threading.Lock()
        self._ticks=0
        self._last_tick: float | None=None
        self._last_start: float | None=None
        self._last_finish: float | None=None
        self._active: str | None=None
        self._last_command: str | None=None
        self._last_status: str | None=None
        self._last_exception: str | None=None
        self._schedule_error: str | None=None

    @staticmethod
    def _command_name(envelope: RpcEnvelope) -> str:
        # Diagnostics deliberately omit payloads and exception messages.
        return str(envelope.request.get("cmd","unknown"))[:64]

    def diagnostics(self) -> dict[str, Any]:
        now=monotonic()
        def age(ts: float | None) -> float | None:
            return None if ts is None else round(max(0.,now-ts)*1000,3)
        with self._diag_lock:
            return {
                "tick_count":self._ticks,
                "last_tick_age_ms":age(self._last_tick),
                "active_command":self._active,
                "active_age_ms":age(self._last_start) if self._active else None,
                "last_command":self._last_command,
                "last_finish_age_ms":age(self._last_finish),
                "last_status":self._last_status,
                "last_exception_type":self._last_exception,
                "schedule_exception_type":self._schedule_error,
                "queue_depth_approx":self.commands.qsize(),
            }

    def _reschedule(self) -> None:
        if self.stopped():
            return
        try:
            self.schedule(self.interval_ms,self.drain)
        except Exception as exc:
            with self._diag_lock:
                self._schedule_error=type(exc).__name__
            # No unbounded recursion/retry if Tk's scheduler itself failed.

    def start(self) -> None:
        self._reschedule()

    def drain(self) -> None:
        if self.stopped():
            return
        tick=monotonic()
        with self._diag_lock:
            self._ticks+=1
            self._last_tick=tick
        try:
            for index in range(self.max_per_tick):
                if self.stopped() or (index and monotonic()-tick>=self.budget_s):
                    break
                try:
                    envelope=self.commands.get_nowait()
                except queue.Empty:
                    break
                command=self._command_name(envelope)
                with self._diag_lock:
                    self._active=command
                    self._last_start=monotonic()
                status="response_ready"
                try:
                    if not envelope.run(self.handler):
                        status="expired_or_cancelled"
                except Exception as exc:
                    # A previously queued response must never run a second time.
                    envelope.cancel()
                    status="pump_callback_exception"
                    with self._diag_lock:
                        self._last_exception=type(exc).__name__
                finally:
                    with self._diag_lock:
                        self._active=None
                        self._last_command=command
                        self._last_status=status
                        self._last_finish=monotonic()
        finally:
            self._reschedule()

