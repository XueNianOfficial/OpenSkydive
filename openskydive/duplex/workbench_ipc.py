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
