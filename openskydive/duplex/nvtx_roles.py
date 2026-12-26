"""Opt-in, thread-correct NVTX role labels for a single short capture.

No torch, CUDA or profiler import. An instrumented caller must explicitly
supply NVTX push/pop functions. The default is inert and no runtime calls it.
"""
from __future__ import annotations

from contextlib import contextmanager
from threading import Lock, get_ident, local


STAGE_LABELS = {
    f"openskydive.{role}{suffix}": (role, bool(suffix))
    for role in ("reader", "qwen", "other")
    for suffix in ("", ".graph")
}
WINDOW_LABEL = "openskydive.measure"


class RoleMarkers:
    """One measurement range with non-nested role ranges on actual launch threads.

    Marker balance is not trace completeness, GPU completion, graph-role
    attestation or a CUDA synchronization. Warmups must be drained separately.
    """

    def __init__(self, push=None, pop=None):
        if (push is None) != (pop is None) or (
            push is not None and not (callable(push) and callable(pop))
        ):
            raise ValueError("provide both NVTX push and pop, or neither")
        self._push = push
        self._pop = pop
        self._lock = Lock()
        self._local = local()
        self._used = False
        self._active = False
        self._inflight = 0
        self._outside = 0
        self._measure_depth = None
        self._invalid = False

    @property
    def balanced_window(self):
        """Only the helper's own marker lifecycle; not a coverage attestation."""
        with self._lock:
            return self._used and not self._active and not self._inflight and not self._invalid

    def _emit(self, fn, *args):
        try:
            return fn(*args)
        except BaseException:
            self._invalid = True
            raise

    def _push_marker(self, label):
        depth = self._emit(self._push, label)
        if depth is not None and (type(depth) is not int or depth < 0):
            self._invalid = True
            raise RuntimeError("invalid NVTX push depth")
        return depth

    def _pop_marker(self, expected):
        depth = self._emit(self._pop)
        # PyTorch NVTX returns zero-based range depth. A wrapper may return
        # None on both operations; then only our Python lifecycle is verified.
        if type(depth) is not type(expected) or depth != expected:
            self._invalid = True
            raise RuntimeError("NVTX push/pop depth mismatch")

    @contextmanager
    def measure(self):
        """Push the unique coordinator window, after external warmup drain."""
        if self._push is None:
            yield
            return
        owner = get_ident()
        with self._lock:
            if self._used or self._active or self._invalid:
                self._invalid = True
                raise RuntimeError("measurement window is single-use")
            self._used = True
            if self._outside:
                self._invalid = True
                raise RuntimeError("unmarked host role still open before measurement")
            self._measure_depth = self._push_marker(WINDOW_LABEL)
            self._active = True
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            try:
                self._close_measure(owner)
            except BaseException:
                # Preserve the original workload/marker exception, if any.
                if not failed:
                    raise

    def _close_measure(self, owner):
        with self._lock:
            self._active = False
            # Popping on another thread, or above an unclosed role on the
            # coordinator stack, would close an unrelated native NVTX range.
            if owner != get_ident() or getattr(self._local, "role", None) is not None:
                self._invalid = True
                raise RuntimeError("cannot close measurement on this NVTX stack")
            if self._inflight:
                self._invalid = True
            self._pop_marker(self._measure_depth)
            if self._invalid:
                raise RuntimeError("measurement markers invalid or worker role still open")

    @contextmanager
    def role(self, role, *, graph=False):
        """Tag a single-stage region on the thread issuing its actual CUDA API.

        The caller must only use graph=True around a verified homogeneous
        graph replay; do not put this around capture or construction.
        Outside the coordinator's measurement window this is inert.
        """
        if role not in ("reader", "qwen", "other") or type(graph) is not bool:
            raise ValueError("invalid role or graph selector")
        if self._push is None:
            yield
            return
        label = f"openskydive.{role}" + (".graph" if graph else "")
        owner = get_ident()
        with self._lock:
            emitting = self._active
            if emitting:
                if self._invalid or getattr(self._local, "role", None) is not None:
                    self._invalid = True
                    raise RuntimeError("nested or invalid role marker; split launch regions")
                depth = self._push_marker(label)
                self._local.role = label
                self._local.depth = depth
                self._inflight += 1
            else:
                self._outside += 1
        if not emitting:
            # Warmup and post-capture calls need no roles. The coordinator must
            # independently ensure that their device work does not leak in.
            try:
                yield
            finally:
                with self._lock:
                    self._outside -= 1
            return
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            try:
                self._close_role(owner, label)
            except BaseException:
                if not failed:
                    raise

    def _close_role(self, owner, label):
        with self._lock:
            self._inflight -= 1
            if owner != get_ident() or getattr(self._local, "role", None) != label:
                self._invalid = True
                raise RuntimeError("cannot close role on another NVTX stack")
            try:
                self._pop_marker(self._local.depth)
            finally:
                self._local.role = None
                self._local.depth = None
