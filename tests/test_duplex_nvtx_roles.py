"""Pure CPU tests with an injectable per-thread push/pop backend."""
import threading

import pytest

from openskydive.duplex.nsys_overlap import STAGE_LABELS, WINDOW_LABEL
from openskydive.duplex.nvtx_roles import RoleMarkers


class Backend:
    def __init__(self):
        self.events = []
        self.stacks = {}

    def push(self, label):
        tid = threading.get_ident()
        self.stacks.setdefault(tid, []).append(label)
        self.events.append((tid, "push", label))
        return len(self.stacks[tid]) - 1

    def pop(self):
        tid = threading.get_ident()
        label = self.stacks[tid].pop()
        self.events.append((tid, "pop", label))
        return len(self.stacks[tid])


def enabled():
    backend = Backend()
    return RoleMarkers(backend.push, backend.pop), backend


def labels(backend):
    return [(kind, label) for _, kind, label in backend.events]


def test_disabled_has_no_backend_or_global_state():
    markers = RoleMarkers()
    with markers.measure():
        with markers.role("qwen"):
            with markers.role("qwen", graph=True):
                pass
    assert not markers.balanced_window


@pytest.mark.parametrize("push,pop", [(lambda _: None, None), (None, lambda: None), (1, 2)])
def test_requires_two_explicit_callables(push, pop):
    with pytest.raises(ValueError, match="provide both"):
        RoleMarkers(push, pop)


def test_exact_segment_separation_and_warmups_inert():
    markers, b = enabled()
    with markers.role("reader"):
        pass
    with markers.measure():
        with markers.role("qwen"):
            pass
        with markers.role("qwen", graph=True):
            pass
        with markers.role("qwen"):
            pass
    with markers.role("reader"):
        pass
    assert labels(b) == [
        ("push", WINDOW_LABEL),
        ("push", "openskydive.qwen"), ("pop", "openskydive.qwen"),
        ("push", "openskydive.qwen.graph"), ("pop", "openskydive.qwen.graph"),
        ("push", "openskydive.qwen"), ("pop", "openskydive.qwen"),
        ("pop", WINDOW_LABEL),
    ]
    assert all(name in STAGE_LABELS or name == WINDOW_LABEL for _, name in labels(b))
    assert markers.balanced_window


def test_separate_threads_can_overlap_role_ranges():
    markers, b = enabled()
    worker_active, worker_leave = threading.Event(), threading.Event()
    worker_failures = []
    def worker():
        try:
            with markers.role("reader"):
                worker_active.set()
                assert worker_leave.wait(2)
        except BaseException as e:
            worker_failures.append(e)
    with markers.measure():
        thread = threading.Thread(target=worker)
        thread.start()
        try:
            assert worker_active.wait(2)
            with markers.role("qwen", graph=True):
                pass
        finally:
            worker_leave.set()
            thread.join(2)
        assert not thread.is_alive()
    assert not worker_failures
    assert labels(b) == [
        ("push", WINDOW_LABEL), ("push", "openskydive.reader"),
        ("push", "openskydive.qwen.graph"), ("pop", "openskydive.qwen.graph"),
        ("pop", "openskydive.reader"), ("pop", WINDOW_LABEL),
    ]
    assert b.events[1][0] != b.events[2][0]
    assert all(not stack for stack in b.stacks.values())
    assert markers.balanced_window


@pytest.mark.parametrize("same_role,graph", [("qwen", True), ("reader", False), ("qwen", False)])
def test_no_nested_roles_on_same_thread(same_role, graph):
    markers, b = enabled()
    with pytest.raises(RuntimeError, match="nested"):
        with markers.measure():
            with markers.role("qwen"):
                with markers.role(same_role, graph=graph):
                    pass
    assert labels(b) == [
        ("push", WINDOW_LABEL), ("push", "openskydive.qwen"),
        ("pop", "openskydive.qwen"), ("pop", WINDOW_LABEL)]
    assert not markers.balanced_window


def test_caught_marker_error_still_invalidates_capture():
    markers, b = enabled()
    with pytest.raises(RuntimeError, match="measurement markers invalid"):
        with markers.measure():
            with markers.role("qwen"):
                with pytest.raises(RuntimeError, match="nested"):
                    with markers.role("qwen", graph=True):
                        pass
    assert all(not stack for stack in b.stacks.values())
    assert not markers.balanced_window


def test_workload_exception_pops_regions_and_remains_original():
    markers, b = enabled()
    with pytest.raises(ValueError, match="original workload failure"):
        with markers.measure():
            with markers.role("reader"):
                raise ValueError("original workload failure")
    assert all(not stack for stack in b.stacks.values())
    # Marker balance is intentionally not a workload-success/coverage check.
    assert markers.balanced_window


def test_one_window_per_enabled_helper():
    markers, b = enabled()
    with markers.measure():
        pass
    with pytest.raises(RuntimeError, match="single-use"):
        with markers.measure():
            pass
    assert labels(b) == [("push", WINDOW_LABEL), ("pop", WINDOW_LABEL)]
    assert not markers.balanced_window


def test_closing_window_with_worker_open_is_invalid():
    markers, b = enabled()
    worker_active, worker_leave = threading.Event(), threading.Event()
    def worker():
        with markers.role("reader"):
            worker_active.set()
            assert worker_leave.wait(2)
    thread = threading.Thread(target=worker)
    try:
        with pytest.raises(RuntimeError, match="worker role still open"):
            with markers.measure():
                thread.start()
                assert worker_active.wait(2)
    finally:
        worker_leave.set()
        thread.join(2)
    assert not thread.is_alive()
    assert labels(b)[2] == ("pop", WINDOW_LABEL)
    assert labels(b)[3] == ("pop", "openskydive.reader")
    assert not markers.balanced_window


def test_wrong_thread_close_does_not_pop_the_other_native_stack():
    markers, b = enabled()
    failures = []
    def close(ctx):
        try:
            ctx.__exit__(None, None, None)
        except BaseException as exc:
            failures.append(exc)
    with pytest.raises(RuntimeError, match="measurement on this NVTX stack"):
        with markers.measure():
            ctx = markers.role("reader")
            ctx.__enter__()
            thread = threading.Thread(target=close, args=(ctx,))
            thread.start()
            thread.join(2)
            assert not thread.is_alive()
            assert len(failures) == 1 and "another NVTX stack" in str(failures[0])
    # Fake backend only: neither role nor window was popped on a wrong stack.
    assert labels(b) == [("push", WINDOW_LABEL), ("push", "openskydive.reader")]
    assert not markers.balanced_window


@pytest.mark.parametrize("which", ["measure", "role"])
def test_backend_push_failure_does_not_imply_success(which):
    b = Backend()
    def push(label):
        if label == (WINDOW_LABEL if which == "measure" else "openskydive.qwen"):
            raise RuntimeError("backend push failed")
        return b.push(label)
    markers = RoleMarkers(push, b.pop)
    with pytest.raises(RuntimeError, match="backend push failed"):
        with markers.measure():
            with markers.role("qwen"):
                pass
    assert not markers.balanced_window
    assert all(not stack for stack in b.stacks.values())


def test_active_warmup_role_prevents_opening_measurement():
    markers, b = enabled()
    with markers.role("reader"):
        with pytest.raises(RuntimeError, match="unmarked host role"):
            with markers.measure():
                pass
    assert not b.events
    assert not markers.balanced_window


def test_native_stack_depth_mismatch_is_not_balanced():
    b = Backend()
    markers = RoleMarkers(b.push, lambda: b.pop() + 1)
    with pytest.raises(RuntimeError, match="depth mismatch"):
        with markers.measure():
            pass
    assert not markers.balanced_window


def test_backend_without_depth_still_checks_only_python_lifecycle():
    b = Backend()
    def push(label):
        b.push(label)
    def pop():
        b.pop()
    markers = RoleMarkers(push, pop)
    with markers.measure():
        with markers.role("qwen"):
            pass
    assert markers.balanced_window


def test_negative_push_depth_is_invalid():
    b = Backend()
    markers = RoleMarkers(lambda _: -1, b.pop)
    with pytest.raises(RuntimeError, match="invalid NVTX push depth"):
        with markers.measure():
            pass
    assert not b.events
    assert not markers.balanced_window


def test_backend_pop_failure_invalidates_capture():
    b = Backend()
    def pop():
        b.pop()
        raise RuntimeError("backend pop failed")
    markers = RoleMarkers(b.push, pop)
    with pytest.raises(RuntimeError, match="backend pop failed"):
        with markers.measure():
            with markers.role("qwen"):
                pass
    assert not markers.balanced_window
    assert all(not stack for stack in b.stacks.values())


@pytest.mark.parametrize("role,graph", [("wrong", False), ("reader", 1), (None, False)])
def test_invalid_labels_rejected_even_when_disabled(role, graph):
    with pytest.raises(ValueError, match="invalid role"):
        with RoleMarkers().role(role, graph=graph):
            pass
