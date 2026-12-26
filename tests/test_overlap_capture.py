"""CPU-only schedule and marker tests for the opt-in Nsight workload."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from threading import get_native_id, local
from types import SimpleNamespace

import pytest
import torch

from openskydive.duplex.nvtx_roles import RoleMarkers
from openskydive.fastdecode.graph import Forward
from openskydive.navigation.routes import Template
from openskydive.overlap import DOCS, NSYS_OPTIONS, PHASES, SEEDS, TEXT, order
from openskydive.overlap.launch import command
from openskydive.overlap.run import (
    MeasuredGraph,
    NsightMarkers,
    TaggedReplay,
    Workers,
    concurrent,
    prompt,
)
from openskydive.paired import ROOT
from openskydive.paired.evidence import digest


def test_profile_scope_and_unprofiled_work_are_fixed():
    for path, h in DOCS.items():
        assert digest(ROOT / "research" / path) == h
    for mode in ("graph", "native"):
        control = command("comparison", mode)
        profile = command("comparison", mode, "nsys.exe")
        assert profile[:2] == ["nsys.exe", "profile"]
        assert profile[-len(control) - 1 : -1] == control
        assert profile[-1] == "--traced-process"
        assert "openskydive.overlap.supervise" in control
        assert all(flag in profile for flag in NSYS_OPTIONS)
        assert "--cuda-graph-trace=node:host-only" in profile
        assert "--cuda-trace-scope=process-tree" in profile
        assert "--capture-range=cudaProfilerApi" in profile
        assert "--trace=cuda,nvtx" in profile
        assert "--kill=false" in profile
        trial = order(mode, True)
        assert [r["phase"] for r in trial] == list(PHASES)
        assert all(r["seeds"] == list(SEEDS) and r["text"] == TEXT for r in trial)
        assert [{**r, "trace_requested": False} for r in trial] == order(mode, False)
    for key, mode in [("..", "graph"), ("a", "unknown"), ("../path", "native")]:
        with pytest.raises(ValueError):
            command(key, mode)


def fake_stack(events):
    stack = local()

    def push(label):
        if not hasattr(stack, "ranges"):
            stack.ranges = []
        stack.ranges.append(label)
        events.append(("push", get_native_id(), label))
        return len(stack.ranges) - 1

    def pop():
        events.append(("pop", get_native_id(), stack.ranges.pop()))
        return len(stack.ranges)

    return RoleMarkers(push, pop)


@pytest.mark.parametrize("value", [0, -1, -2, None, False])
def test_nsight_unreported_depth_requires_explicit_injected_sentinel(value):
    backend = NsightMarkers(
        SimpleNamespace(range_push=lambda _: value, range_pop=lambda: value)
    )
    markers = RoleMarkers(backend.push, backend.pop)
    if type(value) is not int or value < -1:
        with pytest.raises(RuntimeError, match="unexpected NVTX"), markers.measure():
            pass
        assert not markers.balanced_window
        return
    with markers.measure():
        pass
    assert markers.balanced_window
    assert backend.records == [
        [get_native_id(), "openskydive.measure", value],
        [get_native_id(), None, value],
    ]
    with pytest.raises(RuntimeError, match="inconsistent"):
        backend.record("another", 0 if value == -1 else -1)


def test_real_forward_proxy_tags_only_graph_submission():
    events = []
    m = fake_stack(events)

    def replay():
        assert events[-1] == ("push", get_native_id(), "openskydive.qwen.graph")

    graph = MeasuredGraph.__new__(MeasuredGraph)
    graph.markers = m
    graph.execution = "graph"
    graph.ids = []

    def unexpected():
        raise AssertionError("unexpected eager code")

    for name, key in (("prefill", 11), ("step", 19)):
        layer = Forward(unexpected)
        layer.result = torch.tensor([[key]])
        layer.graph = TaggedReplay(replay, m)
        setattr(graph, name, layer)
    with m.measure():
        assert graph._next(0) == 11
        assert graph._next(1) == 19
    assert graph.ids == [11, 19]
    assert [k for event, _, k in events if event == "push"] == [
        "openskydive.measure",
        "openskydive.qwen.graph",
        "openskydive.qwen",
        "openskydive.qwen.graph",
        "openskydive.qwen",
    ]
    assert m.balanced_window


@pytest.mark.parametrize("failure", [None, "reader", "qwen", "before_barrier", "enter"])
def test_real_worker_methods_stay_on_dedicated_threads_and_drain(monkeypatch, failure):
    events = []
    m = fake_stack(events)
    w = Workers.__new__(Workers)
    w.markers = m
    w.mode = "native"
    w.prompt = prompt(Template())
    w.language_stream = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: w.language_stream)

    def see(rgb):
        if failure == "reader":
            raise RuntimeError(failure)
        return rgb

    def generate(actual, limit, stop, check):
        assert actual == w.prompt and limit == 32 and stop is None and not check()
        if failure == "qwen":
            raise RuntimeError(failure)
        return "搜索|邮件", 3

    def bad_worker(timer):
        raise RuntimeError("before_barrier")

    w.vision = SimpleNamespace(see=see)
    w.decoder = SimpleNamespace(generate_stream_json=generate)
    if failure == "before_barrier":
        w.language = bad_worker

    @contextmanager
    def window():
        if failure == "enter":
            raise RuntimeError("enter")
        with m.measure():
            yield

    def drain():
        events.append(("drain", get_native_id(), None))

    with ThreadPoolExecutor(1) as r, ThreadPoolExecutor(1) as q:

        def run(context):
            return concurrent(w, (r, q), list(SEEDS), context, drain)

        if failure:
            with pytest.raises(RuntimeError, match=failure):
                run(window())
            if failure != "enter":
                assert events[-2:] == [
                    ("drain", get_native_id(), None),
                    ("pop", get_native_id(), "openskydive.measure"),
                ]
            return
        first = run(nullcontext())[0]
        second = run(nullcontext())[0]
        assert all(key == "drain" for key, _, _ in events)
        events.clear()
        timer, end, readings, reply = run(window())
    assert first.threads == second.threads == timer.threads
    assert len(set(timer.threads.values())) == 3
    assert timer.origin <= end
    assert [r["view"] for r in readings] == list(SEEDS)
    assert reply["raw"] == "搜索|邮件"
    assert events[0] == ("push", get_native_id(), "openskydive.measure")
    assert events[-2] == ("drain", get_native_id(), None)
    assert events[-1] == ("pop", get_native_id(), "openskydive.measure")
    for role, n in [("reader", 16), ("qwen", 1)]:
        for key in ["push", "pop"]:
            assert events.count((key, timer.threads[role], "openskydive." + role)) == n
    assert m.balanced_window
