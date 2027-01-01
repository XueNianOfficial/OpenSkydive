from types import SimpleNamespace

import pytest

from openskydive.speech_intent.probe_fallback import guarded, summarize, triggers


def result(**kw):
    base = dict(raw="hold", multi="hold", conf90="hold", logits=[0., 1., 2., 0., 0., 0.],
                confidence=.98, scores={"multi": .95}, gates={"multi": True},
                error=None, fallback=None, elapsed_ns=123456)
    return {**base, **kw}


@pytest.mark.parametrize(("kwargs", "reasons"), [
    ({}, []),
    ({"logits": [2., 1.5, 0., 0., 0., 0.]}, ["top_two"]),
    ({"confidence": .88}, ["confidence"]),
    ({"confidence": .92, "scores": {"multi": .53}}, ["confidence", "permission"]),
    ({"scores": {"multi": .47}}, ["permission"]),
    ({"fallback": "different_tokens"}, ["different_tokens"]),
    ({"error": "blank"}, ["unsupported"]),
])
def test_fixed_trigger_intervals(kwargs, reasons):
    assert triggers(result(**kwargs), .5) == reasons


def test_true_wall_clock_and_avoiding_second_fallback(monkeypatch):
    from openskydive.speech_intent import probe_fallback
    ticks = iter([10, 999, 1010, 1300, 1400, 1700])
    monkeypatch.setattr(probe_fallback, "perf_counter_ns", lambda: next(ticks))
    calls = []
    native = SimpleNamespace(run=lambda t: calls.append(t) or result())
    graph = SimpleNamespace(run=lambda t: result(confidence=.9, multi="unsure", gates={"multi": False}))
    a = guarded("a", graph, native, .5)
    assert a["elapsed_ns"] == 989 and a["route"] == "rerun"
    graph.run = lambda t: result(fallback="different_tokens")
    b = guarded("b", graph, native, .5)
    assert b["route"] == "direct_native" and b["repeated"] is None
    graph.run = lambda t: result()
    c = guarded("c", graph, native, .5)
    assert c["route"] == "retain_graph" and calls == ["a"]
    ablation = summarize([{"native": result(), "graph": r} for r in (a, b, c)], "graph")
    assert ablation["ran_graph"] == 2
    assert ablation["before"]["action"] == 1 and ablation["after_graph"]["action"] == 0
    assert ablation["retention"] == 1/3
