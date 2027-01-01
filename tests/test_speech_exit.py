from types import SimpleNamespace

import pytest
import torch

from openskydive.speech_exit.heads import (decision, exits, fit, one_layer, registration,
                                           score, summarize, thresholds)
from openskydive.speech_exit.segments import Segmented, timed
from openskydive.speech_intent.cache import PREFIX_WIDTH, Prompt
from openskydive.speech_intent.graph import Runner
from test_speech_graph import TinyRoot, message


def test_registered_symmetric_limits_and_strict_ties():
    registration()
    values = [1., .99, .91, .88, .77, .7, .7, .6, 1.]
    explicit = [True]*8 + [False]
    limits = thresholds(values, explicit)
    assert limits == {"strict": 1., "sensitivity": .7}
    assert not exits(1., 1.) and not exits(.7, .7)
    assert sum(exits(t, limits["sensitivity"]) for t in values[:-1]) == 5
    with pytest.raises(ValueError):
        thresholds([.2], [True])


def test_heads_receive_only_their_layer():
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(32, 3, 2, 5, generator=gen)
    view = one_layer(x[:, 0])
    x[:, 1:] = float("nan")
    assert view.stride(1) == 0 and torch.isfinite(view).all()
    fitted = fit(x[:, 0], (x[:, 0, 0, 0] >= 0).float(), 8)
    assert fitted["weight"].numel() == 10
    assert 0 <= score(fitted, x[0, 0]) <= 1


def test_no_early_authorization_and_partitioned_false_rejections():
    limits = {8: .5, 16: .5}
    assert decision({8: .51}, limits, "cancel") == (8, "unsure")
    assert decision({8: .5, 16: .9}, limits, "cancel") == (16, "unsure")
    assert decision({8: .5, 16: .5}, limits, "cancel") == (32, "cancel")
    rows = [
        dict(depth=8, label="hold", raw="unsure", full="unsure", decision="unsure"),
        dict(depth=16, label="hold", raw="hold", full="unsure", decision="unsure"),
        dict(depth=8, label="hold", raw="hold", full="hold", decision="unsure"),
        dict(depth=8, label="unsure", raw="cancel", full="cancel", decision="unsure"),
        dict(depth=32, label="hold", raw="hold", full="hold", decision="hold"),
    ]
    report = summarize(rows)
    assert report["changed"] == 2 and report["correct_explicit_lost"] == 1
    assert report["earlier_clear_rejections"] == 2 and report["new_clear_rejections"] == 1
    assert report["prior_multi_veto"] == report["prior_raw_unsure"] == 1
    assert report["removed_unapproved"] == 1
    assert report["by_depth"]["16"]["reached"] == 2
    assert report["by_depth"]["32"]["reached"] == 1
    with pytest.raises(ValueError, match="authorize"):
        summarize([{**rows[0], "decision": "hold"}])


def fixture_head():
    return dict(mean=torch.zeros(64), std=torch.ones(64), weight=torch.zeros(64),
                bias=torch.zeros(1), head="final")


@torch.inference_mode()
def test_segment_boundaries_reset_and_fallback_use_real_cpu_decoder_layers():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    handles = []
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(740511)
            net = SimpleNamespace(model=TinyRoot().eval(), letters=torch.arange(6))
        small, long = message(243), message(315, 6)
        prefix = small.ids[:PREFIX_WIDTH]
        full = Runner(net, prefix)
        expected, _ = full.run(small)
        limits = {8: .5, 16: .5}
        runner = Segmented(net, prefix, {8: fixture_head(), 16: fixture_head()}, limits)
        order = []

        def counter(i):
            def trace(layer, inputs, result):
                order.append(i)
            return trace

        for i, layer in enumerate(net.model.model.language_model.layers):
            handles.append(layer.register_forward_hook(counter(i)))
        actual, reason = runner.run(small)
        assert reason is None and order == list(range(32))
        assert torch.equal(expected.features, actual.features) and expected.logits == actual.logits

        def request(_):
            output, _ = runner.run(long)
            return {"multi": output.prediction, "error": None, "fallback": None}

        service = SimpleNamespace(runner=runner, run=request)
        for stop in (8, 16):
            order.clear()
            limits[stop] = .49
            outcome = timed(service, "dummy", allow_exit=True)
            assert order == list(range(stop))
            assert outcome["decision"] == "unsure" and outcome["depth"] == stop
            assert not any(outcome["answer"]["authorized"].values())
            assert outcome["answer"]["logits"] is None
            assert all(torch.equal(a, b) for a, b in zip(runner.template.live.buffers,
                                                         runner.template._snapshot, strict=True))
            limits[stop] = .5
        order.clear()
        post_exit, _ = runner.run(small)
        assert torch.equal(post_exit.features, expected.features) and post_exit.logits == expected.logits
        assert order == list(range(32))

        limits[8] = .49
        for p, reason in ((message(321), "over_graph_width"),
                          (Prompt((0,)+small.ids[1:], small.user_end), "different_tokens"),
                          (Prompt(small.ids, 180), "readout_inside_prefix")):
            order.clear()
            fallback, actual_reason = runner.run(p)
            assert actual_reason == reason and fallback.features.shape == (3, 2, 32)
            assert order == list(range(32)) and not runner.scores
        order.clear()
        forced = timed(service, "dummy", allow_exit=False)
        assert order == list(range(32)) and forced["depth"] == 32
    finally:
        for h in handles:
            h.remove()
        torch.set_num_threads(old)
