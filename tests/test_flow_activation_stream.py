"""Event activation with untrained CPU GRUs and call counters."""

import numpy as np
import pytest
import torch

from openskydive.flow.activation_stream import MODES, ActivationStream
from openskydive.flow.resume_model import (
    BIND,
    INTERRUPT,
    RESUME,
    REVISE,
    ResumePolicy,
    ResumeStream,
)


@pytest.fixture
def net():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(51)
        return ResumePolicy(True).eval()


def frame(kind=0, visible=1, focus=0):
    x = torch.zeros(12, dtype=torch.float32)
    x[0] = visible
    x[4 + focus] = 1
    if kind:
        x[7 + kind] = 1
    return x


def test_full_matches_continuous_stream(net):
    plain = ResumeStream(net)
    full = ActivationStream(net, "full")
    for t, kind in enumerate((BIND, 0, 0, INTERRUPT, REVISE, RESUME, 0, 0)):
        x = frame(kind)
        expected = plain.step(x)
        result = full.step(x, np.int64(t), np.int64(t))
        assert result.shape == (5,) and torch.equal(result, expected)
        assert full.executed and not full.reused
        assert torch.equal(full.stream.fast, plain.fast)


def test_masked_and_skipped_match_all_states(net):
    masked, skip = [ActivationStream(net, k) for k in ("masked", "skip")]
    kinds = (BIND, 0, INTERRUPT, 0, INTERRUPT, REVISE, 0, RESUME, 0, RESUME, 0, 0)
    for t, kind in enumerate(kinds):
        x = frame(kind, visible=int(t != 10), focus=t % 4)
        a = masked.step(x, t, t)
        b = skip.step(x, t, t)
        assert torch.equal(a, b)
        assert masked.reused == skip.reused == (t in (1, 3, 6, 8))
        assert masked.executed and skip.executed != skip.reused
        for field in ("slow", "fast", "active"):
            assert torch.equal(
                getattr(masked.stream, field), getattr(skip.stream, field)
            )
        for p, q in zip(masked.stream.parents, skip.stream.parents, strict=True):
            assert torch.equal(p, q)
    assert not skip.stream.parents


@pytest.mark.parametrize("mode", MODES)
def test_call_counts_by_module_and_missing_sources(net, mode):
    stream = ActivationStream(net, mode)
    counts = []
    handles = [
        getattr(net, name).register_forward_hook(
            lambda module, args, output, key=name: counts.append(key)
        )
        for name in ("slow", "project", "fast", "head")
    ]
    try:
        # Only the second and last entries are eligible. No source on
        # either side blocks reuse, even when the visibility bits match.
        for t, s in enumerate((0, 0, -1, -1, 4, 5, 6)):
            x = frame({0: BIND, 5: INTERRUPT}.get(t, 0))
            stream.step(x, t, s)
            expected = (
                t
                in {
                    "full": (),
                    "masked": (1, 6),
                    "skip": (1, 6),
                    "blind": range(1, 7),
                    "ignore_command": (1, 5, 6),
                    "ignore_source": (1, 2, 3, 4, 6),
                }[mode]
            )
            assert stream.reused is expected
            assert stream.executed is (mode == "masked" or not expected)
    finally:
        for handle in handles:
            handle.remove()
    forwards = {
        "full": 7,
        "masked": 7,
        "skip": 5,
        "blind": 1,
        "ignore_command": 4,
        "ignore_source": 2,
    }[mode]
    assert counts.count("fast") == counts.count("head") == forwards
    assert (
        counts.count("slow")
        == counts.count("project")
        == (1 if mode in ("blind", "ignore_command") else 2)
    )
    assert len(stream.stream.parents) == (
        0 if mode in ("blind", "ignore_command") else 1
    )


@pytest.mark.parametrize("mode", ("skip", "masked", "blind"))
def test_caches_do_not_alias_input_or_output(net, mode):
    stream = ActivationStream(net, mode)
    buf = frame()
    first = stream.step(buf, 0, 0)
    expected = first.clone()
    first.fill_(float("nan"))
    buf[0] = 0
    second = stream.step(frame(), 1, 1)
    assert stream.reused and torch.equal(second, expected)
    second.zero_()
    assert torch.equal(stream.step(frame(), 2, 2), expected)
    stream.step(buf, 3, 3)
    assert not stream.reused


def test_invalid_inputs_cannot_advance_clock_or_reuse_cache(net):
    with pytest.raises(ValueError):
        ActivationStream(net, "other")
    stream = ActivationStream(net, "blind")
    stream.step(frame(), 0, -1)
    for now, source in ((0, 0), (-1, -1), (1, -2), (1, 2), (True, 0), (1, 0.0)):
        with pytest.raises(ValueError):
            stream.step(frame(), now, source)
    invalid = frame(BIND)
    invalid[9] = 1
    for x in (invalid, frame().double(), frame()[:10], frame()[None]):
        with pytest.raises(ValueError):
            stream.step(x, 1, 1)
    stream.step(frame(), 1, 1)
    assert stream.reused and not stream.executed


@pytest.mark.parametrize("mode", ["skip", "masked"])
def test_refresh_limit_tracks_last_accepted_state_not_last_delivery(net, mode):
    stream = ActivationStream(net, mode, max_reuse_us=16000)
    for now, src, expected in [
        (20, 5, 20),
        (15000, 99, 20),
        (16020, 500, 16020),
        (16021, 501, 16020),
    ]:
        stream.step(frame(), now, src)
        assert stream.reused == (now != expected) and stream.updated == expected
    stream.step(frame(REVISE), 16022, 502)
    assert not stream.reused and stream.updated == 16022
    with pytest.raises(ValueError):
        ActivationStream(net, mode, max_reuse_us=0)
