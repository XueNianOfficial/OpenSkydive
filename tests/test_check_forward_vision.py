"""Manufactured stamps, small arrays and fake encodes. No online inputs."""

import asyncio
from itertools import product
from types import SimpleNamespace

import pytest

from openskydive.check_forward.cost import candidates
from openskydive.check_forward.marker import Marker, blockers
from openskydive.check_forward.provenance import VisionAudit, classify, reasons


@pytest.mark.parametrize(
    "at,expected",
    [
        (9, "idle"),
        (10, "tie"),
        (11, "check"),
        (19, "check"),
        (20, "tie"),
        (21, "risk"),
        (29, "risk"),
        (30, "tie"),
        (31, "idle"),
        (35, "closed"),
        (36, "closed"),
    ],
)
def test_strictly_prior_mark(at, expected):
    marker = Marker()
    before = [{"start": 10, "exit": 30, "minimum": 4, "id": 0, "after": 3}]
    published = [(20, 4, 6)]
    if at >= 10:
        marker.enter(10, 0, 3, 4)
    if at >= 20:
        marker.publish(20, 4, 6)
    if at >= 30:
        marker.leave(30, 0)
    if at >= 35:
        marker.close(35)
    point = marker.probe(at, 5, 8)
    assert (point["category"], point["call"], point["prior"]) == classify(
        before, published, 35, at, 5, 8
    )
    assert point["category"] == expected
    if at == 20:
        assert point["prior"] is None
    if at == 30:
        assert point["call"] == 0


def test_same_stamp_batch_never_uses_new_state():
    m = Marker()
    m.enter(1, 0, 1, 5)
    m.publish(2, 3, 1)
    m.leave(3, 0)
    m.publish(3, 6, 2)
    m.enter(3, 1, 1, 6)
    assert m.probe(3, 7, 2) == {
        "entry": 3,
        "entry_seq": 7,
        "capture_start": 2,
        "category": "tie",
        "prior": 3,
        "call": 0,
    }
    now = m.probe(4, 7, 2)
    assert (now["category"], now["prior"], now["call"]) == ("risk", 6, 1)
    m.leave(5, 1)
    m.close(5)
    assert m.probe(5, 7, 2)["category"] == "closed"
    with pytest.raises(ValueError):
        m.publish(6, 7, 4)


@pytest.mark.parametrize(
    "minimum,seq,start,source,source_start,category",
    [
        (0, 5, 7, 4, 5, "read"),
        (4, 4, 7, 3, 6, "early"),
        (4, 5, 4, 2, 4, "early"),
        (4, 5, 5, 4, 5, "risk"),
        (4, 6, 6, 5, 5, "check"),
        (4, 5, 7, 4, 4, "check"),
    ],
)
def test_risk_requires_recent_old_source(
    minimum, seq, start, source, source_start, category
):
    m = Marker()
    m.enter(10, 0, 5, minimum)
    m.publish(11, source, source_start)
    assert m.probe(12, seq, start)["category"] == category


def setup():
    return (
        {"category": "risk", "prior": 4, "call": 0, "entry_seq": 5, "capture_start": 6},
        {"changed": False, "source": 4, "encoded": 7, "fresh": 7, "boundary": 6},
    )


@pytest.mark.parametrize("changed", [False, True, None])
@pytest.mark.parametrize("waiting", [None, 0, 1])
@pytest.mark.parametrize("fresh", [6, 7])
def test_gate_product(changed, waiting, fresh):
    for valid, same, closed, stale, old, risk in product((False, True), repeat=6):
        marker, cache = setup()
        marker["category"] = "risk" if risk else "check"
        cache.update(
            changed=changed,
            fresh=fresh,
            boundary=8 if stale else 6,
            source=3 if old else 4,
        )
        args = (marker, cache, waiting, valid, 5 if same else 6, closed)
        found = blockers(*args)
        assert found == reasons(*args)
        assert bool(found) is not (
            changed is False
            and waiting == 0
            and fresh == 7
            and valid
            and same
            and not closed
            and not stale
            and not old
            and risk
        )


@pytest.mark.parametrize("arm", ("C", "F"))
@pytest.mark.parametrize(
    "condition",
    (
        "eligible",
        "changed",
        "newer",
        "different",
        "obsolete",
        "revoked_at_handoff",
        "forced_refresh",
        "generation",
    ),
)
def test_one_pixel_gate_and_no_speculative_cache(monkeypatch, arm, condition):
    from openskydive.check_forward import eyes

    candidate = eyes.StudyEyes.__new__(eyes.StudyEyes)
    candidate.arm = arm
    marker, _ = setup()
    frame = SimpleNamespace(seq=5, rgb=object())
    candidate.feed = SimpleNamespace(
        latest=SimpleNamespace(seq=6) if condition == "newer" else frame
    )
    candidate.active_call = {"request": 2, "id": 1 if condition == "different" else 0}
    candidate._last_view = candidate._last_encoded_rgb = object()
    candidate._source_seq, candidate._source_start = 4, 0.000000005
    candidate._encoded_generation = 7
    candidate._fresh_generation = 8 if condition == "generation" else 7
    candidate._force_fresh = condition == "forced_refresh"
    candidate._fresh_after = 0.000000003
    candidate._check_passive_feed = lambda **kw: None
    candidate._priority_reason = lambda f: None
    candidate.journal = SimpleNamespace(at=lambda seconds: round(seconds * 1000, 6))
    candidate.mode = SimpleNamespace(
        priority_vision=False, delta_gate=True, delta_threshold=0.2
    )
    candidate.llm_active = SimpleNamespace(is_set=lambda: False)
    candidate.closing = False
    candidate.cache_hits = candidate.total_observations = 0
    candidate.cached_timestamps = []
    comparisons, forwards, checks = [], [], []

    def allowed(point, **fields):
        checks.append(point)
        assert fields["entry_seq"] == 5
        return condition != "obsolete" and not (
            point == "handoff" and condition == "revoked_at_handoff"
        )

    candidate.ledger = SimpleNamespace(
        entries=[marker],
        owner=SimpleNamespace(request=2),
        allowed=allowed,
        now=lambda: 11,
    )

    def fake_gate(last, rgb, **kwargs):
        comparisons.append((last, rgb))
        return condition == "changed", 0.0

    async def original(self, chosen, allow_cache=True):
        assert not allow_cache and chosen is frame and not self.cache_hits
        forwards.append(chosen.seq)
        marker["submit_end"] = 15
        return SimpleNamespace(cached=False, frame=chosen, delta_l1=255.0)

    monkeypatch.setattr(eyes, "frame_delta_fast", fake_gate)
    monkeypatch.setattr(eyes.DuplexEyes, "encode", original)
    result = asyncio.run(eyes.CacheGate.encode(candidate, frame))
    eligible = condition == "eligible"
    forced = eligible and arm == "F"
    original_real = condition in ("changed", "forced_refresh", "generation")
    assert len(comparisons) == int(condition not in ("forced_refresh", "generation"))
    assert marker["eligible"] is eligible and marker["forced"] is forced
    assert result.cached is (not (forced or original_real))
    assert len(forwards) == int(forced or original_real)
    assert len(candidate.cached_timestamps) + len(forwards) == 1
    assert checks == (
        ["reuse", "handoff"]
        if condition in ("eligible", "revoked_at_handoff")
        else ["reuse"]
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "bad_source",
        "cache",
        "unpublished",
        "generation",
        "closing",
        "nonlatest",
        "early",
        "wrong_owner",
        "wrong_floor",
        "valid",
    ],
)
def test_actual_read_requires_publication_identity(mutation):
    r = VisionAudit.__new__(VisionAudit)
    r.stamps, r.floors = [11], [0, 10]
    r.closing = 99
    r.frames = {1: {}, 2: {"frame_start": 0.000015}, 3: {}}
    o = {
        "seq": 2,
        "source": 2,
        "reason": "normal",
        "published_at": 0.000020,
        "generation": 1,
        "signal_generation": 1,
        "source_start": 0.000015,
    }
    r.observations = {2: o}
    r.published, r.uses, r.rejections = [(20, 2)], {}, {}
    q = {"start": 14, "exit": 24, "after": 12, "minimum": 1, "id": 9}
    record = {
        "start": 0.000014,
        "end": 0.000024,
        "after": 0.000012,
        "generation": 1,
        "boundary": 0.000012,
        "seq": 2,
        "source": 2,
        "min_seq": 1,
    }
    if mutation == "bad_source":
        o["source"] = 1
    elif mutation == "cache":
        o["reason"] = "cache"
    elif mutation == "unpublished":
        r.published = []
    elif mutation == "generation":
        o["signal_generation"] = 0
    elif mutation == "closing":
        r.closing = 24
    elif mutation == "nonlatest":
        r.published.append((23, 3))
    elif mutation == "early":
        o["source_start"] = 0.000011
    elif mutation == "wrong_owner":
        q["start"] = 15
    elif mutation == "wrong_floor":
        record["boundary"] = 0.000010
    else:
        r.read(q, record, False)
        assert r.uses == {2: 9}
    with pytest.raises(ValueError):
        r.read(q, record, False)


@pytest.mark.parametrize(
    "published,used,gap,strict",
    [
        (True, True, False, True),
        (True, False, False, False),
        (False, False, True, False),
    ],
)
def test_eligible_before_call_and_gap(published, used, gap, strict):
    frames = {
        k: {"seq": k, "frame_start": (10 * k) / 1e6, "frame_end": (10 * k + 5) / 1e6}
        for k in range(1, 6)
    }
    q = {
        "minimum": 1,
        "after": 20,
        "start": 30,
        "exit": 38,
        "id": 0,
        "action": 9,
        "check": 1,
        "purpose": "verify",
        "disposition": "available" if used else "aborted",
    }
    if used:
        q["source"] = 2
    o = {"source": 2, "generation": 0, "signal_generation": 0, "source_start": 0.000020}
    if published:
        o["published_at"] = 0.000028
    vision = SimpleNamespace(
        frames=frames,
        frame_ends=[15, 25, 35, 45, 55],
        observations={2: o},
        generation=lambda at: 0,
        floors=[0],
        closing=50,
        reads=[{"valid": used, "strict": strict}],
    )
    w = candidates(q, vision, {1, 2, 3, 5})
    assert (w["first"], w["first_after"], w["changes"]) == (2, 3, [2, 3])
    assert w["gap"] is gap and w["strict"] is strict
    assert w["published_not_used"] is (published and not used)


@pytest.mark.parametrize(
    "count,amplitude,sparse",
    [
        (4, 12, True),
        (5, 12, True),
        (4, 12, False),
        (5, 12, False),
        (5, 11, False),
        (0, 0, True),
    ],
)
def test_pixel_gate_uses_strict_count_and_full_resolution(count, amplitude, sparse):
    import numpy as np

    from openskydive.check_forward.numerics import difference
    from openskydive.duplex.streams import frame_delta_fast

    a = np.zeros((120, 120, 3), dtype=np.uint8)
    b = a.copy()
    b[0 if sparse else 1, 0 : 4 * count : 4, 0] = amplitude
    assert difference(a, b) == frame_delta_fast(a, b)
    assert difference(a, b)[0] is (count > 4 and amplitude >= 12)
