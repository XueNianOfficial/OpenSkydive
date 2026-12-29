"""Variable target-reply delays, in microseconds on the simulation clock."""

import pytest

from openskydive.flow import target_probe as probe
from openskydive.flow.renewal import Frame

# Proposal at 2 ms, first cutoff at 8 ms, dispatch at 10 ms, timeout at 32 ms.
ITEM = (0, 0, 2000, 1000, 3)
SLOTS = (2000, 10000, 18000, 26000)


def simulate(delays, *, visible=(), stop=60000, first=0, frames=()):
    reads = []

    def read(draw, action):
        assert action == ITEM[-1]
        reads.append(draw)
        return draw in visible

    d = probe.decide(frames, ITEM, stop, read, first=first, delays=delays)
    return d, tuple(reads)


@pytest.mark.parametrize("first", [0, 2000])
def test_first_reply_must_reach_the_cutoff_without_backdating(first):
    delay = 6000 - first
    draw = 2000 + first
    on_time, _ = simulate((delay, 4000, 4000, 4000), first=first)
    late, _ = simulate((delay + 1, 4000, 4000, 4000), first=first)
    assert on_time.check == (draw, 8000, False)
    assert on_time.kind == "timeout"
    assert late.check == (1000, 2000, True)
    assert (late.kind, late.at, late.requests) == ("dispatch", 10000, (draw,))


def test_first_request_costs_one_even_if_cancelled_before_delivery():
    d, reads = simulate((16000, 4000, 4000, 4000), stop=9999)
    assert (d.kind, d.at, d.requests, reads) == ("cancel", None, (2000,), ())


def test_simultaneous_replies_are_merged_before_triggering_or_requesting():
    delays = (4000, 16000, 8000, 4000)
    # Both replies arrive at 26 ms. The newer negative defeats the older hit.
    d, reads = simulate(delays, visible=(10000,))
    assert (d.kind, d.candidate, d.requests) == ("timeout", None, SLOTS)
    assert sorted(reads) == list(SLOTS)
    # A still newer native source wins the same tie and prevents request four.
    frame = Frame(25000, 26000, (0, 0, 1, 0))
    d, reads = simulate(delays, frames=(frame,))
    assert d.candidate == (25000, 26000, True)
    assert (d.kind, d.at, d.requests) == ("retry", 34000, SLOTS[:3])
    assert sorted(reads) == list(SLOTS[:3])


def test_command_preempts_both_replies_and_the_next_request_on_a_tie():
    d, reads = simulate((4000, 16000, 8000, 4000), visible=(18000,), stop=26000)
    assert (d.kind, d.at, d.requests) == ("cancel", None, SLOTS[:3])
    assert reads == (2000,)


@pytest.mark.parametrize("stop, at", [(29999, None), (30000, None), (30001, 30000)])
def test_stale_negative_cannot_veto_but_command_can_cancel_in_tail(stop, at):
    d, reads = simulate((4000, 16000, 4000, 4000), visible=(18000,), stop=stop)
    assert d.requests == SLOTS[:3]
    assert reads == (2000, 18000, 10000)
    assert d.candidate == d.last == (18000, 22000, True)
    assert (d.kind, d.at) == ("cancel" if at is None else "retry", at)


@pytest.mark.parametrize("delay", [10000, 10001])
def test_inflight_negative_at_retry_cutoff_or_one_microsecond_late(delay):
    d, reads = simulate((4000, 12000, delay, 4000), visible=(10000,))
    assert d.requests == SLOTS[:3]
    assert d.candidate == (10000, 22000, True)
    if delay == 10000:
        assert reads == SLOTS[:3]
        assert d.last == (18000, 28000, False)
        assert (d.kind, d.at) == ("second_veto", None)
    else:
        assert reads == SLOTS[:2]
        assert d.last == d.candidate
        assert (d.kind, d.at) == ("retry", 30000)


@pytest.mark.parametrize(
    "delay, stop, kind, at",
    [
        (6000, 60000, "retry", 40000),
        (6001, 60000, "timeout", None),
        (6000, 32000, "cancel", None),
    ],
)
def test_last_response_at_wait_boundary(delay, stop, kind, at):
    d, reads = simulate((4000, 4000, 4000, delay), visible=(26000,), stop=stop)
    assert (d.kind, d.at, d.requests) == (kind, at, SLOTS)
    assert reads == (SLOTS if kind == "retry" else SLOTS[:3])


def test_wait_boundary_does_not_discard_an_inflight_retry_veto():
    d, reads = simulate((4000, 4000, 13000, 11000), visible=(18000,))
    assert reads == d.requests == SLOTS
    assert d.candidate == (18000, 31000, True)
    assert d.last == (26000, 37000, False)
    assert (d.kind, d.at) == ("second_veto", None)


@pytest.mark.parametrize(
    "first, delays",
    [
        (-1, (4000,) * 4),
        (6000, (4000,) * 4),
        (0, (4000,) * 3),
        (0, (4000, 0, 4000, 4000)),
        (0, (4000, 4000, -1, 4000)),
    ],
)
def test_invalid_timing_rejected_before_requests(first, delays):
    with pytest.raises(ValueError, match="timing"):
        simulate(delays, first=first)
