"""Causal boundaries for the 4 ms selected-object request experiment."""

from itertools import product

import pytest

from openskydive.flow import absence_memory as old
from openskydive.flow import target_probe as probe
from openskydive.flow.renewal import Frame

# Source 3 ms, proposal 10 ms, last reversible instant 16 ms, issue 18 ms.
ITEM = (0, 1000, 10000, 3000, 3)
ON = (0, 0, 1, 0)
OFF = (1, 1, 0, 1)
VETO = Frame(12000, 16000, OFF)


def simulate(frames=(), *, visible=(), stop=60000):
    reads = []

    def read(draw, action):
        assert action == ITEM[-1]
        reads.append(draw)
        return draw in visible

    result = probe.decide(tuple(old.merged(frames)), ITEM, stop, read)
    assert tuple(reads) == tuple(t for t in result.requests if t + 4000 < stop)
    return result


def test_acceleration_keeps_native_early_arrivals_and_reorders_delayed_sources():
    tracks = [[(5500, 6700), (3500, 7100), (1000, 80000)], []]
    assert probe.accelerate(tracks) == [
        [(1000, 5000), (5500, 6700), (3500, 7100)],
        [],
    ]
    assert tracks[0][-1] == (1000, 80000)


def test_only_selected_bit_can_veto_or_restore():
    def run(on, off):
        return simulate([Frame(13000, 16000, off), Frame(18500, 20000, on)])

    d = run(ON, OFF)
    assert d == run((1, 1, 1, 1), (0, 0, 0, 0))
    assert d.check == (13000, 16000, False)
    assert d.candidate == d.last == (18500, 20000, True)
    assert (d.kind, d.at, d.requests) == ("retry", 28000, (12000, 18000))


def test_does_not_read_other_objects_or_post_command_evidence():
    class Selected:
        def __getitem__(self, index):
            assert index == 2
            return 0

    class Unavailable:
        def __getitem__(self, index):
            pytest.fail("command should preempt the observation")

    d = simulate(
        [Frame(14500, 16000, Selected()), Frame(21000, 22000, Unavailable())],
        stop=22000,
    )
    assert d.check == (14500, 16000, False)
    assert (d.kind, d.requests) == ("cancel", (12000, 18000))


@pytest.mark.parametrize(
    "delivery, expected", [(16000, "timeout"), (16001, "dispatch")]
)
def test_message_at_tail_boundary_and_one_microsecond_later(delivery, expected):
    d = simulate([Frame(14500, delivery, OFF)], visible=(12000,))
    assert d.kind == expected
    if delivery == 16001:
        assert (d.at, d.requests, d.check) == (18000, (12000,), (12000, 16000, True))


def test_late_old_delivery_cannot_displace_a_fresher_native_or_probe_source():
    # Native clock alone is monotone after merging. Probe and native streams
    # can still arrive out of source order in either direction.
    d = simulate([Frame(11000, 16000, OFF)], visible=(12000,))
    assert d.check == (12000, 16000, True)
    assert (d.kind, d.at) == ("dispatch", 18000)
    d = simulate([Frame(14000, 15000, ON)])
    assert d.check == (14000, 15000, True)
    assert (d.kind, d.at) == ("dispatch", 18000)
    d = simulate([Frame(17000, 23000, OFF)], visible=(18000,))
    assert d.last == (18000, 22000, True)
    assert (d.kind, d.at) == ("retry", 30000)


@pytest.mark.parametrize(
    "stop, requests, check",
    [
        (12000, (), None),
        (16000, (12000,), None),
        (18000, (12000,), (12000, 16000, False)),
        (22000, (12000, 18000), (12000, 16000, False)),
        (26000, (12000, 18000), (12000, 16000, False)),
        (40000, (12000, 18000, 26000, 34000), (12000, 16000, False)),
    ],
)
def test_command_beats_new_request_delivery_and_timeout(stop, requests, check):
    d = simulate(stop=stop)
    assert (d.kind, d.at, d.requests, d.check) == ("cancel", None, requests, check)


@pytest.mark.parametrize("draw, due", [(12000, 18000), (18000, 30000), (34000, 46000)])
def test_same_goal_command_beats_both_dispatches_on_ties(draw, due):
    cancelled = simulate(visible=(draw,), stop=due)
    allowed = simulate(visible=(draw,), stop=due + 1)
    assert cancelled.requests == allowed.requests
    assert (cancelled.kind, cancelled.at) == ("cancel", None)
    assert allowed.kind == ("dispatch" if draw == 12000 else "retry")
    assert allowed.at == due


@pytest.mark.parametrize(
    "draw, requests",
    [
        (18000, (12000, 18000)),
        (26000, (12000, 18000, 26000)),
        (34000, (12000, 18000, 26000, 34000)),
    ],
)
def test_recheck_stops_requests_and_costs_service_plus_dispatch_delay(draw, requests):
    d = simulate(visible=(draw,))
    assert (d.kind, d.requests) == ("retry", requests)
    assert d.candidate == (draw, draw + 4000, True)
    assert d.at == draw + 4000 + 8000


def test_pending_reply_can_veto_once_without_starting_a_second_retry():
    # A request drawn at 26 ms is outstanding when a 25 ms frame arrives.
    # Its negative answer arrives before the last look at 33 ms.
    d = simulate([Frame(25000, 27000, ON), Frame(33500, 34000, ON)])
    assert d.requests == (12000, 18000, 26000)
    assert d.candidate == (25000, 27000, True)
    assert d.last == (26000, 30000, False)
    assert (d.kind, d.at) == ("second_veto", None)


def test_only_a_post_issue_source_delivered_within_wait_can_trigger_retry():
    stale = Frame(17999, 20000, ON)
    d = simulate([stale, Frame(18000, 40000, ON)])
    assert (d.kind, d.at) == ("timeout", None)  # 34 ms probe supersedes both.
    d = simulate([stale, Frame(35000, 40000, ON)])
    assert (d.kind, d.at) == ("retry", 48000)
    d = simulate([stale, Frame(35000, 40001, ON)])
    assert (d.kind, d.at) == ("timeout", None)


def test_no_extra_signal_matches_existing_always_retry_on_merged_streams():
    for veto, refresh, later, stop in product(
        (None, VETO, Frame(12000, 16001, OFF)),
        (None, Frame(18000, 18000, ON), Frame(18000, 40000, ON)),
        (None, Frame(23000, 24000, OFF), Frame(23000, 24001, OFF)),
        (16000, 18000, 18001, 26000, 26001, 40000, 50000),
    ):
        frames = tuple(old.merged(f for f in (veto, refresh, later) if f))
        check = old.inspect(frames, [1000, stop], ITEM, stop)
        if stop <= 18000:
            expected = ("cancel", None)
        elif old.hold(check, 3, "always"):
            expected = old.retry(frames, ITEM, stop)
        else:
            expected = ("dispatch", 18000)
        actual = probe.decide(frames, ITEM, stop)
        assert not actual.requests
        assert (actual.kind, actual.at) == expected


def test_reject_inconsistent_clock_and_action():
    with pytest.raises(ValueError, match="future"):
        probe.decide([Frame(16001, 16000, OFF)], ITEM, 60000)
    for source, action in [(999, 3), (10001, 3), (3000, 0), (3000, 5)]:
        with pytest.raises(ValueError, match="proposal"):
            probe.decide([], (*ITEM[:3], source, action), 60000)
