"""Command generation, evidence freshness and timer ties in simulated microseconds."""

from random import Random

import numpy as np
import pytest

from openskydive.flow import precompute_gate as g

TABLE = [mask & 1 for mask in range(16)]
R = (10, -1, 0, 4, TABLE)
V = (13, 11, 1, 0, None)
C = (20, -1, 0, 3, None)


@pytest.mark.parametrize(
    "last,expected",
    [
        (C, []),  # new command at table readiness
        ((20, 18, 0, 0, None), []),  # simultaneous contradictory evidence
        ((21, 18, 0, 0, None), [[10, 20, 11, 1]]),
        ((20, 10, 0, 0, None), [[10, 20, 11, 1]]),  # stale resend
        ((20, 11, 0, 0, None), [[10, 20, 11, 1]]),  # duplicate stamp
        ((20, 18, 1, 0, None), [[10, 20, 18, 1]]),
    ],
)
def test_ready_joins_latest_prefix(last, expected):
    assert g.trigger([R, V, last], 10, 35)[0] == expected


def test_early_source_hidden_target_and_end():
    assert not g.trigger([R, (11, 9, 1, 0, None)], 0, 20)[0]
    assert not g.trigger([R, V], 10, 20)[0]
    assert g.trigger([R, V], 10, 21)[0] == [[10, 20, 11, 1]]
    assert not g.trigger([(0, 0, 2, 4, [1] * 16)], 0, 20)[0]
    assert g.trigger([(10, 10, 1, 4, TABLE), V], 0, 20)[0] == [[10, 10, 10, 1]]


def test_superseded_work_still_delays_next_table():
    items, waits, checks, hits, expired = g.trigger(
        [R, V, (14, -1, 0, 2, None), (16, 16, 1, 4, TABLE), (22, 19, 1, 0, None)],
        10,
        45,
    )
    assert items == [[16, 40, 19, 1]]
    assert waits == [0, 6, 14] and (checks, hits, expired) == (1, 1, 1)


def brute(events, service, horizon):
    # Independent tick-by-tick oracle with no event skipping.
    by_time = {e[0]: e for e in events}
    items = []
    busy = 0
    active = None
    for now in range(horizon):
        if now in by_time:
            _, t, bits, kind, table = by_time[now]
            if kind:
                busy = max(now, busy) + service
                active = table
                start = now
                stamp = -1
            if active and t > stamp:
                stamp = t
                mask = bits
        if active and now >= busy and stamp >= start:
            choice = active[mask]
            if choice and mask & (1 << (choice - 1)):
                items.append([start, now, stamp, choice])
                active = None
    return items


def test_randomized_matches_independent_tick_simulator():
    rng = Random(42901)
    for _ in range(300):
        timeline = []
        for t in sorted(rng.sample(range(80), 29)):
            event = rng.choice([0, 0, 0, 0, 1, 2, 3, 4, 4, 4])
            table = [rng.randrange(5) for _ in range(16)] if event == 4 else None
            timeline.append((t, rng.randint(-1, t), rng.randrange(16), event, table))
        cost = rng.randrange(11)
        assert g.trigger(timeline, cost, 80)[0] == brute(timeline, cost, 80)


@pytest.mark.parametrize(
    "event",
    [
        (10, 11, 1, 4, TABLE),
        (10, 10, 16, 4, TABLE),
        (10, 10, 0, 5, None),
        (10, 10, 1, 4, [5] * 16),
        (10, 10, 1, 4, [0]),
        (10, 10, 1, 0, TABLE),
        (10, 10, 1, 4, None),
        (10, 10, True, 4, TABLE),
        (True, 0, 0, 0, None),
    ],
)
def test_reject_bad_updates(event):
    with pytest.raises(ValueError):
        g.trigger([event], 0, 20)


def test_row_alignment_and_padding():
    frames = np.zeros((1, 3, 12))
    frames[0, 0, 11] = frames[0, 1, 0] = 1
    times = np.array([[0, 1, -1]])
    sources = np.array([[-1, 1, -1]])
    tables = np.zeros((1, 3, 16), np.uint8)
    tables[0, 0] = TABLE
    assert g.simulate(g.episodes(frames, times, sources, tables), 0)[0] == [
        [0, 0, 1, 1, 1]
    ]
    for bad in (times[:, 1:], times.astype(float), np.array([[0, -1, 1]])):
        with pytest.raises(ValueError):
            g.episodes(frames, bad, sources, tables)
    tables[0, 1] = TABLE
    with pytest.raises(ValueError):
        g.episodes(frames, times, sources, tables)
