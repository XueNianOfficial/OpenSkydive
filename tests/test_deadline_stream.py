"""Validate each scheduler against clocks independent of its implementation."""

import numpy as np
import pytest

from openskydive.flow import delivery as d
from openskydive.flow import delivery_model as dm
from openskydive.flow.deadline_stream import build


@pytest.fixture(scope="module")
def replay():
    _, x, _ = next(d.worlds())
    return d.visual(x, d.prior_runs()[0]), d.schedules()


def test_periodic_reproduces_boundary_on_all_archived_clocks(replay):
    obs, schedules = replay
    for tracks in schedules.values():
        data, times, sources = build(obs, tracks, "periodic")
        assert data.shape == obs.shape
        ends = np.arange(1, 129) * 16_000 - 1
        np.testing.assert_array_equal(times, np.broadcast_to(ends, (64, 128)))
        np.testing.assert_array_equal(data[:, :, 4:], obs[:, :, 4:])
        expected = dm.available(obs, tracks, "boundary", {})
        np.testing.assert_array_equal(data[:, :, :4], expected)
        stamps, _ = dm.delivered(obs, tracks)
        boundary = np.maximum.accumulate(obs[:, :, 11] * (ends - 15_999), axis=1)
        np.testing.assert_array_equal(sources, np.where(stamps >= boundary, stamps, -1))


def test_arrival_keeps_distinct_updates_and_consumes_each_command_once():
    x = np.zeros((4, 4, 12), np.float32)
    x[:, :, :4] = np.eye(4)
    x[:, :, 4:8] = np.eye(4)[::-1]
    x[:, 0, 8] = x[:, 1, 11] = x[:, 3, 10] = 1
    packets = [
        (5, 20),
        (7, 21),
        (6, 23),  # older source
        (7, 30),  # duplicate
        (10, 16_000),  # simultaneous with resume, fails the boundary
        (12, 16_002),  # strictly newer but still before resume
        (16_000, 16_004),
        (16_002, 16_004),  # collapse with preceding delivery
        (16_001, 16_004),
        (32_000, 48_000),  # simultaneous with revision
        (48_000, 64_000),  # outside horizon
    ]
    data, times, sources = build(x, [packets, []], "arrival")
    assert times[0].tolist() == [0, 20, 21, 16000, 16002, 16004, 48000]
    assert sources[0].tolist() == [-1, 5, 7, -1, -1, 16002, 32000]
    assert times[2].tolist() == [0, 16000, 48000, -1, -1, -1, -1]
    assert np.all(sources[2:] == -1) and not data[2:, 3:].any()
    assert not data[0, [0, 3, 4], :4].any()
    np.testing.assert_array_equal(data[0, -1, :4], x[0, 2, :4])
    np.testing.assert_array_equal(data[0, :, 4:8], x[0, times[0] // 16000, 4:8])
    np.testing.assert_array_equal(data[:, :, 8:].sum(axis=1), x[:, :, 8:].sum(axis=1))
    assert data[0, 3, 11] and data[0, -1, 10]


def test_arrival_matches_maximum_of_each_delivered_prefix(replay):
    obs, schedules = replay
    for tracks in schedules.values():
        data, times, sources = build(obs, tracks, "arrival")
        for i, row in enumerate(obs):
            packets = tracks[i // 2 % 8]
            commands = set(np.flatnonzero(row[:, 8:].any(axis=1)) * 16000)
            wakes = set(commands)
            high = -1
            for source, ready in packets:
                if ready < 128 * 16000 and source > high:
                    wakes.add(ready)
                    high = source
            valid = times[i] >= 0
            assert times[i, valid].tolist() == sorted(wakes)
            assert not data[i, ~valid].any() and np.all(sources[i, ~valid] == -1)
            assert np.all(times[i, ~valid] == -1)
            cutoff = 0
            for j, now in enumerate(sorted(wakes)):
                slot = now // 16000
                if now in commands and row[slot, 11]:
                    cutoff = now
                latest = max(
                    (s for s, t in packets if t <= now and s >= cutoff), default=-1
                )
                assert sources[i, j] == latest
                if latest < 0:
                    assert not data[i, j, :4].any()
                else:
                    assert np.array_equal(data[i, j, :4], row[latest // 16000, :4])
                assert np.array_equal(data[i, j, 4:8], row[slot, 4:8])
                assert bool(data[i, j, 8:].any()) == (now in commands)


@pytest.mark.parametrize("mode", ["periodic", "arrival"])
def test_future_packets_and_future_observations_cannot_change_prefix(replay, mode):
    obs, schedules = replay
    tracks = schedules["reordered"]
    full = build(obs, tracks, mode)
    for length in (1, 31, 79, 127):
        cutoff = length * 16000
        truncated = [[p for p in track if p[1] < cutoff] for track in tracks]
        short = build(obs[:, :length], truncated, mode)
        a = (full[1] >= 0) & (full[1] < cutoff)
        b = short[1] >= 0
        np.testing.assert_array_equal(a.sum(axis=1), b.sum(axis=1))
        for x, y in zip(full, short, strict=True):
            np.testing.assert_array_equal(x[a], y[b])


def test_bad_clocks_and_unbalanced_assignments_fail():
    x = np.zeros((2, 4, 12), np.float32)
    for packets in [[(2, 1)], [(0, 2), (1, 1)], [(-1, 0)], [(0, 1.5)]]:
        with pytest.raises(ValueError, match="noncausal"):
            build(x, [packets], "arrival")
    with pytest.raises(ValueError, match="unbalanced"):
        build(x, [[], []], "periodic")
    with pytest.raises(ValueError, match="scheduler"):
        build(x, [[]], "bad")
