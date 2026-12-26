"""Causal scheduler for periodic or arrival-driven Flow replay, in microseconds."""

import numpy as np

from .delivery_model import STEP


def _timeline(track, horizon):
    """Record only changes to the running maximum source, coalescing ties."""
    previous = -1
    ready = []
    sources = []
    for source, at in track:
        if (
            type(source) is not int
            or type(at) is not int
            or not 0 <= source <= at
            or at < previous
        ):
            raise ValueError("noncausal video delivery")
        previous = at
        if at >= horizon or (sources and source <= sources[-1]):
            continue
        if ready and ready[-1] == at:
            sources[-1] = source
        else:
            ready.append(at)
            sources.append(source)
    # Index zero is used before the first delivery.
    return np.asarray(ready, dtype=np.int64), np.asarray([-1, *sources], dtype=np.int64)


def build(obs, tracks, mode):
    """Return observations, decision times and eligible source times, padded per batch.

    Periodic decisions consume the command in the same slot. Arrival decisions
    consume commands at the slot start. A simultaneous delivery is visible in
    that same decision, subject to the newly updated resume boundary.
    """
    if mode not in ("periodic", "arrival"):
        raise ValueError("unknown scheduler")
    if obs.ndim != 3 or obs.shape[-1] != 12:
        raise ValueError("expected [episodes, slots, 12]")
    n, length = obs.shape[:2]
    if not n or not length or not len(tracks) or n % (2 * len(tracks)):
        raise ValueError("unbalanced schedule assignment")
    clocks = [_timeline(track, length * STEP) for track in tracks]
    starts = np.arange(length, dtype=np.int64) * STEP
    periodic = starts + STEP - 1
    cutoffs = np.maximum.accumulate(np.where(obs[:, :, 11] > 0, starts, 0), axis=1)
    pulses = obs[:, :, 8:].any(axis=-1)
    rows = []
    for i in range(n):
        ready, stamps = clocks[i // 2 % len(tracks)]
        if mode == "periodic":
            now = periodic
        else:
            now = np.union1d(starts[pulses[i]], ready)
        slots = now // STEP
        # At each decision use the prefix ending at (and including) now.
        count = np.searchsorted(ready, now, side="right")
        source = stamps[count]
        received = count > 0
        pending = count < len(ready)
        if (
            np.any(np.diff(now) <= 0)
            or np.any(source > now)
            or np.any(ready[count[received] - 1] > now[received])
            or np.any(ready[count[pending]] <= now[pending])
        ):
            raise ValueError("noncausal decision prefix")
        valid = source >= cutoffs[i, slots]
        row = np.zeros((len(now), 12), dtype=obs.dtype)
        row[valid, :4] = obs[i, source[valid] // STEP, :4]
        row[:, 4:8] = obs[i, slots, 4:8]
        commands = pulses[i, slots]
        if mode == "arrival":
            commands &= now == starts[slots]
        row[commands, 8:] = obs[i, slots[commands], 8:]
        rows.append((row, now, np.where(valid, source, -1)))

    width = max(len(now) for _, now, _ in rows)
    data = np.zeros((n, width, 12), dtype=obs.dtype)
    times = np.full((n, width), -1, dtype=np.int64)
    sources = np.full_like(times, -1)
    for i, (row, now, source) in enumerate(rows):
        size = len(now)
        data[i, :size] = row
        times[i, :size] = now
        sources[i, :size] = source
    return data, times, sources
