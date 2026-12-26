"""Join a serialized command compiler and an independent latest-picture path."""

import numpy as np

from .deadline_score import _ms
from .delivery_trace import HORIZON_US


def _integer(x):
    if type(x) is not int:
        raise ValueError("expected integer microseconds or indices")
    return x


def trigger(events, service, horizon):
    """Stream one episode. The table is private until its command finishes.

    Each record is (arrival, source, mask, event kind, action table or None).
    A simultaneous command and picture update precede the ready timer.
    No lookahead into the next record's contents is needed by a timer.
    """
    if _integer(service) < 0 or _integer(horizon) <= 0:
        raise ValueError("invalid duration")
    previous = -1
    free = 0
    resume = None
    source = -1
    mask = 0
    ready = 0
    table = None
    proposals = []
    waits = []
    checks = 0
    ready_hits = 0
    invalidated = 0

    def lookup(at):
        nonlocal resume, checks, ready_hits
        if resume is None or at < ready or source < resume:
            return
        checks += 1
        a = table[mask]
        if a and mask & (1 << (a - 1)):
            proposals.append([resume, at, source, a])
            ready_hits += int(at == ready)
            resume = None

    for at, stamp, bits, event, options in events:
        if not previous < _integer(at) < horizon or not -1 <= _integer(stamp) <= at:
            raise ValueError("invalid update chronology")
        if _integer(bits) not in range(16) or _integer(event) not in range(5):
            raise ValueError("bad mask or event")
        if event == 4:
            if (
                not isinstance(options, list)
                or len(options) != 16
                or any(type(v) is not int or not 0 <= v <= 4 for v in options)
            ):
                raise ValueError("invalid action table")
        elif options is not None:
            raise ValueError("unexpected table")
        if previous < ready < at:
            lookup(ready)
        # An arriving command invalidates the previous generation immediately.
        # Its work still occupies the compiler, even across invalidations.
        if event:
            invalidated += int(resume is not None and ready >= at)
            start = max(at, free)
            waits.append(start - at)
            free = start + service
            resume = at if event == 4 else None
            ready = free
            table = options
            source = -1
            mask = 0
        changed = stamp > source
        if changed:
            source, mask = stamp, bits
        if changed or at == ready:
            lookup(at)
        previous = at
    if previous < ready < horizon:
        lookup(ready)
    invalidated += int(resume is not None and ready >= horizon)
    return proposals, waits, checks, ready_hits, invalidated


def episodes(data, times, sources, tables):
    """Strip focus after compiling. Omit padding and never read task labels."""
    if (
        times.ndim != 2
        or data.shape != (*times.shape, 12)
        or sources.shape != times.shape
        or tables.shape != (*times.shape, 16)
        or tables.dtype != np.uint8
        or times.dtype.kind != "i"
        or sources.dtype.kind != "i"
    ):
        raise ValueError("unaligned observations")
    visible = data[:, :, :4]
    pulses = data[:, :, 8:]
    if (
        not np.isin(visible, [0, 1]).all()
        or not np.isin(pulses, [0, 1]).all()
        or (pulses.sum(-1) > 1).any()
        or (tables[pulses[:, :, 3] == 0] != 0).any()
        or (times < -1).any()
        or (np.diff((times >= 0).astype(np.int8), axis=1) > 0).any()
        or pulses[times < 0].any()
    ):
        raise ValueError("invalid evidence or pulse")
    kinds = (pulses @ [1, 2, 3, 4]).astype(int)
    masks = (visible @ [1, 2, 4, 8]).astype(int)
    result = []
    for i, n in enumerate((times >= 0).sum(1)):
        row = []
        for j in range(n):
            kind = int(kinds[i, j])
            row.append(
                (
                    int(times[i, j]),
                    int(sources[i, j]),
                    int(masks[i, j]),
                    kind,
                    tables[i, j].tolist() if kind == 4 else None,
                )
            )
        result.append(row)
    return result


def simulate(rows, service, horizon=HORIZON_US):
    samples = []
    proposals = []
    checks = ready_hits = invalidated = 0
    for i, row in enumerate(rows):
        items, waits, n, hits, stale = trigger(row, service, horizon)
        proposals.extend([[i, *item] for item in items])
        samples.extend(waits)
        checks += n
        ready_hits += hits
        invalidated += stale
    return proposals, {
        "commands": len(samples),
        "queued_commands": sum(t > 0 for t in samples),
        "command_wait_ms": _ms(samples),
        "reads": checks,
        "on_ready": ready_hits,
        "expired_tables": invalidated,
        "source_to_lookup_ms": _ms([p - s for _, _, p, s, _ in proposals]),
    }
