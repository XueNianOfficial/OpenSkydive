"""Release the first eligible result per resume under a finite service budget."""


def propose(data, times, sources, actions, plans, horizon):
    """Suppress results invalidated by a raw command or end of stream.

    The fast invalidation path sees command timestamps, never a future label.
    Each job uses its own input snapshot even if newer pictures have arrived.
    """
    if len(plans) != len(times) or len(actions) != len(times):
        raise ValueError("unaligned episodes")
    proposals = []
    stale = 0
    pulses = data[:, :, 8:].any(axis=-1)
    for i, jobs in enumerate(plans):
        resume = None
        epoch = None
        stamps = times[i, pulses[i]]
        for k, (idx, start, finish) in enumerate(jobs):
            at = int(times[i, idx])
            if not 0 <= at <= start <= finish:
                raise ValueError("invalid job time")
            if pulses[i, idx]:
                resume = at if data[i, idx, 11] else None
                epoch = stamps.searchsorted(at, side="right")
            if resume is None:
                continue
            a = int(actions[i, k])
            if not 0 <= a <= 4:
                raise ValueError("invalid action")
            source = int(sources[i, idx])
            if not a or source < resume or not data[i, idx, a - 1]:
                continue
            if finish >= horizon or stamps.searchsorted(finish, side="right") != epoch:
                stale += 1
                continue
            proposals.append([i, resume, finish, source, a])
            resume = None
    return proposals, stale
