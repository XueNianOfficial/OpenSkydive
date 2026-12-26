"""Offline one-shot scoring at simulated dispatch, without executing an action."""

import numpy as np

STEP_US = 16_000


def _integer(value):
    if type(value) is int or isinstance(value, np.integer):
        return int(value)
    raise ValueError("expected integer proposal fields and dispatch lag")


def _windows(x, y):
    if (
        x.ndim != 3
        or x.shape[-1] != 12
        or x.shape[:2] != y.shape
        or y.dtype.kind not in "iu"
        or not np.isin(y, range(5)).all()
    ):
        raise ValueError("expected aligned observations and integer labels 0..4")
    pulses = x[:, :, 8:]
    if not np.isin(pulses, (0, 1)).all() or (pulses.sum(-1) > 1).any():
        raise ValueError("expected at most one command per slot")
    windows = {}
    for episode, row in enumerate(pulses):
        commands = np.flatnonzero(row.any(-1)).tolist()
        for j, start in enumerate(commands):
            if not row[start, 3]:
                continue
            stop = commands[j + 1] if j + 1 < len(commands) else len(row)
            on = np.flatnonzero(y[episode, start:stop])
            first = (start + int(on[0])) * STEP_US if on.size else None
            windows[episode, start * STEP_US] = stop * STEP_US, first
    return windows


def _ms(samples):
    if not samples:
        return [None, None]
    return [round(float(t) / 1000, 6) for t in np.percentile(samples, [50, 95])]


def score(x, y, proposals, lag_us=8000):
    """Score at most one proposal per resume, on half-open command windows.

    Each row is [episode, resume_us, proposal_us, source_us, action]. A late
    dispatch is cancelled even if the new command asks for the same target.
    Misses count all unsuccessful windows with an opportunity, including
    premature, incorrect, cancelled and absent proposals. Latencies from
    first visibility count successful dispatches only, including deadlines.
    """
    lag = _integer(lag_us)
    if lag < 0 or not isinstance(proposals, list):
        raise ValueError("expected nonnegative dispatch lag and proposal list")
    windows = _windows(x, y)
    opportunities = sum(first is not None for _, first in windows.values())
    seen = set()
    attempts, successes, delays = [], [], []
    cancelled = false = wrong = 0
    for item in proposals:
        if not isinstance(item, list) or len(item) != 5:
            raise ValueError("expected five proposal fields")
        episode, resume, proposal, source, action = map(_integer, item)
        key = episode, resume
        if key not in windows or key in seen:
            raise ValueError("unknown or duplicate resume")
        seen.add(key)
        stop, first = windows[key]
        if not (resume <= source <= proposal < stop and 1 <= action <= 4):
            raise ValueError("invalid action or proposal chronology")
        attempts.append(proposal - resume)
        issue = proposal + lag
        if issue >= stop:
            cancelled += 1
            continue
        target = y[episode, issue // STEP_US]
        if target == 0:
            false += 1
        elif target != action:
            wrong += 1
        else:
            successes.append(issue - resume)
            delays.append(issue - first)
    return {
        "tasks": len(windows),
        "opportunities": opportunities,
        "no_opportunity": len(windows) - opportunities,
        "proposals": len(attempts),
        "no_proposal": len(windows) - len(attempts),
        "cancelled": cancelled,
        "issued": len(attempts) - cancelled,
        "correct": len(successes),
        "false_actions": false,
        "wrong_target": wrong,
        "missed_actions": opportunities - len(successes),
        **{
            f"within_{ms}ms": sum(d <= 1000 * ms for d in delays)
            for ms in (30, 60, 120)
        },
        "visible_to_issue_ms": _ms(delays),
        "resume_to_proposal_ms": _ms(attempts),
        "resume_to_issue_ms": _ms(successes),
    }
