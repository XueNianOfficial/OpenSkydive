"""Read-only arithmetic on threshold flags and host timestamps. No device access."""

from bisect import bisect_right
from collections import Counter
from itertools import pairwise

SECOND = 1_000_000_000
COLD = 30 * SECOND
FRESH = 3 * SECOND


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def obstruction(samples, i):
    at, light, enough, healthy = samples[i]
    return [
        name
        for name, violation in (
            ("busy", not light),
            ("space", not enough),
            ("health", not healthy),
            ("gap", i > 0 and at - samples[i - 1][0] > FRESH),
        )
        if violation
    ]


def suffix(samples, cursor):
    """Count backwards through the last uninterrupted run, excluding the gap row."""
    require(type(cursor) is int and 1 <= cursor <= len(samples), "invalid cursor")
    start = cursor
    while start and not obstruction(samples, start - 1):
        start -= 1
    if start == cursor:
        return None
    return samples[cursor - 1][0] - samples[start][0]


def overlap(left, right, start, end):
    return max(0, min(right, end) - max(left, start))


def lost_admission(samples, checkpoints, lifecycle):
    """Explain exactly one stop before a second launch, using only visible samples."""
    stamps = [row[0] for row in samples]
    require(
        stamps
        and all(
            len(row) == 4
            and type(row[0]) is int
            and row[0] >= 0
            and all(type(x) is bool for x in row[1:])
            for row in samples
        )
        and all(a < b for a, b in pairwise(stamps)),
        "invalid flag stream",
    )
    require(
        len(checkpoints) == 3
        and all(
            type(at) is type(n) is int
            and 1 <= n == bisect_right(stamps, at)
            and at - stamps[n - 1] <= FRESH
            and samples[n - 1][3]
            for at, n in checkpoints
        ),
        "unbound resource check",
    )
    (launch, left), (leave, exit_cursor), (decision, right) = checkpoints
    resumed, t0, exited = lifecycle
    finish = t0 + 10 * SECOND
    require(
        all(type(v) is int for v in lifecycle)
        and launch <= resumed <= t0 < finish <= exited <= leave < decision,
        "session outside launch and exit",
    )
    first, last = suffix(samples, left), suffix(samples, right)
    require(
        first is not None and first >= COLD and (last is None or last < COLD),
        "not an admitted first launch followed by a failed check",
    )
    # The latest visible line anchors the duration test. Its host timestamp
    # says when the monitor handled the line; sensor integration is unknown.
    stop = stamps[right - 1]
    begin = stop - COLD
    cuts = (resumed, t0, finish, exited, leave)
    names = (
        "pre_resume",
        "startup",
        "scheduled",
        "shutdown",
        "post_exit",
        "after_check",
    )
    counts = Counter()
    resets = []
    for i in range(left, right):
        at = stamps[i]
        phase = "boundary" if at in cuts else names[bisect_right(cuts, at)]
        counts[phase] += 1
        reasons = obstruction(samples, i)
        if reasons:
            resets.append(
                {
                    "phase": phase,
                    "reasons": reasons,
                    "inside_lookback": at >= begin,
                    "through_session_exit_check": i < exit_cursor,
                    "age_at_last_check_ns": decision - at,
                    "relative_to_t0_ns": at - t0,
                }
            )
    require(resets and sum(counts.values()) == right - left, "unexplained reset")
    return {
        "observations_between_checks": right - left,
        "first_launch_tail_ns": first,
        "second_check_tail_ns": last,
        "latest_age_ns": decision - stop,
        "since_exit_check_ns": decision - leave,
        "lifetime_overlap_ns": overlap(begin, stop, resumed, exited),
        "scheduled_overlap_ns": overlap(begin, stop, t0, finish),
        "sample_phases": dict(counts),
        "resets": resets,
    }
