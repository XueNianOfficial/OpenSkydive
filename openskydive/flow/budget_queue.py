"""Causal single-worker service schedules for offline Flow replay."""

from collections import deque


def plan(times, commands, service, mode):
    """Return (input index, start us, finish us) for every serviced update.

    Jobs already running always finish. Arrivals exactly at completion enter
    the queue before dispatch. Drain the final backlog without a time cutoff.
    """
    if mode not in ("fifo", "latest", "interrupt"):
        raise ValueError("unknown queue mode")
    if type(service) is not int or service < 0:
        raise ValueError("expected nonnegative integer service time")
    if len(times) != len(commands) or any(type(flag) is not bool for flag in commands):
        raise ValueError("expected one boolean command flag per arrival")
    previous = -1
    for at in times:
        if type(at) is not int or at <= previous:
            raise ValueError("expected strictly increasing nonnegative integer times")
        previous = at

    pending = deque()
    jobs = []
    i = now = 0
    while pending or i < len(times):
        if not pending:
            now = max(now, times[i])
        while i < len(times) and times[i] <= now:
            # In interrupt mode a command removes the trailing visual job,
            # so such a job can never be pending ahead of a command.
            if (
                pending
                and not commands[pending[-1]]
                and (mode == "interrupt" or (mode == "latest" and not commands[i]))
            ):
                pending.pop()
            pending.append(i)
            i += 1
        jobs.append((pending.popleft(), now, now + service))
        now += service
    return jobs
