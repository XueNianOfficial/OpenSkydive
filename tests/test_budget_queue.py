"""Compare event-driven schedules with a microsecond-by-microsecond queue."""

from itertools import product

import pytest

from openskydive.flow.budget_queue import plan

MODES = ("fifo", "latest", "interrupt")


@pytest.mark.parametrize("mode", MODES)
def test_idle_gaps_and_instant_service(mode):
    assert plan([], [], 10, mode) == []
    times = [5, 12, 100]
    flags = [False, True, False]
    assert plan(times, flags, 0, mode) == [(0, 5, 5), (1, 12, 12), (2, 100, 100)]
    assert plan(times, flags, 7, mode) == [(0, 5, 12), (1, 12, 19), (2, 100, 107)]


@pytest.mark.parametrize(
    "mode,kept",
    [
        ("fifo", list(range(9))),
        ("latest", [0, 2, 3, 4, 5, 6, 8]),
        ("interrupt", [0, 3, 5, 6, 8]),
    ],
)
def test_preserve_running_job_all_commands_and_final_backlog(mode, kept):
    flags = [False, False, False, True, False, True, True, False, False]
    assert plan(list(range(9)), flags, 10, mode) == [
        (i, n * 10, (n + 1) * 10) for n, i in enumerate(kept)
    ]


def test_arrival_at_completion_wins_tie_but_later_command_cannot_preempt():
    flags = [False, False, True]
    assert plan([0, 2, 10], flags, 10, "interrupt") == [(0, 0, 10), (2, 10, 20)]
    assert plan([0, 2, 11], flags, 10, "interrupt") == [
        (0, 0, 10),
        (1, 10, 20),
        (2, 20, 30),
    ]
    assert plan([0, 2, 10], [False] * 3, 10, "latest") == [(0, 0, 10), (2, 10, 20)]


def tick_reference(times, flags, service, mode):
    pending, jobs = [], []
    free = 0
    arrivals = {t: i for i, t in enumerate(times)}
    for t in range(times[-1] + service * len(times) + 1):
        if t in arrivals:
            i = arrivals[t]
            if mode == "interrupt" and flags[i]:
                pending = [j for j in pending if flags[j]]
            if mode != "fifo" and not flags[i]:
                while pending and not flags[pending[-1]]:
                    pending.pop()
            pending.append(i)
        if t >= free and pending:
            free = t + service
            jobs.append((pending.pop(0), t, free))
    return jobs


@pytest.mark.parametrize("mode,service", list(product(MODES, (0, 1, 3, 4, 12))))
def test_all_command_patterns_match_independent_clock_and_truncations(mode, service):
    times = [0, 1, 3, 4, 6, 13]
    for bits in product((False, True), repeat=len(times)):
        flags = list(bits)
        jobs = plan(times, flags, service, mode)
        assert jobs == tick_reference(times, flags, service, mode)
        for n, cutoff in enumerate(times, 1):
            short = plan(times[:n], flags[:n], service, mode)
            assert [j for j in jobs if j[1] <= cutoff] == [
                j for j in short if j[1] <= cutoff
            ]


@pytest.mark.parametrize(
    "times,flags,service,mode",
    [
        ([0, 0], [False, True], 2, "latest"),
        ([1, 0], [True, False], 2, "interrupt"),
        ([-1], [True], 2, "fifo"),
        ([True], [False], 2, "fifo"),
        ([1.2], [True], 2, "latest"),
        ([1], [1], 2, "interrupt"),
        ([1], [], 0, "latest"),
        ([], [], -1, "fifo"),
        ([], [], True, "fifo"),
        ([], [], 1.2, "latest"),
        ([], [], 1, "invalid"),
    ],
)
def test_reject_invalid_inputs(times, flags, service, mode):
    with pytest.raises(ValueError):
        plan(times, flags, service, mode)
