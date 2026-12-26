"""Causal admission tests for a policy whose visual jobs can be dropped or late."""

import numpy as np
import pytest

from openskydive.flow.budget_actions import propose
from openskydive.flow.budget_queue import plan
from openskydive.flow.deadline_stream import build

STEP = 16_000


def streams(
    tracks, service, *, mode="fifo", commands=((1, 11),), length=8, visible=(1,)
):
    obs = np.zeros((2 * len(tracks), length, 12), dtype=np.float32)
    obs[:, :, 0] = 1  # A visible distractor cannot validate an absent target.
    obs[:, visible, 2] = 1
    for slot, command in commands:
        obs[:, slot, command] = 1
    data, times, sources = build(obs, tracks, "arrival")
    plans = []
    for row, stamps in zip(data, times, strict=True):
        n = int((stamps >= 0).sum())
        flags = row[:n, 8:].any(axis=1).tolist()
        plans.append(plan(stamps[:n].tolist(), flags, service, mode))
    actions = np.zeros((len(plans), max(map(len, plans))), dtype=np.int64)
    return data, times, sources, actions, plans, length * STEP


@pytest.mark.parametrize("mode", ["fifo", "latest", "interrupt"])
def test_zero_service_reproduces_immediate_arrival_proposals(mode):
    args = streams(
        [[(STEP, STEP), (17_000, 18_000), (33_000, 34_000), (49_000, 52_000)]],
        0,
        mode=mode,
        commands=((1, 11), (2, 10), (3, 11)),
        visible=(1, 2, 3),
    )
    args[3][0] = 3
    items, stale = propose(*args)
    assert items == [
        [0, STEP, STEP, STEP, 3],
        [0, 3 * STEP, 52_000, 49_000, 3],
    ]
    assert stale == 0


@pytest.mark.parametrize("mode", ["latest", "interrupt"])
def test_action_uses_job_position_but_pixels_and_time_use_original_arrival(mode):
    packets = [(16_100, 17_000), (16_200, 18_000), (16_300, 19_000), (33_100, 34_000)]
    args = streams([packets], 8_000, mode=mode, commands=((1, 11), (3, 10)))
    _, _, _, actions, plans, _ = args
    assert plans[0] == [
        (0, 16_000, 24_000),
        (3, 24_000, 32_000),
        (4, 34_000, 42_000),
        (5, 48_000, 56_000),
    ]
    actions[0] = [0, 3, 1, 0]
    items, stale = propose(*args)
    assert items == [[0, STEP, 32_000, 16_300, 3]]
    assert stale == 0


@pytest.mark.parametrize("kind", [8, 9, 10, 11])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_raw_command_wins_a_tie_even_if_its_inference_is_pending(kind, delta):
    args = streams([[(STEP, STEP)]], STEP + delta, commands=((1, 11), (2, kind)))
    _, _, _, actions, plans, _ = args
    actions[0, 0] = 3
    assert plans[0][1][2] > 2 * STEP
    items, stale = propose(*args)
    assert items == ([[0, STEP, 2 * STEP - 1, STEP, 3]] if delta < 0 else [])
    assert stale == int(delta >= 0)


@pytest.mark.parametrize("delta", [-1, 0, 1, 40_000])
def test_finish_must_precede_episode_end_even_when_queue_drains(delta):
    args = streams([[(STEP, STEP)]], STEP + delta, length=2)
    args[3][0, 0] = 3
    items, stale = propose(*args)
    assert items == ([[0, STEP, 2 * STEP - 1, STEP, 3]] if delta < 0 else [])
    assert stale == int(delta >= 0)


@pytest.mark.parametrize(
    "outputs,expected,late",
    [
        ([0, 0, 3, 3, 3, 0], [], 3),
        ([0, 4, 4, 0, 3, 0], [], 1),
        ([0, 3, 3, 3, 3, 0], [[0, STEP, 40_000, 16_100, 3]], 0),
    ],
)
def test_fifo_counts_every_stale_positive_until_first_success(outputs, expected, late):
    # All four pictures precede the revision. Three jobs finish after it.
    packets = [(16_100 + j, 17_000 + j * 1_000) for j in range(4)]
    args = streams([packets], 12_000, commands=((1, 11), (3, 10)))
    args[3][0] = outputs
    items, stale = propose(*args)
    assert items == expected
    assert stale == late


def test_new_resume_cannot_inherit_backlog_but_can_issue_same_target():
    args = streams(
        [[(STEP, STEP), (2 * STEP, 2 * STEP), (3 * STEP, 3 * STEP)]],
        18_000,
        commands=((1, 11), (2, 11)),
        visible=(1, 2, 3),
    )
    args[3][0] = [3, 3, 3]
    items, stale = propose(*args)
    assert items == [[0, 2 * STEP, 52_000, 2 * STEP, 3]]
    assert stale == 1


@pytest.mark.parametrize(
    "mode,indices,finish,stale_count",
    [("latest", [0, 1, 2, 3], 88_000, 1), ("interrupt", [0, 2, 3], 70_000, 0)],
)
def test_dropped_job_is_not_a_stale_completion(mode, indices, finish, stale_count):
    args = streams(
        [[(17_000, 17_100), (32_000, 33_500)]],
        18_000,
        mode=mode,
        commands=((1, 11), (2, 11)),
        visible=(1, 2),
    )
    assert [idx for idx, _, _ in args[4][0]] == indices
    args[3][0] = 3
    items, stale = propose(*args)
    assert items == [[0, 2 * STEP, finish, 32_000, 3]]
    assert stale == stale_count


@pytest.mark.parametrize(
    "visible,finish,source", [((2,), 39_500, 32_000), ((1,), 35_500, 31_000)]
)
def test_inflight_job_cannot_borrow_a_future_positive_or_lose_its_source(
    visible, finish, source
):
    args = streams([[(31_000, 31_500), (32_000, 33_000)]], 4_000, visible=visible)
    args[3][0] = [0, 3, 3]
    items, stale = propose(*args)
    assert items == [[0, STEP, finish, source, 3]]
    assert stale == 0


def test_ignore_pre_resume_source_padding_and_actions_after_revision():
    tracks = [
        [(9_000, 10_000), (15_999, 16_001), (29_000, 30_000), (51_000, 55_000)],
        [(16_000, 17_000)],
    ]
    args = streams(tracks, 500, commands=((1, 11), (3, 10)), visible=(0, 1, 3))
    _, times, sources, actions, plans, _ = args
    assert sources[0, 2] == -1
    assert times[2, -1] == -1 and len(plans[2]) < actions.shape[1]
    actions[:] = 3
    actions[1, 3] = 0  # Only positive jobs after this point belong to a revision.
    items, stale = propose(*args)
    assert items == [
        [0, STEP, 30_500, 29_000, 3],
        [2, STEP, 17_500, STEP, 3],
        [3, STEP, 17_500, STEP, 3],
    ]
    assert stale == 0
