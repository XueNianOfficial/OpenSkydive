import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest

from openskydive.recall import WAIT
from openskydive.recall.receipt_semantics_probe import (
    overlap_case,
    settled_saves,
    timing_trial,
)


def run(coro):
    async def main():
        asyncio.get_running_loop().set_default_executor(
            ThreadPoolExecutor(max_workers=4)
        )
        return await coro

    return asyncio.run(main())


@pytest.mark.parametrize("same_request", [True, False])
def test_valid_intermediate_save_can_be_lost_when_next_save_fails(same_request):
    eager = run(overlap_case(False, "rejected_save", same_request=same_request))
    bounded = run(overlap_case(True, "rejected_save", same_request=same_request))
    assert (eager["version"], bounded["version"]) == (
        (1, 1) if same_request else (3, 3)
    )
    for r in (eager, bounded):
        assert r["first"] == "obsolete"
        assert r["followup"] == "content"
        assert r["backup"] == WAIT - 1 and r["remaining"] == 0
    assert (eager["second"], eager["work"]) == ("committed", 1)
    assert (bounded["second"], bounded["work"]) == ("obsolete", WAIT - 2)
    assert eager["receipt_counts"] == {
        "offered": 3,
        "physical_completed": 2,
        "published": 1,
        "calculated_unpublished": 1,
        "obsolete_skipped": 0,
        "rejected_without_compute": 1,
    }
    assert bounded["receipt_counts"] == {
        "offered": 3,
        "physical_completed": 1,
        "published": 0,
        "calculated_unpublished": 1,
        "obsolete_skipped": 1,
        "rejected_without_compute": 1,
    }


def test_read_before_receipt_publication_is_preemptive_not_read_after_write():
    eager = run(overlap_case(False, "read"))
    bounded = run(overlap_case(True, "read"))
    assert eager["followup"] == eager["work"] == 1
    assert bounded["followup"] == bounded["work"] == WAIT - 2
    assert bounded["second"] == "obsolete"
    assert eager["backup"] == bounded["backup"] == WAIT - 1


def test_explicit_work_replacement_has_precedence_but_history_can_differ():
    eager = run(overlap_case(False, "explicit_write"))
    bounded = run(overlap_case(True, "explicit_write"))
    assert eager["work"] == bounded["work"] == 3
    assert eager["backup"] == bounded["backup"] == WAIT - 1
    assert eager["work_writes"] == [WAIT - 2, 1, 3]
    assert bounded["work_writes"] == [WAIT - 2, 3]


@pytest.mark.parametrize("bounded", [False, True])
def test_await_each_receipt_before_next_dependent_boundary_keeps_every_save(bounded):
    r = run(settled_saves(bounded))
    assert r["decisions"] == ["committed"] * 3
    assert r["roles"] == [2, WAIT - 1]
    assert r["work_writes"] == [WAIT - 2, 0, 1, 2]
    assert r["remaining"] == 0


def test_fence_is_not_flush_and_does_not_kill_physical_worker():
    aborting = run(overlap_case(True, "fence"))
    flushed = run(overlap_case(True, "await_then_fence"))
    assert (aborting["second"], aborting["work"]) == ("obsolete", WAIT - 2)
    assert (flushed["second"], flushed["work"]) == ("committed", 1)
    assert aborting["backup"] == flushed["backup"] == WAIT - 1
    assert aborting["peak"] == flushed["peak"] == 1
    assert aborting["remaining"] == flushed["remaining"] == 0


@pytest.mark.parametrize("bounded", [False, True])
def test_measure_actual_stage_order_without_fixed_wall_time_threshold(bounded):
    r = run(timing_trial(bounded, 0))
    assert 0 <= r["physical_start_ms"] <= r["physical_end_ms"] <= r["commit_return_ms"]
    assert r["started_after_release"] is bounded
    if bounded:
        assert r["release_from_arrival_ms"] <= r["physical_start_ms"]
    else:
        assert r["commit_return_ms"] <= r["release_from_arrival_ms"]
