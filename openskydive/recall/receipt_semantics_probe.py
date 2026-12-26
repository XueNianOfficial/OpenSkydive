"""Synthetic two-role receipt semantics and measured queue-cost witnesses (CPU only)."""

import asyncio
import json
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import torch

from ..relay import BUTTONS, CLASSES
from . import COMMANDS, WAIT
from .receipt_lane_probe import Episode, until
from .verified import VerifiedMemory


class TwoRoles:
    """Exact functional test oracle for work, backup and committed work history.

    Not a trained model or a proposal to store labels/history in production.
    """

    def __call__(self, x, state=None):
        scores, cmd = x[0, 0, :WAIT], x[0, 0, WAIT:]
        work, backup, selected, writes = state or (WAIT, WAIT, 0, ())
        event, goal = int(cmd.argmax()), int(scores.argmax())
        if event == 1:
            work = goal
            writes = (*writes, goal)
        elif event == 2:
            backup = goal
        elif event in (3, 4):
            selected = event - 3
        logits = x.new_zeros(WAIT + 1)
        logits[WAIT if event == 5 else (work, backup)[selected]] = 1
        return logits[None, None], (work, backup, selected, writes)


class FirstBlockedGate:
    """Only the first physical candidate is noncooperative; later ones are cheap."""

    def __init__(self):
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.started = {}
        self.finished = {}
        self.released_at = None
        self.live = self.peak = 0

    def __call__(self, scores):
        goal = int(scores[len(BUTTONS) : len(BUTTONS) + WAIT].argmax())
        with self.lock:
            self.started[goal] = perf_counter()
            first = len(self.started) == 1
            self.live += 1
            self.peak = max(self.peak, self.live)
        try:
            if first and not self.release.wait(10):
                raise TimeoutError("synthetic first receipt barrier")
            return torch.tensor([0.0, 1.0])
        finally:
            with self.lock:
                self.finished[goal] = perf_counter()
                self.live -= 1

    def unblock(self):
        if self.released_at is None:
            self.released_at = perf_counter()
            self.release.set()


class TimedMemory(VerifiedMemory):
    """Wrap actual staged candidates, without changing admission or publication."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.physical_spans = {}
        self.span_lock = threading.Lock()

    def _candidate(self, session, scores):
        goal = int(scores[len(BUTTONS) : len(BUTTONS) + WAIT].argmax())
        started = perf_counter()
        try:
            return super()._candidate(session, scores)
        finally:
            with self.span_lock:
                self.physical_spans[goal] = (started, perf_counter())


def observation(goal=None):
    scores = torch.zeros(CLASSES - 1)
    if goal is not None:
        scores[len(BUTTONS) + goal] = 1
    return scores


def prime(bounded):
    gate = FirstBlockedGate()
    e = Episode(bounded, gate, TwoRoles(), memory_type=TimedMemory)
    e.memory.command(observation(WAIT - 2), COMMANDS[1])
    e.memory.command(observation(WAIT - 1), COMMANDS[2])
    return e


def read_roles(memory):
    return [
        int(memory.command(observation(), COMMANDS[event]).argmax()) for event in (3, 4)
    ]


async def pair(e, same_request):
    """B arrives while obsolete A is physically live. Journal and wall clocks differ."""
    first = asyncio.create_task(e.memory.consume(e.add(), e.journal))
    await until(lambda: 0 in e.gate.started)
    second_ticket = e.add(same_request=same_request)
    stamps = {"arrived": perf_counter()}

    async def deliver():
        decision = await e.memory.consume(second_ticket, e.journal)
        stamps["returned"] = perf_counter()
        return decision

    second = asyncio.create_task(deliver())
    if e.memory._lane is None:
        # An idle CPU slot allows B to publish before the next boundary.
        await until(second.done)
    else:
        # The physical limit prevents starting B until the stale A exits.
        await until(lambda: e.memory._lane.waiter is not None)
    return first, second, stamps


async def overlap_case(bounded, followup, *, same_request=False):
    e = prime(bounded)
    extra = None
    close = None
    try:
        first, second, _ = await pair(e, same_request)
        if followup == "rejected_save":
            ticket = e.add(same_request=same_request)
            e.journal["actions"][-1]["checks"][-1]["mismatch"] = 0.9
            e.journal["receipts"][-1]["mismatch"] = 0.9
            extra = await e.memory.consume(ticket, e.journal)
        elif followup == "read":
            extra = int(e.memory.command(observation(), COMMANDS[3]).argmax())
        elif followup == "explicit_write":
            e.memory.command(observation(3), COMMANDS[1])
        elif followup == "fence":
            if not bounded:
                raise ValueError("close_staging is opt-in")
            close = asyncio.create_task(e.memory.close_staging())
            await until(second.done)
        elif followup != "await_then_fence":
            raise ValueError(followup)
    finally:
        e.gate.unblock()
    first_result, second_result = await asyncio.gather(first, second)
    if close is not None:
        await close
    else:
        await e.memory.close_staging()
    work, backup = read_roles(e.memory)
    decisions = {0: first_result, 1: second_result}
    if followup == "rejected_save":
        decisions[2] = extra
    computed = e.memory.physical_spans
    counts = {
        "offered": len(decisions),
        "physical_completed": len(computed),
        "published": sum(value == "committed" for value in decisions.values()),
        "calculated_unpublished": sum(
            goal in computed and value != "committed"
            for goal, value in decisions.items()
        ),
        "obsolete_skipped": sum(
            goal not in computed and value == "obsolete"
            for goal, value in decisions.items()
        ),
        "rejected_without_compute": sum(
            goal not in computed and value not in {"committed", "obsolete"}
            for goal, value in decisions.items()
        ),
    }
    return {
        "first": first_result,
        "second": second_result,
        "followup": extra,
        "work": work,
        "backup": backup,
        "work_writes": list(e.memory.session.state[3]),
        "physical": len(e.gate.started),
        "peak": e.gate.peak,
        "remaining": e.gate.live,
        "version": e.memory.version,
        "receipt_counts": counts,
    }


async def settled_saves(bounded):
    """Dependency barrier: await a write before the next independent action/command."""
    e = prime(bounded)
    e.gate.unblock()
    decisions = []
    for i in range(3):
        decisions.append(await e.memory.consume(e.add(same_request=i != 0), e.journal))
    await e.memory.close_staging()
    return {
        "decisions": decisions,
        "roles": read_roles(e.memory),
        "work_writes": list(e.memory.session.state[3]),
        "remaining": e.gate.live,
    }


async def timing_trial(bounded, hold_ms):
    e = prime(bounded)
    try:
        first, second, stamps = await pair(e, False)
        # Config is an extra hold after reaching the controlled schedule above,
        # not an observed interval. Use only measured times in the results.
        await asyncio.sleep(hold_ms / 1000)
    finally:
        e.gate.unblock()
    decisions = await asyncio.gather(first, second)
    await e.memory.close_staging()
    if decisions != ["obsolete", "committed"] or read_roles(e.memory) != [1, WAIT - 1]:
        raise RuntimeError("timing arm failed correctness gate")
    t0 = stamps["arrived"]
    started, finished = e.memory.physical_spans[1]
    return {
        "release_from_arrival_ms": (e.gate.released_at - t0) * 1000,
        "physical_start_ms": (started - t0) * 1000,
        "physical_end_ms": (finished - t0) * 1000,
        "commit_return_ms": (stamps["returned"] - t0) * 1000,
        "started_after_release": started >= e.gate.released_at,
    }


async def main():
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=4))
    cases = {}
    for mode, bounded in (("eager", False), ("bounded", True)):
        cases[mode] = {
            "same_request_rejected_next": await overlap_case(
                bounded, "rejected_save", same_request=True
            ),
            "new_request_rejected_next": await overlap_case(bounded, "rejected_save"),
            "read": await overlap_case(bounded, "read"),
            "explicit_write": await overlap_case(bounded, "explicit_write"),
            "await_then_fence": await overlap_case(bounded, "await_then_fence"),
            "settled_saves": await settled_saves(bounded),
        }
    cases["bounded"]["fence"] = await overlap_case(True, "fence")
    timing = []
    for hold in (10, 50, 100):
        for mode, bounded in (("eager", False), ("bounded", True)):
            rows = [await timing_trial(bounded, hold) for _ in range(3)]
            timing.append(
                {
                    "mode": mode,
                    "configured_extra_hold_ms": hold,
                    "n": len(rows),
                    "median_ms": {
                        k: round(statistics.median(r[k] for r in rows), 3)
                        for k in rows[0]
                        if k.endswith("_ms")
                    },
                    "starts_after_release": sum(
                        r["started_after_release"] for r in rows
                    ),
                    "trials": rows,
                }
            )
    print(json.dumps({"cases": cases, "timing": timing}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
