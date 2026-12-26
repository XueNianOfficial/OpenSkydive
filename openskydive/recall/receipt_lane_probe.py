"""Deterministic synthetic CPU overlap experiment; no trained model, GUI or input."""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import torch

from ..relay import APPS, BUTTONS, CLASSES
from . import COMMANDS, WAIT
from .verified import VerifiedMemory


class Bookmark:
    """A tiny test model; no task labels or journal enter its forward pass."""

    def __call__(self, x, state=None):
        scores, cmd = x[0, 0, :WAIT], x[0, 0, WAIT:]
        if cmd.argmax().item() == 1:
            state = scores.clone()
        logits = x.new_zeros(WAIT + 1)
        if state is None:
            logits[WAIT] = 1
        else:
            logits[:WAIT] = state
        return logits[None, None], state


class SlowGate:
    def __init__(self):
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.started = self.live = self.peak = 0

    def __call__(self, scores):
        with self.lock:
            self.started += 1
            self.live += 1
            self.peak = max(self.peak, self.live)
        try:
            if not self.release.wait(10):
                raise TimeoutError("synthetic barrier")
            return torch.tensor([0.0, 1.0])
        finally:
            with self.lock:
                self.live -= 1


class Episode:
    def __init__(self, latest_only, gate=None, model=None, memory_type=VerifiedMemory):
        self.now = 0
        self.gate = SlowGate() if gate is None else gate
        self.journal = {
            "run": "cpu-lane",
            **{
                k: []
                for k in (
                    "requests",
                    "actions",
                    "boundaries",
                    "reads",
                    "readings",
                    "captures",
                    "receipts",
                )
            },
        }
        self.memory = memory_type(
            "cpu-lane",
            Bookmark() if model is None else model,
            self.gate,
            lambda: self.now,
            latest_only=latest_only,
        )

    def add(self, *, same_request=False):
        """Append a complete synthetic action, optionally continuing the same request."""
        j = self.journal
        i = len(j["actions"])
        gen, base, s = i + 1, 100 * i, 3 * i
        new_request = not same_request or not j["requests"]
        v = self.memory.version + int(new_request)
        goal = APPS[i % len(APPS)]
        if new_request:
            if j["requests"]:
                j["requests"][-1]["invalidated_at"] = base
            j["requests"].append(
                {"version": v, "submitted_at": base, "invalidated_at": None}
            )
        j["actions"].append(
            {
                "kind": "save",
                "goal": goal,
                "seq": s,
                "version": v,
                "issue": base + 1,
                "draft_seq": s + 1,
                "draft_at": base + 5,
                "sent": base + 6,
                "checks": [
                    {
                        "seq": s + 2,
                        "at": base + 11,
                        "verdict": "accept",
                        "raw": [1, 0, 0],
                        "mismatch": 0,
                    }
                ],
            }
        )
        j["boundaries"].extend(
            {"version": v, "phase": phase, "at": base + b, "generation": gen}
            for phase, b in (("issue", 1), ("sent", 6))
        )
        scores = [0.0] * (CLASSES - 1)
        scores[len(BUTTONS) + APPS.index(goal)] = 1.0
        for k, previous, boundary in ((1, 0, 1), (2, s + 1, 6)):
            seq, t = s + k, base + boundary
            j["captures"].append({"seq": seq, "start": t + 1, "end": t + 2})
            j["readings"].append(
                {
                    "seq": seq,
                    "source": seq,
                    "source_start": t + 1,
                    "reason": "encode",
                    "generation": gen,
                    "start": t + 2,
                    "end": t + 3,
                    "scores": scores.copy(),
                }
            )
            j["reads"].append(
                {
                    "seq": seq,
                    "source": seq,
                    "min_seq": previous,
                    "after": t,
                    "boundary": t,
                    "start": t,
                    "end": t + 3,
                    "generation": gen,
                }
            )
        j["receipts"].append({"start": base + 9, "end": base + 10, "mismatch": 0})
        self.now = base + 11
        if new_request:
            self.memory.submit(v)
        return self.memory.expect(v, i, goal)


async def until(predicate):
    async with asyncio.timeout(5):
        while not predicate():
            await asyncio.sleep(0.001)


async def run_burst(latest_only, size=8):
    e = Episode(latest_only)
    tasks = []
    try:
        for i in range(size):
            ticket = e.add()
            tasks.append(asyncio.create_task(e.memory.consume(ticket, e.journal)))
            if i == 0 or not latest_only:
                await until(lambda expected=i + 1: e.gate.started == expected)
            else:
                await until(
                    lambda: (
                        e.memory._lane.waiter is not None
                        and not e.memory._lane.waiter.done()
                    )
                )
                if i > 1:
                    await until(tasks[-2].done)
    finally:
        e.gate.release.set()
    decisions = await asyncio.gather(*tasks)
    query = e.memory.command(torch.zeros(CLASSES - 1), COMMANDS[3]).argmax().item()
    await e.memory.close_staging()
    return {
        "submitted": size,
        "physical_candidates": e.gate.started,
        "peak_live": e.gate.peak,
        "committed": decisions.count("committed"),
        "obsolete": decisions.count("obsolete"),
        "final_query_correct": query == (size - 1) % len(APPS),
        "remaining_live": e.gate.live,
    }


async def main():
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=8))
    print(
        json.dumps(
            {
                name: await run_burst(bounded)
                for name, bounded in (("eager", False), ("latest_only", True))
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
