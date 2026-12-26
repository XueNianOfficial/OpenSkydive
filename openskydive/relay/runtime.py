"""Online pipeline. One language worker, one latest-view producer, one input writer."""

import asyncio
from dataclasses import dataclass, field
from threading import Event
from time import perf_counter as now

from ..atlas.actions import FastInterrupt, frame_delta
from .streams import instruction, plan


@dataclass(frozen=True)
class Mode:
    continuous: bool = True
    streaming: bool = True
    preempt: bool = True
    verify: str = "learned"


MODES = {
    "parallel": Mode(),
    "serial": Mode(continuous=False, streaming=False),
    "buffered": Mode(streaming=False),
    "blind": Mode(verify="blind"),
    "pixel": Mode(verify="pixel"),
    "status": Mode(verify="status"),
    "queued": Mode(preempt=False),
}


@dataclass
class Request:
    version: int
    text: str
    start: float = field(default_factory=now)
    cancel: Event = field(default_factory=Event)
    first_open: asyncio.Event = field(default_factory=asyncio.Event)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    raw: str = ""
    tokens: int = 0
    error: str = ""
    status: str = "pending"
    end: float = 0
    language: tuple = ()
    first_prefix: float = 0
    invalidated: float = 0


def ms(delta):
    return round(1000 * delta, 3)


class Pipeline:
    def __init__(self, qwen, eyes, dispatch, mode, save=False):
        self.qwen = qwen
        self.eyes = eyes
        self.dispatch = dispatch
        self.mode = mode
        self.save = save
        self.requests = []
        self.actions = []
        self.images = []
        self.writer = None
        self.language_lock = asyncio.Lock()
        self.boundary = now()

    def submit(self, text):
        req = Request(len(self.requests) + 1, text.strip())
        if self.mode.preempt:
            for old in self.requests:
                if not old.done.is_set() and not old.cancel.is_set():
                    old.cancel.set()
                    old.invalidated = now()
        self.requests.append(req)
        previous = self.writer
        self.writer = asyncio.create_task(self.run(req, previous))
        return req

    async def finish(self):
        if self.writer:
            await self.writer

    async def decode(self, req, command, send):
        return await asyncio.to_thread(
            plan, self.qwen, command, self.mode.streaming, send, req.cancel.is_set
        )

    async def deliver(self, act, valid, preview):
        await self.dispatch(act["kind"], act["input"], valid, preview)
        self.boundary = act["sent"] = now()

    async def language(self, req, command, tokens):
        loop = asyncio.get_running_loop()

        def send(code):
            loop.call_soon_threadsafe(tokens.put_nowait, code)

        async with self.language_lock:
            if req.cancel.is_set():
                tokens.put_nowait(None)
                return
            start = now()
            try:
                req.raw, req.tokens = await self.decode(req, command, send)
            except ValueError as exc:
                req.error = str(exc)
            finally:
                req.language = (start, now())
                tokens.put_nowait(None)

    async def run(self, req, previous):
        task = None
        try:
            # Replan immediately, even if the last click has not returned yet.
            if (not self.mode.preempt or not self.mode.continuous) and previous:
                await previous
            if not FastInterrupt.is_hard_stop(req.text) and not req.cancel.is_set():
                command, note = instruction(req.text)
                tokens = asyncio.Queue()
                task = asyncio.create_task(self.language(req, command, tokens))
            if previous:
                await previous
            if req.cancel.is_set():
                return
            if task is None:
                req.status = "stopped"
                return
            goal = None
            while not req.cancel.is_set() and not req.error:
                code = await tokens.get()
                if code is None or req.error or req.cancel.is_set():
                    break
                if not req.first_prefix:
                    req.first_prefix = now()
                goal = code
                await self.operate(req, goal)
            if not req.cancel.is_set() and not req.error:
                if note and goal:
                    await self.operate(req, goal, note)
                req.status = "complete" if goal else "stopped"
        except (ValueError, LookupError, TimeoutError) as exc:
            req.error = str(exc) or type(exc).__name__
        finally:
            try:
                # A malformed replacement must also preserve the single-writer
                # barrier. Wake the caller even if an inference worker fails.
                if previous and not previous.done():
                    await previous
                if task:
                    await task
            finally:
                req.end = now()
                if req.cancel.is_set():
                    req.status = "cancelled"
                elif req.error or req.status == "pending":
                    req.status = "failed"
                req.done.set()

    async def operate(self, req, goal, note=None):
        # Retrying is limited to idempotent focus changes and local note replacement.
        failures = 0
        flips = 0
        for _ in range(6):
            if req.cancel.is_set() or req.error:
                return
            before = await self.eyes.get(self.boundary)
            if req.cancel.is_set() or req.error:
                return
            if note is not None:
                kind, value = "save", note
            else:
                kind, value = before.view.locate(goal)
            if kind == "page":
                flips += 1
                if flips > 2:
                    raise LookupError("page budget")
            if kind == "open":
                req.first_open.set()
            act = {
                "version": req.version,
                "goal": goal,
                "kind": kind,
                "input": value,
                "seq": before.frame.seq,
                "issue": now(),
                "checks": [],
            }
            self.actions.append(act)
            if self.save:
                self.images.append(before.frame.rgb)
                act["frame"] = len(self.images) - 1

            async def preview(act=act):
                nonlocal before
                before = await self.eyes.get(now())
                act["draft_at"] = now()
                if self.save:
                    self.images.append(before.frame.rgb)
                    act["draft_frame"] = len(self.images) - 1

            await self.deliver(
                act, lambda: not req.cancel.is_set() and not req.error, preview
            )
            seq = before.frame.seq
            while True:
                if req.cancel.is_set() or req.error:
                    act["interrupted"] = True
                    return
                after = await self.eyes.get(self.boundary, seq)
                if req.cancel.is_set() or req.error:
                    act["interrupted"] = True
                    return
                seq = after.frame.seq
                mismatch = None
                if self.mode.verify in ("learned", "status"):
                    verdict, raw = self.eyes.vision.judge(
                        before.view, after.view, goal, kind
                    )
                    if (
                        self.mode.verify == "learned"
                        and kind == "save"
                        and verdict == "accept"
                    ):
                        mismatch = await asyncio.to_thread(
                            self.eyes.vision.receipt.changed,
                            before.frame.rgb,
                            after.frame.rgb,
                        )
                        if mismatch >= 0.5:
                            verdict = "retry"
                elif self.mode.verify == "pixel":
                    raw = frame_delta(before.frame.rgb, after.frame.rgb)
                    verdict = "accept" if raw["changed"] else "wait"
                else:
                    verdict, raw = "accept", None
                check = {
                    "seq": seq,
                    "verdict": verdict,
                    "raw": raw,
                    "at": now(),
                    "capture_ms": round(after.frame.ms, 3),
                    "vision_ms": ms(after.end - after.start),
                }
                if mismatch is not None:
                    check["mismatch"] = mismatch
                # Content comparison may have awaited a worker while submit()
                # invalidated this request. Keep physical evidence and its
                # timestamps for audit, but it is not a live terminal outcome.
                interrupted = req.cancel.is_set() or bool(req.error)
                if interrupted:
                    act["interrupted"] = check["interrupted"] = True
                act["checks"].append(check)
                if self.save:
                    self.images.append(after.frame.rgb)
                    check["frame"] = len(self.images) - 1
                if interrupted:
                    return
                if verdict != "wait":
                    break
                if now() - act["sent"] > 1.2:
                    raise TimeoutError("effect timeout")
            if verdict == "retry":
                failures += 1
                if failures > 2:
                    raise LookupError("retry budget")
                continue
            if kind != "page":
                return
        raise LookupError("action budget")
