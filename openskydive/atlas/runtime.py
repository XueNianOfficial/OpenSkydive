"""Two clocks: plan generation per utterance, pixel grounding per click."""

import asyncio
from time import perf_counter as now

from . import MEMORIZE
from .actions import FastInterrupt, verify_transition
from .agent import Agent, Unresolved


class Session:
    def __init__(self, env, eye, save=False, teacher=None, verify=False):
        self.env = env
        self.agent = Agent(eye)
        self.teacher = teacher
        self.verify = verify
        self.save = save
        self.history = []
        self.frames = []
        self.queue = []
        self.events = []
        self.prompt = ""
        self.raw = ""
        self._lock = asyncio.Lock()
        self._step = asyncio.Lock()
        self.request_id = 0

    def install(self, text, raw, alias="常用", *, epoch=None):
        if epoch is None:
            self.request_id += 1
            epoch = self.agent.interrupt()
        if not self.agent.install(epoch, raw, alias):
            return False
        self.prompt = text
        self.raw = raw
        self.events.append(
            {"at": len(self.history), "text": text, "raw": raw, "type": "plan"}
        )
        return True

    async def preempt(self, text=""):
        """Invalidate proposals immediately, then drain any already-issued action."""
        t0 = now()
        self.request_id += 1
        epoch = self.agent.interrupt()
        cancel = getattr(self.env, "cancel_active", None)
        async with self._lock:
            if cancel is not None:
                await cancel()
        ms = (now() - t0) * 1000
        self.events.append(
            {
                "at": len(self.history),
                "text": text,
                "epoch": epoch,
                "hard_stop": FastInterrupt.is_hard_stop(text),
                "ms": round(ms, 3),
                "type": "preempt",
            }
        )
        return epoch, ms

    def update(self, text, embedding, alias="常用"):
        gate = self.agent.update(embedding, alias)
        self.events.append(
            {"at": len(self.history), "text": text, "gate": gate, "type": "memory"}
        )
        self.queue.append(f"{text}  ·  {gate:.3f}")
        return gate

    async def one(self, replace=None):
        # Eye has one pinned input buffer and one graph output. Never overlap
        # two proposals, even while a newer request is invalidating the old one.
        epoch = self.agent.epoch
        async with self._step:
            if epoch == self.agent.epoch and self.agent.pending:
                await self._one(epoch, replace)

    async def _one(self, epoch, replace):
        # Unified no-'@' memory step: execute soft visual memory write without clicking.
        if self.agent.pending.startswith(MEMORIZE):
            if self.teacher is None:
                raise Unresolved("memory step requires text encoder")
            emb = (await asyncio.to_thread(self.teacher.text, [self.prompt]))[0]
            async with self._lock:
                if epoch != self.agent.epoch or not self.agent.pending.startswith(
                    MEMORIZE
                ):
                    return
                self.update(self.prompt, emb, getattr(self.agent, "alias", "常用"))
                self.agent.pending = self.agent.pending[1:]
                self.agent.epoch += 1
            return

        start = now()
        frame = await self.env.observe()
        if epoch != self.agent.epoch:
            return
        before = now()
        slow = self.teacher if self.agent.turns >= 2 else None
        try:
            proposal = await asyncio.to_thread(self.agent.propose, frame.rgb, slow)
        except Unresolved:
            if self.agent.epoch != epoch:
                return
            if self.teacher is None or slow is not None:
                raise
            slow = self.teacher
            proposal = await asyncio.to_thread(self.agent.propose, frame.rgb, slow)
        if epoch != self.agent.epoch:
            return
        proposal.trace["teacher"] = slow is not None
        if replace is not None:
            self.install(*replace)
        async with self._lock:
            if not self.agent.valid(proposal):
                self.events.append(
                    {
                        "type": "discard",
                        "at": len(self.history),
                        "token": proposal.token,
                    }
                )
                self.queue.append("旧动作已丢弃")
                return
            # Atomic primitive boundary protected by _lock for multi-writer safety.
            prompt, raw = self.prompt, self.raw
            issue = now()
            await self.env.click(proposal.xy)
            clicked = now()
            verified = True
            transition = None
            if self.verify and self.agent.valid(proposal):
                after = await self.env.observe()
                verified, transition = verify_transition(
                    frame.rgb, after.rgb, proposal.xy
                )
                if not verified and self.agent.valid(proposal):
                    # A slow repaint does not justify a second physical click.
                    self.events.append(
                        {
                            "type": "verify_retry",
                            "at": len(self.history),
                            "token": proposal.token,
                            "transition": transition,
                        }
                    )
                    newer = getattr(self.env, "observe_next", None)
                    after = (
                        await newer(after.seq) if newer else await self.env.observe()
                    )
                    verified, transition = verify_transition(
                        frame.rgb, after.rgb, proposal.xy
                    )
            end = now()
            stale = not self.agent.valid(proposal)
            if not stale and verified:
                self.agent.commit(proposal)
            trace = proposal.trace
            trace.update(
                seq=frame.seq,
                capture=frame.ms,
                wait=(before - start) * 1000,
                dispatch=(issue - before) * 1000,
                execute=(clicked - issue) * 1000,
                cycle=(end - start) * 1000,
                prompt=prompt,
                raw=raw,
                notices=self.queue,
            )
            if self.verify:
                trace["verified"] = verified if transition is not None else None
                trace["transition"] = transition
                trace["verify_ms"] = (end - clicked) * 1000
            if stale:
                trace["preempted_after_dispatch"] = True
            self.queue = []
            self.history.append(trace)
            if self.save:
                self.frames.append(frame.rgb)
            if not stale and not verified:
                self.agent.interrupt()
                raise Unresolved("no visual change after click")

    async def finish(self):
        for _ in range(18):
            if not self.agent.pending:
                return
            await self.one()
        raise Unresolved("budget")
