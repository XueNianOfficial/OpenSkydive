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
        self._verify_retries = 0

    def install(self, text, raw, alias="常用"):
        epoch = self.agent.interrupt()
        self.agent.install(epoch, raw, alias)
        self.prompt = text
        self.raw = raw
        self._verify_retries = 0
        self.events.append(
            {"at": len(self.history), "text": text, "raw": raw, "type": "plan"}
        )

    async def preempt(self, text=""):
        """Sub-millisecond preemption: invalidate in-flight proposals and release held inputs."""
        t0 = now()
        epoch = self.agent.interrupt()
        cancel = getattr(self.env, "cancel_active", None)
        if cancel is not None:
            async with self._lock:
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
        # Unified no-'@' memory step: execute soft visual memory write without clicking.
        if self.agent.pending.startswith(MEMORIZE):
            if self.teacher is None:
                raise Unresolved("memory step requires text encoder")
            epoch = self.agent.epoch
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
        before = now()
        epoch = self.agent.epoch
        slow = self.teacher if self.agent.turns >= 2 else None
        try:
            proposal = await asyncio.to_thread(self.agent.propose, frame.rgb, slow)
        except Unresolved:
            if self.teacher is None or slow is not None or self.agent.epoch != epoch:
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
            issue = now()
            await self.env.click(proposal.xy)
            end = now()
            verified = True
            transition = None
            if self.verify:
                after = await self.env.observe()
                verified, transition = verify_transition(
                    frame.rgb, after.rgb, proposal.xy
                )
            if self.verify and not verified and self._verify_retries < 1:
                self._verify_retries += 1
                self.events.append(
                    {
                        "type": "verify_retry",
                        "at": len(self.history),
                        "token": proposal.token,
                        "transition": transition,
                    }
                )
                return
            self._verify_retries = 0
            self.agent.commit(proposal)
            trace = proposal.trace
            trace.update(
                seq=frame.seq,
                capture=frame.ms,
                wait=(before - start) * 1000,
                dispatch=(issue - before) * 1000,
                execute=(end - issue) * 1000,
                cycle=(end - start) * 1000,
                prompt=self.prompt,
                raw=self.raw,
                notices=self.queue,
            )
            if self.verify:
                trace["verified"] = verified
                trace["transition"] = transition
            self.queue = []
            self.history.append(trace)
            if self.save:
                self.frames.append(frame.rgb)

    async def finish(self):
        for _ in range(18):
            if not self.agent.pending:
                return
            await self.one()
        raise Unresolved("budget")
