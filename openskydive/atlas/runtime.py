"""Two clocks: plan generation per utterance, pixel grounding per click."""

import asyncio
from time import perf_counter as now

from .agent import Agent, Unresolved


class Session:
    def __init__(self, env, eye, save=False, teacher=None):
        self.env = env
        self.agent = Agent(eye)
        self.teacher = teacher
        self.save = save
        self.history = []
        self.frames = []
        self.queue = []
        self.events = []

    def install(self, text, raw, alias="常用"):
        epoch = self.agent.interrupt()
        self.agent.install(epoch, raw, alias)
        self.prompt = text
        self.raw = raw
        self.events.append(
            {"at": len(self.history), "text": text, "raw": raw, "type": "plan"}
        )

    def update(self, text, embedding, alias="常用"):
        gate = self.agent.update(embedding, alias)
        self.events.append(
            {"at": len(self.history), "text": text, "gate": gate, "type": "memory"}
        )
        self.queue.append(f"{text}  ·  {gate:.3f}")
        return gate

    async def one(self, replace=None):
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
        if not self.agent.valid(proposal):
            self.events.append(
                {"type": "discard", "at": len(self.history), "token": proposal.token}
            )
            self.queue.append("旧动作已丢弃")
            return
        # Atomic primitive boundary: no other writer may commit until this click returns.
        issue = now()
        await self.env.click(proposal.xy)
        end = now()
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
