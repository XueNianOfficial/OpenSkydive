"""A single input writer with live, versioned memory. No simulator labels enter it."""

import asyncio
import threading
from functools import partial
from time import perf_counter as now

from ..paired.evidence import require
from ..recall import COMMANDS, WAIT
from ..recall.verified import ONLINE_PUBLICATION, VerifiedMemory
from ..relay import APPS, BUTTONS


async def drain(task, waiter=None, *, invalidate=None, cancelled=None):
    """Keep model hooks installed until physical work ends, even on repeated cancellation."""
    pending = {task}
    if waiter is not None:
        waiter.cancel()
        pending.add(waiter)
    if cancelled is not None and invalidate:
        invalidate()
    while pending:
        try:
            _, pending = await asyncio.wait(pending)
        except asyncio.CancelledError as exc:
            if cancelled is None:
                cancelled = exc
                if invalidate:
                    invalidate()
    try:
        value = task.result()
    except BaseException as exc:
        if cancelled is not None:
            raise cancelled from exc
        raise
    if cancelled is not None:
        raise cancelled
    return value


async def interrupt_comparison(model, compare, revise, clock, trace):
    """Stop the real comparison thread after forward, before sigmoid and delivery."""
    loop = asyncio.get_running_loop()
    staged = asyncio.Event()
    release = threading.Event()

    def hold(module, inputs, output):
        trace["forward_at"] = clock()
        trace["logit"] = float(output[0])
        loop.call_soon_threadsafe(staged.set)
        if not release.wait(4):
            raise TimeoutError("comparison barrier not released")
        trace["released_at"] = clock()

    with model.register_forward_hook(hold):
        task = asyncio.create_task(asyncio.to_thread(compare))
        waiter = asyncio.create_task(staged.wait())
        cancelled = None
        try:
            await asyncio.wait([task, waiter], return_when=asyncio.FIRST_COMPLETED)
            if staged.is_set():
                revise()
        except asyncio.CancelledError as exc:
            cancelled = exc
        finally:
            release.set()
            mismatch = await drain(task, waiter, cancelled=cancelled)
    return mismatch


class ObservedMemory(VerifiedMemory):
    """Keep the reviewed commit check intact. Instrument only its off-loop candidate."""

    def __init__(self, run, models, clock, *, publication_schema=None):
        super().__init__(
            run,
            models.nets["delta"],
            models.nets["gate"],
            clock,
            publication_schema=publication_schema,
        )
        self.loop = asyncio.get_running_loop()
        self.staged = asyncio.Event()
        self.resume = threading.Event()
        self.resume.set()
        self.record = None
        self.previous = None

    def _candidate(self, session, scores):
        trace = self.record
        trace["worker_start"] = self.clock()

        def gate(module, inputs, output):
            trace["gate_logits"] = output.tolist()

        def result(module, inputs, output):
            trace["candidate_logits"] = output[0][0, 0].tolist()

        with (
            self.gate.register_forward_hook(gate),
            session.model.register_forward_hook(result),
        ):
            staged = super()._candidate(session, scores)
        trace["computed"] = self.clock()
        if not self.resume.is_set():
            # Controlled interleaving: a replacement arrives after the real
            # forward but before the worker can return its staged state.
            self.loop.call_soon_threadsafe(self.staged.set)
            if not self.resume.wait(4):
                raise TimeoutError("revision barrier not released")
        trace["worker_end"] = self.clock()
        return staged

    async def delivery(self, ticket, live, condition, revise):
        trace = {
            "queued": self.clock(),
            "version": ticket.version,
            "ordinal": ticket.ordinal,
        }
        if self.previous is not None:
            trace["redelivery"] = {
                "version": self.previous.version,
                "ordinal": self.previous.ordinal,
                "at": self.clock(),
                "result": await self.consume(self.previous, live),
                "end": self.clock(),
            }
        self.previous = ticket
        self.record = trace
        self.staged.clear()
        if condition == "candidate":
            self.resume.clear()

        async def deliver():
            # Record the actual fixed consumer, including a deliberate None,
            # and whether shutdown evidence existed at the point of delivery.
            trace["receipt_publication_schema"] = self._publication_schema
            trace["live_producer_end"] = "producer_end" in live
            trace["start"] = self.clock()
            result = await self.consume(ticket, live)
            trace.update(end=self.clock(), result=result)
            trace["duplicate"] = await self.consume(ticket, live)
            trace["duplicate_end"] = self.clock()

        task = asyncio.create_task(deliver())
        waiter = None
        cancelled = None

        def abort():
            # An aborted episode has no next valid request. Invalidate before
            # the candidate can cross the event loop's final publication check.
            self.submit(self.version + 1)

        try:
            if condition == "at_receipt":
                revise()
            if condition == "candidate":
                waiter = asyncio.create_task(self.staged.wait())
                await asyncio.wait([task, waiter], return_when=asyncio.FIRST_COMPLETED)
                if self.staged.is_set():
                    trace["in_flight_duplicate"] = {
                        "at": self.clock(),
                        "result": await self.consume(ticket, live),
                        "end": self.clock(),
                    }
                    revise()
        except asyncio.CancelledError as exc:
            cancelled = exc
        except BaseException:
            abort()
            raise
        finally:
            self.resume.set()
            try:
                await drain(task, waiter, invalidate=abort, cancelled=cancelled)
            finally:
                self.record = None
        return trace


def foreground(view):
    scores = view.scores[len(BUTTONS) : len(BUTTONS) + len(APPS)]
    require(int((scores >= 0.5).sum()) == 1, "foreground ambiguous")
    return APPS[int(scores.argmax())]


class Actor:
    def __init__(self, name, eyes, dispatch, models, *, publication_contract=None):
        self.eyes = eyes
        self.dispatch = dispatch
        self.j = eyes.journal
        self.j.run = name
        self.j.requests = []
        self.j.actions = []
        self.j.commands = []
        self.j.attempts = []
        self.j.transactions = []
        self.j.queries = []
        schema = None
        if publication_contract is not None:
            require(
                type(publication_contract) is dict
                and set(publication_contract)
                == {"format", "publication", "publication_lifecycle"}
                and publication_contract["format"] == ONLINE_PUBLICATION
                and publication_contract["publication"] is True
                and publication_contract["publication_lifecycle"] is True
                and self.eyes.signal.lifecycle is True,
                "inconsistent live publication contract",
            )
            schema = publication_contract["format"]
            self.j.format = schema
            self.j.publication = publication_contract["publication"]
            self.j.publication_lifecycle = publication_contract["publication_lifecycle"]
        self.memory = ObservedMemory(name, models, self.j.at, publication_schema=schema)
        self.receipt_model = models.vision.receipt

    @property
    def version(self):
        return self.memory.version

    def submit(self, purpose):
        at = self.j.at()
        if self.j.requests:
            self.j.requests[-1]["invalidated_at"] = at
            self.j.requests[-1]["end"] = at
        self.memory.submit(self.version + 1)
        self.j.requests.append(
            {
                "version": self.version,
                "purpose": purpose,
                "submitted_at": at,
                "registered_at": self.j.at(),
                "invalidated_at": None,
            }
        )
        self.eyes.demand(self.version, None)
        return self.version

    def command(self, obs, event, purpose):
        start = self.j.at()
        logits = self.memory.command(obs.view.scores, COMMANDS[event])
        p = int(logits.argmax())
        row = {
            "version": self.version,
            "seq": obs.frame.seq,
            "event": event,
            "purpose": purpose,
            "start": start,
            "end": self.j.at(),
            "proposal": p,
            "logits": logits.tolist(),
        }
        self.j.commands.append(row)
        return row

    def evidence(self):
        # Keep the actual event-loop lists live until the commit check. Only
        # the capture metadata up to the terminal frame is needed. No RGB I/O.
        j = self.j
        live = {
            **{
                k: getattr(j, k)
                for k in (
                    "run",
                    "requests",
                    "actions",
                    "boundaries",
                    "readings",
                    "reads",
                    "receipts",
                )
            },
            "captures": [
                {"seq": f.seq, "start": j.at(f.start), "end": j.at(f.end)}
                for f in j.frames
            ],
        }
        if self.memory._publication_schema is not None:
            live.update(
                format=j.format,
                publication=j.publication,
                publication_lifecycle=j.publication_lifecycle,
            )
            if hasattr(j, "producer_end"):
                live["producer_end"] = j.producer_end
        return live

    def eligible(self, owner, obs, kind):
        self.eyes.feed.check()
        reason = "ready"
        if owner != self.version:
            reason = "obsolete"
        elif (
            obs.generation != self.eyes._fresh_generation
            or obs.source_start < self.eyes._fresh_after
        ):
            reason = "changed_view"
        self.j.attempts.append(
            {
                "at": self.j.at(),
                "kind": kind,
                "seq": obs.frame.seq,
                "owner": owner,
                "current": self.version,
                "generation": self.eyes._fresh_generation,
                "observation_generation": obs.generation,
                "reason": reason,
            }
        )
        return reason == "ready"

    def begin(self, owner, obs, kind, goal, value):
        require(owner == self.version, "stale input")
        self.eyes.demand(owner, goal)
        index = len(self.j.actions)
        action = {
            "kind": kind,
            "input": value,
            "goal": goal,
            "seq": obs.frame.seq,
            "version": owner,
            "checks": [],
        }
        self.j.actions.append(action)
        ticket = None
        if kind == "save":
            action["expect_start"] = self.j.at()
            ticket = self.memory.expect(owner, index, goal)
            action["expected_at"] = self.j.at()
        self.stamp(action, "issue")
        return action, ticket

    def stamp(self, act, phase):
        stamp = now()
        self.eyes.mark({"version": act["version"], phase: stamp}, phase)
        act[phase] = self.j.at(stamp)
        return stamp

    async def verify(self, act, before, sent, on_wait=None, on_compare=None):
        """Observe a previously issued input to termination, even after supersession."""
        previous = before.frame.seq
        async with asyncio.timeout(2):
            while True:
                after = await self.eyes.get(sent, previous)
                verdict, raw = self.eyes.vision.judge(
                    before.view, after.view, act["goal"], act["kind"]
                )
                check = {"seq": after.frame.seq, "verdict": verdict, "raw": raw}
                if verdict == "accept" and act["kind"] == "save":
                    compare = self.eyes.vision.receipt.changed
                    draft_rgb = before.frame.rgb
                    saved_rgb = after.frame.rgb
                    if on_compare is None:
                        mismatch = await drain(
                            asyncio.create_task(
                                asyncio.to_thread(compare, draft_rgb, saved_rgb)
                            )
                        )
                    else:
                        trace = {}
                        check["comparison"] = trace
                        mismatch = await interrupt_comparison(
                            self.receipt_model,
                            partial(compare, draft_rgb, saved_rgb),
                            partial(on_compare, after),
                            self.j.at,
                            trace,
                        )
                    check["mismatch"] = mismatch
                    if mismatch >= 0.5:
                        check["verdict"] = "retry"
                check["at"] = self.j.at()
                act["checks"].append(check)
                if verdict != "wait":
                    return after
                if on_wait is not None:
                    on_wait(after)
                    on_wait = None
                previous = after.frame.seq

    async def save(self, obs, role, text, condition):
        """One attempt per job. Preserve refusal, corruption and lost authority."""
        owner = self.version
        goal = foreground(obs.view)
        tx = {
            "version": owner,
            "condition": condition,
            "role": role,
            "goal": goal,
            "seq": obs.frame.seq,
            "ordinal": None,
            "revision": None,
            "delivery": None,
        }
        self.j.transactions.append(tx)

        def revise(reading):
            require(tx["revision"] is None, "duplicate revision")
            tx["revision"] = self.submit("change_while_paused")
            self.command(reading, 4 - role, "revision")

        if condition == "before_issue":
            revise(obs)
        if not self.eligible(owner, obs, "save"):
            return tx
        action, ticket = self.begin(owner, obs, "save", goal, text)
        tx["ordinal"] = ticket.ordinal
        draft = None

        async def preview():
            nonlocal draft
            draft = await self.eyes.get(now())
            action.update(draft_seq=draft.frame.seq, draft_at=self.j.at())
            if condition == "before_enter":
                revise(draft)

        def valid():
            ok = owner == self.version
            action.setdefault("guards", []).append([self.j.at(), ok])
            return ok

        await self.dispatch("save", text, valid, preview)
        sent = self.stamp(action, "sent")
        if owner != self.version:
            action["interrupted"] = True
            final = draft
        else:
            require(draft is not None, "missing draft")
            if condition == "before_wait":
                revise(draft)
            final = await self.verify(
                action,
                draft,
                sent,
                revise if condition == "after_wait" else None,
                revise if condition == "in_comparison" else None,
            )
        self.eyes.demand(owner, None)
        tx["receipt_at"] = self.j.at()
        trace = await self.memory.delivery(
            ticket, self.evidence(), condition, lambda: revise(final)
        )
        tx["delivery"] = trace
        if action["checks"]:
            self.j.commands.append(
                {
                    "purpose": "receipt",
                    "event": 1,
                    "seq": final.frame.seq,
                    "version": owner,
                    "ordinal": ticket.ordinal,
                    "at": trace["end"],
                    "committed": trace["result"] == "committed",
                }
            )
        return tx

    async def query(self, event, role, *, switch=False, displace=None):
        """Propose with Delta. Only a current proposal and current image can drive input."""
        owner = self.submit("resume" if event == 6 else "other_role")
        start = now()
        obs = await self.eyes.get(start)
        command = self.command(obs, event, "resume" if event == 6 else "other_role")
        query = {
            "start": self.j.at(start),
            "first_command": len(self.j.commands) - 1,
            "first_action": len(self.j.actions),
            "initial_role": role,
            "initial_seq": obs.frame.seq,
            "displaced": False,
        }
        self.j.queries.append(query)
        if switch:
            self.submit("change_before_click")
        if displace:
            await displace()
            self.eyes.request_fresh()
            query["displaced"] = True
        if not self.eligible(owner, obs, "navigate"):
            obs = await self.eyes.get(now())
            if owner != self.version:
                owner = self.version
                role = 1 - role
                command = self.command(obs, 3 + role, "change_before_click")
            require(self.eligible(owner, obs, "navigate"), "replacement also expired")
        query.update(
            role=role,
            version=owner,
            command=len(self.j.commands) - 1,
            proposal=command["proposal"],
            ready=self.j.at(),
        )
        if command["proposal"] != WAIT:
            goal = APPS[command["proposal"]]
            for attempt in range(3):
                if attempt:
                    require(
                        self.eligible(owner, obs, "navigate"), "stale post-click view"
                    )
                kind, xy = obs.view.locate(goal)
                action, _ = self.begin(owner, obs, kind, goal, list(xy))
                await self.dispatch(kind, xy, lambda: owner == self.version, None)
                sent = self.stamp(action, "sent")
                obs = await self.verify(action, obs, sent)
                self.eyes.demand(owner, None)
                if action["checks"][-1]["verdict"] == "accept" and kind == "open":
                    break
        query.update(action_end=len(self.j.actions), end=self.j.at())
        return query
