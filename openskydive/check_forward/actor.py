"""Additional expiry fences around the original Delta actor and verified consumer."""

from asyncio import CancelledError
from copy import copy
from threading import get_ident
from time import perf_counter

from ..online.actor import Actor, ObservedMemory, foreground
from ..recall import COMMANDS, WAIT
from ..recall.verified import ONLINE_PUBLICATION, VerifiedMemory
from ..relay import APPS
from . import require
from .ledger import VISIBLE, Expired


class GuardedMemory(ObservedMemory):
    """Guard the actual assignment in VerifiedMemory.consume, after both validations."""

    def __init__(self, name, models, clock, ledger):
        self.ledger = ledger
        self._state = None
        self._ticket = None
        self._live = None
        loop_thread = get_ident()

        def observed_clock():
            at = clock()
            # With staging disabled the original consume path calls this on
            # the loop exactly at the starts of its two evidence validations.
            if self._ticket is not None and get_ident() == loop_thread:
                self.ledger.event(
                    "validation",
                    action=self._ticket.ordinal,
                    journal_at=at,
                    revision=self.revision,
                    version=self.version,
                    visible={k: len(self._live[k]) for k in VISIBLE if k in self._live},
                    terminal="producer_end" in self._live,
                )
            return at

        super().__init__(
            name, models, observed_clock, publication_schema=ONLINE_PUBLICATION
        )
        require(self._lane is None, "latest-only staging is disabled")

    @property
    def session(self):
        return self._state

    @session.setter
    def session(self, candidate):
        if self._state is None:  # VerifiedMemory.__init__, before any submission.
            self._state = candidate
            return
        ticket = self._ticket
        require(
            ticket is not None
            and ticket.version == self.version == self.ledger.owner.version,
            "unowned state exchange",
        )

        def publish():
            self._state = candidate

        self.ledger.demand("commit", exchange=publish, action=ticket.ordinal)

    async def consume(self, ticket, journal):
        require(self._ticket is None, "overlapping consumer")
        if (
            self.pending is not None
            and self.pending is ticket
            and not self.ledger.allowed("delivery", action=ticket.ordinal)
        ):
            self.pending = None
            return "obsolete"
        self._ticket, self._live = ticket, journal
        try:
            return await super().consume(ticket, journal)
        except Expired:
            # Only the final setter can raise this. Nothing has been exchanged.
            self.ledger.event("discard_candidate", action=ticket.ordinal)
            return "obsolete"
        finally:
            self._ticket = self._live = None

    def command(self, scores, message):
        if self.ledger.boot:
            return super().command(scores, message)
        # Session.advance replaces hidden tensors. Preserve the original state if
        # the sender inserts a revision while the synchronous model is running.
        call, command = self.ledger.calls[-1]["id"], COMMANDS.index(message)
        self.ledger.demand("proposal", call=call, command=command)
        stage = copy(self)
        stage._state = copy(self.session)
        logits = VerifiedMemory.command(stage, scores, message)

        def publish():
            self._state = stage._state
            self.pending = stage.pending
            self.revision = stage.revision

        if not self.ledger.allowed(
            "command_state", exchange=publish, call=call, command=command
        ):
            self.ledger.event(
                "discard_command", call=call, command=command, logits=logits.tolist()
            )
            raise Expired("superseded during command")
        return logits


class StudyActor(Actor):
    def __init__(self, name, eyes, dispatch, models):
        contract = {
            "format": ONLINE_PUBLICATION,
            "publication": True,
            "publication_lifecycle": True,
        }
        super().__init__(name, eyes, dispatch, models, publication_contract=contract)
        self.ledger = eyes.ledger
        # Install before the first request; reuse the original constructor checks.
        self.memory = GuardedMemory(name, models, self.j.at, self.ledger)

    def submit(self, purpose):
        version = super().submit(purpose)
        self.ledger.current = version
        return version

    def begin(self, owner, obs, kind, goal, value):
        self.ledger.demand(
            "dispatch", operation=kind, frame=obs.frame.seq, action=len(self.j.actions)
        )
        return super().begin(owner, obs, kind, goal, value)

    async def observe(self, purpose):
        if not self.ledger.boot:
            self.ledger.demand("start_read", purpose=purpose)
        with self.ledger.reading(purpose):
            return await self.eyes.get(perf_counter())

    def propose(self, obs, command, purpose):
        call = self.ledger.calls[-1]
        require(
            call["frame"] == obs.frame.seq and call["disposition"] == "available",
            "observation is not for a command",
        )
        require(self.ledger.owner.version == call["version"], "command owner changed")
        try:
            result = self.command(obs, command, purpose)
        except Expired:
            self.ledger.event("proposal_aborted", call=call["id"], command=command)
            raise
        self.ledger.event("command", call=call["id"], index=len(self.j.commands) - 1)
        return result

    async def verify_issued(self, action, before, sent):
        first = len(self.j.receipts)
        with self.ledger.reading("verify", len(self.j.actions) - 1):
            try:
                return await super().verify(action, before, sent)
            except TimeoutError as exc:
                # Actor.verify drains its off-loop comparison even on cancellation.
                # A finished model call need not have reached the action's checks.
                if len(self.j.receipts) != first:
                    last = self.ledger.calls[-1]
                    require(
                        isinstance(exc.__cause__, CancelledError)
                        and len(self.j.receipts) == first + 1
                        and action["kind"] == "save"
                        and last["action"] == self.ledger.action
                        and "read" in last
                        and last["check"] == len(action["checks"]),
                        "ambiguous interrupted comparison",
                    )
                    action["comparison_timeout"] = {
                        "call": last["id"],
                        "check": last["check"],
                        "effect": len(self.j.effects) - 1,
                        "receipt": first,
                        "drained": self.j.at(),
                    }
                raise

    async def send(self, action, value, guard, preview=None):
        ordinal = len(self.j.actions) - 1
        self.ledger.event("dispatch_start", action=ordinal)
        await self.dispatch(action["kind"], value, guard, preview)
        sent = self.stamp(action, "sent")
        self.ledger.event(
            "dispatch_return",
            action=ordinal,
            blocked=action.get("input_blocked", False),
        )
        return sent

    async def save_once(self, obs, role, text):
        """No callback-based revision. External arrivals can also interrupt before guard one."""
        owner = self.ledger.owner.version
        goal = foreground(obs.view)
        tx = {
            "version": owner,
            "role": role,
            "goal": goal,
            "seq": obs.frame.seq,
            "ordinal": None,
            "delivery": None,
        }
        self.j.transactions.append(tx)
        if not self.eligible(owner, obs, "save"):
            return
        action, ticket = self.begin(owner, obs, "save", goal, text)
        tx["ordinal"] = ticket.ordinal
        draft = None

        async def preview():
            nonlocal draft
            with self.ledger.reading("draft", ticket.ordinal):
                draft = await self.eyes.get(perf_counter())
            action.update(draft_seq=draft.frame.seq, draft_at=self.j.at())

        def guard():
            guards = action.setdefault("guards", [])
            allowed = self.ledger.allowed(
                "save_guard", action=ticket.ordinal, index=len(guards)
            )
            ok = allowed and owner == self.version
            guards.append([self.j.at(), ok])
            if not ok:
                action["input_blocked"] = True
            return ok

        sent = await self.send(action, text, guard, preview)
        current = self.ledger.allowed("save_return", action=ticket.ordinal)
        if action.get("input_blocked") or owner != self.version or not current:
            action["interrupted"] = True
        else:
            require(draft is not None, "missing draft")
            await self.verify_issued(action, draft, sent)
        self.eyes.demand(owner, None)
        tx["receipt_at"] = self.j.at()
        # Neither ordinary nor delayed saves use a revision barrier. The fault is
        # private to Desktop; the consumer needs no condition or outcome label.
        trace = await self.memory.delivery(ticket, self.evidence(), "external", None)
        tx["delivery"] = trace
        if action["checks"]:
            self.j.commands.append(
                {
                    "purpose": "receipt",
                    "event": 1,
                    "seq": action["checks"][-1]["seq"],
                    "version": owner,
                    "ordinal": ticket.ordinal,
                    "at": trace["end"],
                    "committed": trace["result"] == "committed",
                }
            )

    async def navigate(self, obs, event):
        owner = self.ledger.owner.version
        command = self.propose(obs, event, "resume" if event == 6 else "other_role")
        query = {
            "version": owner,
            "initial_seq": obs.frame.seq,
            "command": len(self.j.commands) - 1,
            "proposal": command["proposal"],
            "first_action": len(self.j.actions),
        }
        self.j.queries.append(query)
        try:
            if not self.eligible(owner, obs, "navigate"):
                # Never replace a version inside the old query. A displacement
                # alone gets one new image and retains the original proposal.
                self.ledger.demand("reread")
                obs = await self.observe("reread")
                query["reread_seq"] = obs.frame.seq
                if not self.eligible(owner, obs, "navigate"):
                    return
            query["ready"] = self.j.at()
            if command["proposal"] == WAIT:
                return
            goal = APPS[command["proposal"]]
            for i in range(3):
                if i and not self.eligible(owner, obs, "navigate"):
                    return
                self.ledger.demand("locate", frame=obs.frame.seq)
                kind, xy = obs.view.locate(goal)
                action, _ = self.begin(owner, obs, kind, goal, list(xy))
                sent = await self.send(action, xy, lambda: owner == self.version)
                if action.get("input_blocked"):
                    action["interrupted"] = True
                    break
                obs = await self.verify_issued(action, obs, sent)
                self.eyes.demand(owner, None)
                if kind == "open" and action["checks"][-1]["verdict"] == "accept":
                    break
        finally:
            query.update(action_end=len(self.j.actions), end=self.j.at())

    async def handle(self, instruction):
        require(instruction.request == self.ledger.owner.request, "wrong message")
        obs = await self.observe("initial")
        if instruction.text is None:
            await self.navigate(obs, instruction.commands[0])
        else:
            pause, select = instruction.commands
            self.propose(obs, pause, "pause")
            self.propose(obs, select, "select")
            await self.save_once(obs, select - 3, instruction.text)
