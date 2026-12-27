"""Independent external sender, loop-owned registration, one executor including settle."""

import asyncio

from . import MS, require
from .authority import Owner, Sender
from .ledger import Expired
from .plan import layout_at


class Driver:
    def __init__(self, actor, desk):
        self.actor, self.desk = actor, desk
        self.ledger = actor.ledger
        self.inbox = self.ledger.inbox
        self.queue = asyncio.Queue()
        self.notified = asyncio.Event()
        self.ready = {}
        self.last_release = None
        self.last_setup = None
        self.t0 = None
        self.sender = None

    async def initialize(self, spec, layout):
        row = layout_at(spec, layout)
        self.ledger.event("init_start")
        for i, (name, side, event) in enumerate(spec["init"], 1):
            self.actor.submit("init")
            page = row["a"] if side == "a" else 1 - row["a"]
            await self.desk.arrange(row[name], page, i, None, slot=i - 4)
            obs = await self.actor.observe("init")
            self.actor.command(obs, event, "init")
        await self.desk.settle()
        self.ledger.event("init_end")
        self.ledger.boot = False

    def register(self, arrival):
        """Synchronous. Task execution, page setup and draining are never awaited here."""
        item = arrival.item
        serial = arrival.serial
        request = item.value.request if item.kind == "request" else None
        self.ledger.event("received", request=request, serial=serial, slot=item.slot)
        if item.kind == "setup":
            self.queue.put_nowait((item, None))
        elif item.kind in ("request", "close"):
            start = self.ledger.now()
            version = self.actor.submit(
                "external" if request is not None else "slot_close"
            )
            self.ledger.event(
                "registered",
                request=request,
                serial=serial,
                start=start,
                version=version,
                slot=item.slot,
            )
            if request is not None:
                self.queue.put_nowait((item, Owner(request, version, item.value.close)))
        else:
            require(item.kind == "end", "unexpected sender message")
            self.queue.put_nowait((item, None))

    async def receive(self):
        try:
            while True:
                await self.notified.wait()
                self.notified.clear()
                if self.sender.error is not None:
                    raise self.sender.error
                while (record := self.inbox.take()) is not None:
                    self.register(record)
                    if record.item.kind == "end":
                        return
        except BaseException:
            self.inbox.stop()
            raise

    async def setup(self, item):
        f = item.value
        self.ledger.event("setup_start", slot=f.slot)
        reason = None
        if any(
            t is not None and t >= item.due
            for t in (self.last_release, self.last_setup)
        ):
            reason = "prior_not_drained"
        elif self.ledger.now() >= f.ready_before:
            reason = "too_late"
        else:
            await self.desk.arrange(f.foreground, f.page, f.tick, f.fault, slot=f.slot)
        ack = None
        if reason is None:
            ack = self.last_setup = self.desk.draws[-1]["ack"]
            if ack >= f.ready_before:
                reason = "late_ack"
        self.ready[f.slot] = reason is None
        self.ledger.event("setup_end", slot=f.slot, ack=ack, failure=reason)

    async def execute(self, item, owner):
        if not self.ready[item.slot]:
            self.ledger.event("setup_failed", request=owner.request)
            return
        permission = self.inbox.check(owner, self.actor.version)
        self.ledger.event(
            "worker_guard",
            request=owner.request,
            version=owner.version,
            checked=permission.at,
            latest=permission.latest,
            current=permission.version,
            reasons=permission.reasons,
        )
        if not permission.ok:
            self.ledger.event(
                "unstarted",
                request=owner.request,
                reasons=permission.reasons,
                checked=permission.at,
            )
            return
        with self.ledger.writing(owner):
            first = len(self.actor.j.actions)
            try:
                await self.actor.handle(item.value)
            except Expired as exc:
                self.ledger.event("withdrawn", point=str(exc))
            except TimeoutError:
                # A timed-out page or input operation has unknown effects. Only
                # an original read/verification timeout may end one request.
                if any("sent" not in a for a in self.actor.j.actions[first:]):
                    raise
                self.ledger.event("timeout")
                if first < len(self.actor.j.actions):
                    self.actor.j.actions[-1]["timed_out"] = True
            except (LookupError, ValueError) as exc:
                if str(exc) not in {"no target or page button", "foreground ambiguous"}:
                    raise
                self.ledger.event("unresolved", reason=str(exc))
            finally:
                self.ledger.event(
                    "handled",
                    first=first,
                    last=len(self.actor.j.actions),
                    version=owner.version,
                )
                self.ledger.event("settle_start")
                try:
                    await self.desk.settle()
                except BaseException as exc:
                    self.ledger.event("settle_error", error=type(exc).__name__)
                    raise
                self.ledger.event("settle_end")
        self.last_release = self.ledger.events[-1]["at"]

    async def write(self):
        try:
            while True:
                item, owner = await self.queue.get()
                if item.kind == "end":
                    return
                if item.kind == "setup":
                    await self.setup(item)
                else:
                    await self.execute(item, owner)
        except BaseException:
            self.inbox.stop()
            raise

    async def run(self, agenda, lead_ms, announce):
        require(not self.ledger.boot and self.t0 is None, "invalid driver start")
        loop = asyncio.get_running_loop()
        self.sender = Sender(
            self.inbox,
            agenda,
            lambda: loop.call_soon_threadsafe(self.notified.set),
        )
        finished = False
        try:
            await asyncio.to_thread(self.sender.start)
            ready = self.ledger.now()
            self.t0 = ready + lead_ms * MS
            self.sender.arm(self.t0)
            self.ledger.event(
                "armed", sender_ready=self.sender.ready_at, ready=ready, t0=self.t0
            )
            announce(self.t0)
            async with asyncio.TaskGroup() as group:
                group.create_task(self.receive())
                group.create_task(self.write())
            finished = True
        finally:
            self.sender.finish(abort=not finished)
            self.inbox.stop()
        self.ledger.event("finished")
        self.actor.j.requests[-1]["end"] = self.actor.j.end = self.actor.j.at()
