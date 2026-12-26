"""Adapt only vision scheduling. Relay retains its prompts, actions and verifier."""

import asyncio
from time import sleep

from ..duplex.streams import DuplexEyes, LanguageStream, Mode
from ..fastdecode.live import LIVE_MODES
from ..relay import APPS
from ..relay.runtime import MODES, Pipeline
from ..relay.streams import Eyes, plan
from .protocol import PROTOCOLS, SHARED, TRANSPORT, bind_and_publish
from .publication_audit import PUBLICATION_SCHEMA
from .record import Passive, RecordedQwen, RecordedVision

ARMS = ("serial", "parallel", "paced", "priority")


class Instrumented:
    """The same per-observation accounting for the original and paced producers."""

    def __init__(self, *args, journal, **kwargs):
        self.journal = journal
        self.version = 0
        self.goal = None
        self.busy = False
        super().__init__(*args, **kwargs)

    def demand(self, version, goal):
        if version < self.version:
            return
        self.version, self.goal = version, goal
        if isinstance(self, DuplexEyes):
            self.set_priority_target(version, goal)
        self.journal.demands.append([self.journal.at(), version, goal])

    def active(self, value):
        self.busy = value
        if isinstance(self, DuplexEyes):
            self.set_llm_active(value)

    def mark(self, act, key):
        if isinstance(self, DuplexEyes):
            if key == "issue":
                self.notify_action_dispatched()
            else:
                self.request_fresh(act[key])
        self.journal.boundaries.append(
            {
                "version": act["version"],
                "phase": key,
                "at": self.journal.at(act[key]),
                "generation": getattr(self, "_fresh_generation", 0),
            }
        )

    async def encode(self, frame, *args, **kwargs):
        j = self.journal
        entry = j.at()
        if isinstance(self, Eyes) and not self.continuous:
            j.frames.append(frame)
        roi = getattr(self, "priority_roi_encodes", 0)
        watchdog = getattr(self, "priority_watchdog_encodes", 0)
        busy, version, goal = self.busy, self.version, self.goal
        obs = await super().encode(frame, *args, **kwargs)
        reason = "normal"
        if getattr(obs, "cached", False):
            reason = "cache"
        elif getattr(self, "priority_roi_encodes", 0) > roi:
            reason = "target_roi"
        elif getattr(self, "priority_watchdog_encodes", 0) > watchdog:
            reason = "watchdog"
        row = {
            "entry": entry,
            "entry_seq": frame.seq,
            "version_at_entry": version,
            "goal_at_entry": goal,
            "busy_at_entry": busy,
            "seq": obs.frame.seq,
            "source": getattr(obs, "source_seq", obs.frame.seq),
            "source_start": j.at(getattr(obs, "source_start", obs.frame.start)),
            "generation": getattr(obs, "generation", 0),
            "start": j.at(obs.start),
            "end": j.at(obs.end),
            "reason": reason,
            "delta_l1": getattr(obs, "delta_l1", None),
        }
        if reason != "cache":
            row.update(scores=obs.view.scores.tolist(), cells=obs.view.cells.tolist())
        j.readings.append(row)
        return obs

    async def get(self, after, seq=0):
        j = self.journal
        start = j.at()
        async with asyncio.timeout(5):
            while True:
                obs = await super().get(after, seq)
                source = getattr(obs, "source_seq", obs.frame.seq)
                raw_start = getattr(obs, "source_start", obs.frame.start)
                generation = getattr(self, "_fresh_generation", 0)
                boundary = max(after, getattr(self, "_fresh_after", 0))
                read = {
                    "start": start,
                    "end": j.at(),
                    "after": j.at(after),
                    "boundary": j.at(boundary),
                    "min_seq": seq,
                    "seq": obs.frame.seq,
                    "source": source,
                    "generation": generation,
                }
                if isinstance(self, DuplexEyes):
                    self.feed.check()
                    # A second WAIT check needs new evidence even when the
                    # underlying pixels did not change. A new JPEG alone is insufficient.
                    if source <= seq:
                        j.rejects.append(read)
                        self.request_fresh(after)
                        continue
                if not (
                    seq < source <= obs.frame.seq
                    and boundary <= raw_start <= obs.frame.start
                    and getattr(obs, "generation", 0) == generation
                ):
                    raise RuntimeError(f"stale observation blocked: {read}")
                j.reads.append(read)
                return obs


class ControlEyes(Instrumented, Eyes):
    """Relay's original on-demand or continuous producer."""


class ScheduledEyes(Instrumented, DuplexEyes):
    priority_targets = frozenset(APPS)


class _PublicationSignal(asyncio.Event):
    """Stamp only after the real producer has assigned latest and set its signal."""

    def __init__(self, owner):
        super().__init__()
        self.owner = owner

    def set(self):
        try:
            super().set()
        except BaseException:
            if self.owner._pending_publication is not None:
                self.owner._publication_error("signal outcome unknown")
            raise
        self.owner.stamp_publication()


class PublicationScheduledEyes(ScheduledEyes):
    """Opt-in pulse observation; no decisions about which result to publish."""

    def __init__(self, *args, **kwargs):
        self._pending_publication = None
        self._completed_unresolved = None
        super().__init__(*args, **kwargs)
        if hasattr(self.journal, "publications"):
            raise ValueError("publication journal cannot be reused")
        self.journal.publication_schema = PUBLICATION_SCHEMA
        self.journal.publications = []
        self.signal = _PublicationSignal(self)

    def _publication_error(self, message):
        # A failed instrument is not evidence that the scheduler did or did
        # not signal a result. Preserve the original exception and fail audit.
        self.journal.publication_audit_error = message
        self._pending_publication = None

    @property
    def latest(self):
        return self._published_latest

    @latest.setter
    def latest(self, obs):
        if self._pending_publication is not None:
            self._publication_error("previous latest assignment lacks signal")
            raise RuntimeError("previous publication lacks signal")
        if obs is not None and obs is not self._completed_unresolved:
            self._publication_error("latest assignment lacks completed observation")
            raise RuntimeError("latest assignment lacks completed observation")
        self._published_latest = obs
        self._pending_publication = obs

    async def encode(self, *args, **kwargs):
        if self._completed_unresolved is not None:
            self._publication_error("multiple unresolved completed readings")
            raise RuntimeError("previous completed reading lacks disposition")
        obs = await super().encode(*args, **kwargs)
        # Instrumented.encode has already appended the actual completed reading.
        self._completed_unresolved = obs
        return obs

    def _identity(self, obs):
        reading = self.journal.readings[-1]
        if (reading["seq"], reading["source"], reading["generation"]) != (
            obs.frame.seq, obs.source_seq, obs.generation
        ) or len(self.journal.readings) != len(self.journal.publications) + 1:
            raise RuntimeError("disposition does not match exactly one completed reading")
        return {
            "seq": obs.frame.seq,
            "source": obs.source_seq,
            "generation": obs.generation,
            "fresh_generation": self._fresh_generation,
            "closing": self.closing,
        }

    def stamp_publication(self):
        obs = self._pending_publication
        if obs is None:
            # Shutdown and fault wakeups are not observation publications.
            return
        # The actual event was set. If recording fails, do not pretend this
        # was an unpublished result on the later producer-finally wakeup.
        self._pending_publication = None
        try:
            published_at = self.journal.at()
            self.journal.publications.append(
                {**self._identity(obs), "status": "published", "published_at": published_at}
            )
        except BaseException:
            self._publication_error("publication signal observed; recording incomplete")
            raise
        self._completed_unresolved = None

    def _record_terminal_unpublished(self, reason):
        if hasattr(self.journal, "publication_audit_error"):
            return
        obs = self._completed_unresolved
        if obs is None:
            if len(self.journal.readings) != len(self.journal.publications):
                raise RuntimeError("completed reading evidence missing disposition")
            return
        if self._pending_publication is not None:
            raise RuntimeError("latest assignment without proven signal outcome")
        if self.latest is obs:
            raise RuntimeError("unresolved observation already assigned")
        if reason == "producer_stopped":
            if self.closing:
                reason = "closing"
            elif obs.generation != self._fresh_generation:
                reason = "stale_generation"
        receipt = self._identity(obs)
        if any(read["seq"] == receipt["seq"] for read in self.journal.reads):
            raise RuntimeError("unpublished observation already consumed")
        self.journal.publications.append(
            {**receipt, "status": "terminal_unpublished", "terminal_reason": reason,
             "terminal_at": self.journal.at()}
        )
        self._completed_unresolved = None

    async def produce(self):
        reason = "producer_stopped"
        try:
            await super().produce()
        except asyncio.CancelledError:
            reason = "producer_cancelled"
            raise
        except BaseException:
            reason = "producer_fault"
            raise
        finally:
            # Only the completed, never assigned/signalled final observation
            # may be marked terminal. Never assign latest or signal from here.
            try:
                self._record_terminal_unpublished(reason)
            except BaseException:
                self._publication_error("terminal disposition evidence incomplete")
                if reason == "producer_stopped":
                    raise
                # Preserve the original cancellation or producer fault.


def components(name, source, vision, journal, *, publication_audit=False):
    if type(publication_audit) is not bool or (
        publication_audit and name not in ("paced", "priority")
    ):
        raise ValueError("publication audit is only for the passive pulse arms")
    wrapped = RecordedVision(vision, journal)
    if name in ("serial", "parallel"):
        mode = MODES[name]
        return mode, ControlEyes(source, wrapped, mode.continuous, journal=journal)
    if name not in ("paced", "priority", *PROTOCOLS, *LIVE_MODES):
        raise ValueError(f"unknown arm {name}")
    schedule = Mode(
        priority_vision=name == "priority", use_fast_planner=False, lookahead=False
    )
    cls = PublicationScheduledEyes if publication_audit else ScheduledEyes
    eyes = cls(Passive(source), wrapped, schedule, journal=journal)
    eyes.protocol = name if name in PROTOCOLS else None
    eyes.wall_timer = name in PROTOCOLS or name in LIVE_MODES
    eyes.final_gate = name in LIVE_MODES
    buffered = name in ("buffered", *TRANSPORT) or name.endswith("_buffer")
    mode = MODES["buffered"] if buffered else MODES["parallel"]
    return mode, eyes


class MeasuredPipeline(Pipeline):
    def submit(self, text):
        request = super().submit(text)
        if request.version == 1:
            self.eyes.journal.origin = request.start
        self.eyes.demand(request.version, None)
        return request

    async def decode(self, req, command, send):
        j = self.eyes.journal
        model = RecordedQwen(self.qwen, j, req.version)
        protocol = getattr(self.eyes, "protocol", None)

        def publish(code):
            if protocol is not None and code not in SHARED.values():
                raise ValueError("outside the shared launcher vocabulary")
            model.row["published"].append([j.at(), code])
            send(code)

        self.eyes.active(True)
        try:
            if protocol in TRANSPORT:
                return await LanguageStream.await_decode(
                    req,
                    bind_and_publish,
                    protocol,
                    model,
                    command,
                    publish,
                    req.cancel.is_set,
                )
            cancelled = req.cancel.is_set
            if getattr(self.eyes, "final_gate", False):
                cancelled = model.final_gate(cancelled)
            args = (model, command, self.mode.streaming, publish, cancelled)
            if isinstance(self.eyes, DuplexEyes):
                return await LanguageStream.await_decode(req, plan, *args)
            return await asyncio.to_thread(plan, *args)
        finally:
            self.eyes.active(False)

    async def operate(self, req, goal, note=None):
        self.eyes.demand(req.version, goal)
        try:
            await super().operate(req, goal, note)
        finally:
            self.eyes.demand(req.version, None)

    async def deliver(self, act, valid, preview):
        async def draft():
            await preview()
            act["draft_seq"] = self.eyes.journal.reads[-1]["seq"]

        self.eyes.mark(act, "issue")
        await super().deliver(act, valid, draft)
        self.eyes.mark(act, "sent")


async def submit_case(pipe, case):
    """Same two interruption points as relay.evaluate.trial."""
    original = pipe.submit(case.prompt)
    if case.early:
        if getattr(pipe.eyes, "wall_timer", False):
            await asyncio.to_thread(sleep, 0.03)
        else:
            await asyncio.sleep(0.03)
        pipe.submit(case.revision)
    elif case.revision:
        waits = [
            asyncio.create_task(e.wait()) for e in (original.first_open, original.done)
        ]
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in waits:
                task.cancel()
            await asyncio.gather(*waits, return_exceptions=True)
        if original.first_open.is_set():
            pipe.submit(case.revision)
    await pipe.finish()
