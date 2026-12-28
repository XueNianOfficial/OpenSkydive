"""Opt-in full-frame producer. Keep Instrumented, the original signal and read loop."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from time import perf_counter, perf_counter_ns

from ..duplex.streams import DuplexEyes, Mode, Observation, frame_delta_fast
from ..paired.bridge import Instrumented
from ..paired.publication import Publication
from ..paired.record import Journal, Passive, RecordedVision
from ..relay import APPS
from . import require
from .ledger import Expired, ns
from .marker import Marker, blockers

_SUBMIT = ContextVar("force01_reader_submit", default=None)


class ObservedPool(ThreadPoolExecutor):
    """Same default size, FIFO and prefix as asyncio. Only bracket the original submit."""

    def submit(self, fn, /, *args, **kwargs):
        entry = _SUBMIT.get()
        if entry is None:
            return super().submit(fn, *args, **kwargs)
        require("submit_start" not in entry, "repeated submission from one encode")
        entry["submit_start"] = perf_counter_ns()
        try:
            return super().submit(fn, *args, **kwargs)
        finally:
            entry["submit_end"] = perf_counter_ns()


def observe_submissions():
    asyncio.get_running_loop().set_default_executor(
        ObservedPool(thread_name_prefix="asyncio")
    )


class StudyJournal(Journal):
    """Observe the exact first j.at() in Instrumented.get/encode, including aborts."""

    __slots__ = ("_next", "_thread")

    def __init__(self):
        before = perf_counter_ns()
        super().__init__()
        self.origin_bounds = (before, perf_counter_ns())
        self.origin_ns = round(self.origin * 1_000_000_000)
        require(
            before <= self.origin_ns <= self.origin_bounds[1], "unrelated host clocks"
        )
        self.generations = []
        self._thread = threading.get_ident()
        self._next = None

    def on_next(self, callback):
        require(
            self._next is None and self._thread == threading.get_ident(),
            "stamp overlap",
        )
        self._next = callback

    def at(self, value=None):
        stamp = super().at(value)
        if self._next is not None and self._thread == threading.get_ident():
            require(value is None, "unexpected entry stamp")
            callback, self._next = self._next, None
            callback(ns(stamp))
        return stamp


class Signals(Publication):
    def set(self):
        previous, closing = self.last, self.closing_at
        super().set()
        if self.last != previous:
            row = self.j.readings[-1]
            if row["reason"] != "cache":
                self.eyes.marker.publish(
                    ns(row["published_at"]), row["seq"], ns(row["source_start"])
                )
        if closing is None and self.closing_at is not None:
            self.eyes.marker.close(ns(self.closing_at))


class CacheGate(DuplexEyes):
    """Isolate the cache-return branch. The parent owns real encoding and replacement."""

    def _original(self, frame, allow):
        self._check_passive_feed(require_latest=True)
        require(
            not self.mode.priority_vision and not self.llm_active.is_set(),
            "wrong producer",
        )
        cache = {
            "allow": allow,
            "priority": self._priority_reason(frame),
            "delta": self.mode.delta_gate,
            "force_fresh": self._force_fresh,
            "view": self._last_view is not None,
            "image": self._last_encoded_rgb is not None,
            "source": self._source_seq,
            "start": ns(self.journal.at(self._source_start))
            if self._source_seq
            else None,
            "encoded": self._encoded_generation,
            "fresh": self._fresh_generation,
            "boundary": ns(self.journal.at(self._fresh_after))
            if self._fresh_after
            else 0,
            "changed": None,
            "delta_l1": None,
        }
        if (
            allow
            and cache["priority"] is None
            and self.mode.delta_gate
            and not self._force_fresh
            and self._last_view is not None
            and self._last_encoded_rgb is not None
            and self._encoded_generation == self._fresh_generation
            and self._source_start >= self._fresh_after
        ):
            changed, diff = frame_delta_fast(
                self._last_encoded_rgb, frame.rgb, threshold=self.mode.delta_threshold
            )
            cache.update(changed=changed, delta_l1=diff)
        return cache

    def _reasons(self, entry, point):
        call = self.active_call
        current = False
        if call is not None and call["request"] is not None:
            require(
                self.ledger.owner.request == call["request"], "waiting owner changed"
            )
            current = self.ledger.allowed(
                point, entry_seq=entry["entry_seq"], call=call["id"]
            )
        newest = self.feed.latest.seq
        why = blockers(
            entry,
            entry["cache"],
            call["id"] if call else None,
            current,
            newest,
            self.closing,
        )
        entry[point] = {
            "newest": newest,
            "blocked": why,
            "current": current,
            "waiting": call["id"] if call else None,
            "closing": self.closing,
            "checked": self.ledger.now(),
        }
        return why

    async def encode(self, frame, allow_cache=True):
        # Instrumented.encode has just emitted its actual first stamp.
        entry = self.ledger.entries[-1]
        require(
            entry["entry_seq"] == frame.seq and not self.closing, "unexpected encode"
        )
        start = perf_counter()
        cache = entry["cache"] = self._original(frame, allow_cache)
        entry["decided"] = self.ledger.now()
        reasons = self._reasons(entry, "reuse")
        if not reasons:
            reasons = self._reasons(entry, "handoff")
        eligible = not reasons
        forced = self.arm == "F" and eligible
        entry.update(eligible=eligible, forced=forced, dispatched=self.ledger.now())
        if cache["changed"] is False and not forced:
            self._check_passive_feed(require_latest=True)
            end = perf_counter()
            self.cache_hits += 1
            self.cached_timestamps.append(end)
            self.total_observations += 1
            return Observation(
                frame=frame,
                view=self._last_view,
                start=start,
                end=end,
                cached=True,
                delta_l1=cache["delta_l1"],
                source_start=self._source_start,
                source_seq=self._source_seq,
                generation=self._encoded_generation,
            )
        # No language pacing wait in this study. The base method still checks closure
        # and the newest frame, and is the only code that submits vision.see.
        token = _SUBMIT.set(entry)
        try:
            obs = await super().encode(frame, allow_cache=False)
        finally:
            _SUBMIT.reset(token)
        require(
            "submit_end" in entry
            and not obs.cached
            and (not forced or obs.frame is frame),
            "different forced frame",
        )
        if cache["delta_l1"] is not None:
            obs.delta_l1 = cache["delta_l1"]
        return obs


class StudyEyes(Instrumented, CacheGate):
    priority_targets = frozenset(APPS)

    def __init__(self, source, vision, journal, ledger, arm):
        require(arm in ("C", "F"), "invalid treatment")
        self.arm, self.ledger = arm, ledger
        self.marker = Marker()
        self.active_call = None
        mode = Mode(priority_vision=False, use_fast_planner=False, lookahead=False)
        super().__init__(
            Passive(source), RecordedVision(vision, journal), mode, journal=journal
        )
        self.signal = Signals(self, lifecycle=True)

    def request_fresh(self, after=None):
        j = self.journal
        start = j.at()
        super().request_fresh(after)
        end = j.at()
        call = self.active_call
        j.generations.append(
            {
                "start": start,
                "end": end,
                "number": self._fresh_generation,
                "after": j.at(after) if after is not None else None,
                "boundary": j.at(self._fresh_after),
                "call": call["id"] if call else None,
                "reject_count": len(j.rejects),
                "marks": len(j.boundaries),
            }
        )

    async def encode(self, frame, *args, **kwargs):
        j = self.journal
        capture_start = ns(j.at(frame.start))

        def mark(at):
            entry = self.marker.probe(at, frame.seq, capture_start)
            self.ledger.entries.append(entry)

        j.on_next(mark)
        try:
            obs = await super().encode(frame, *args, **kwargs)
        except BaseException as error:
            self.ledger.event(
                "encode_error", entry_seq=frame.seq, error=type(error).__name__
            )
            raise
        entry = self.ledger.entries[-1]
        row = j.readings[-1]
        require(
            entry["entry"] == ns(row["entry"])
            and entry["entry_seq"] == row["entry_seq"],
            "different original encoder stamp",
        )
        entry.update(
            result=row["seq"], source=row["source"], returned=self.ledger.now()
        )
        return obs

    async def get(self, after, seq=0):
        j, ledger = self.journal, self.ledger
        require(
            self.active_call is None and ledger.purpose is not None, "unscoped read"
        )
        action = ledger.action
        call = {
            "id": len(ledger.calls),
            "purpose": ledger.purpose,
            "request": ledger.owner.request if ledger.owner else None,
            "version": ledger.owner.version if ledger.owner else ledger.current,
            "action": action,
            "check": len(j.actions[action]["checks"])
            if ledger.purpose == "verify"
            else None,
            "after": ns(j.at(after)),
            "minimum": seq,
            "reject_begin": len(j.rejects),
        }
        ledger.calls.append(call)
        self.active_call = call

        def enter(at):
            call["start"] = at
            self.marker.enter(at, call["id"], call["after"], seq)

        j.on_next(enter)
        try:
            obs = await super().get(after, seq)
            raw = j.reads[-1]
            require(
                ns(raw["start"]) == call["start"]
                and raw["seq"] == obs.frame.seq
                and raw["seq"] == self.signal.last,
                "different original return",
            )
            call.update(
                exit=ns(raw["end"]),
                read=len(j.reads) - 1,
                frame=raw["seq"],
                source=raw["source"],
                returned=ledger.now(),
            )
        except BaseException as error:
            call.update(
                exit=ns(j.at()), disposition="aborted", error=type(error).__name__
            )
            raise
        finally:
            call["reject_end"] = len(j.rejects)
            self.active_call = None
            self.marker.leave(call["exit"], call["id"])

        if ledger.boot:
            require(call["purpose"] == "init", "invalid boot use")
            disposition = "init"
        elif ledger.allowed("return", call=call["id"]):
            disposition = "available"
        elif call["purpose"] in ("draft", "verify"):
            disposition = "cleanup"
        else:
            disposition = "discard"
        call.update(disposition=disposition, classified=ledger.now())
        if disposition == "discard":
            raise Expired("returned after revocation")
        return obs
