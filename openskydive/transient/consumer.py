"""A separate latest-only subscriber for the isolated pulse experiment.

No access to the page, stimulus windows, layout or scoring templates. Only the
localization role calls the actual retrieval and routing methods. Nothing here
can issue an input to the page.
"""

import asyncio

from ..duplex.streams import DuplexEyes
from ..paired.bridge import PublicationScheduledEyes
from ..paired.evidence import require
from ..studio.capture import drain_worker

ROLES = ("P", "O", "C")
SCHEMA = "openskydive.pulse_subscription.v1"


class SubscribedEyes(PublicationScheduledEyes):
    """Keep the producer, v2 signal and final disposition in the original classes."""

    def __init__(self, *args, role, **kwargs):
        super().__init__(*args, **kwargs)
        require(role in ROLES and self.mode.continuous, "unexpected subscription")
        self.role = role
        self.listener = None
        self.pending = None if role == "P" else asyncio.Event()
        self.listening = False
        self.cursor = 0
        self.position = 0
        self.subscription = {
            "schema": SCHEMA,
            "role": role,
            "wakes": [],
            "notifications": [],
        }
        self.journal.subscription = self.subscription

    @property
    def closing(self):
        return self._closing

    @closing.setter
    def closing(self, value):
        # The base class initializes this to False. Record the transition and
        # its subsequent signal separately, on the same event-loop clock.
        self._closing = value
        if value:
            self.subscription.setdefault("closing_set_at", self.journal.at())

    def request_fresh(self, after=None):
        raise RuntimeError("a pulse subscriber must never request a new generation")

    def stamp_publication(self):
        # _PublicationSignal.set calls this after the real Event.set. The first
        # closing wake runs synchronously and precedes the producer drain.
        new = self._pending_publication is not None
        super().stamp_publication()
        if self.closing and "closing_at" not in self.subscription:
            self.subscription["closing_at"] = self.journal.at()
        if new:
            require(not self.closing and self._fresh_generation == 0, "invalid signal")
            if self.listening and self.pending is not None:
                coalesced = self.pending.is_set()
                self.pending.set()
                self.subscription["notifications"].append(
                    {
                        "at": self.journal.at(),
                        "seq": self.latest.frame.seq,
                        "coalesced": coalesced,
                    }
                )

    def subscribe(self):
        self._check_producer()
        require(
            "start" not in self.subscription
            and self.latest is not None
            and self.goal == "A"
            and self.version == 1
            and self._fresh_generation == 0
            and self._fresh_after == 0,
            "subscription requires the first language goal and a live source",
        )
        self.position = len(self.journal.publications)
        self.cursor = self.latest.frame.seq
        require(
            self.position and self.journal.publications[-1]["seq"] == self.cursor,
            "initial publication missing",
        )
        self.subscription.update(
            start=self.journal.at(),
            after_count=self.position,
            start_seq=self.cursor,
        )
        self.listening = True
        if self.pending is not None:
            self.listener = asyncio.create_task(self.listen())

    def stop(self):
        require(self.listening, "subscription already stopped")
        self.listening = False
        pubs = self.journal.publications
        self.subscription.update(
            stop=self.journal.at(),
            through_count=len(pubs),
            last_seq=self.latest.frame.seq,
            tail=[p["seq"] for p in pubs[self.position :]]
            if self.pending is not None
            else [],
        )
        if self.pending is not None:
            self.pending.set()

    async def __aexit__(self, *args):
        if self.listening:
            self.stop()
        try:
            await super().__aexit__(*args)
        finally:
            self.subscription.update(
                drained_at=self.journal.at(), generation=self._fresh_generation
            )
            if self.listener is not None:
                await drain_worker(self.listener)

    async def listen(self):
        self.subscription["listener_start"] = self.journal.at()
        try:
            await self.receive()
        finally:
            self.subscription["listener_end"] = self.journal.at()

    async def receive(self):
        while True:
            await self.pending.wait()
            self.pending.clear()
            if not self.listening:
                return
            self._check_producer()
            self.feed.check()
            obs = self.latest
            pubs = self.journal.publications
            count = len(pubs)
            require(
                count > self.position
                and obs is not None
                and obs.frame.seq > self.cursor
                and pubs[-1]["status"] == "published"
                and pubs[-1]["seq"] == obs.frame.seq
                and pubs[-1]["source"] == obs.source_seq
                and 0 < obs.source_seq <= obs.frame.seq
                and obs.source_start >= self._fresh_after == 0
                and obs.generation == self._fresh_generation == 0
                and self.version == 1
                and self.goal == "A",
                "unavailable latest observation",
            )
            wake = {
                "observed_at": self.journal.at(),
                "published_count": count,
                "skipped": [p["seq"] for p in pubs[self.position : -1]],
                "seq": obs.frame.seq,
                "source": obs.source_seq,
                "generation": obs.generation,
            }
            self.subscription["wakes"].append(wake)
            if self.role == "C":
                await self.localize(obs, wake)
            self.cursor = obs.frame.seq
            self.position = count

    async def localize(self, expected, wake):
        """Ask for a newer *delivery*, without resetting the original source."""
        request = {"cursor": self.cursor, "after": 0, "require_fresh": True}
        wake["read"] = request
        request["start"] = self.journal.at()
        obs = await DuplexEyes.get(self, after=0, seq=self.cursor, require_fresh=True)
        request["end"] = self.journal.at()
        self.feed.check()
        require(
            self.listening
            and not self.closing
            and obs is expected is self.latest
            and obs.generation == self._fresh_generation == 0
            and self._fresh_after == 0
            and self.goal == "A"
            and self.version == 1,
            "latest changed while retrieving",
        )
        request.update(
            seq=obs.frame.seq,
            source=obs.source_seq,
            generation=obs.generation,
            cached=obs.cached,
        )
        goal = self.goal
        score = obs.view.score_of(goal)
        try:
            kind, xy = obs.view.locate(goal)
        except LookupError:
            kind, xy = "missing", None
        wake["decision"] = {
            "at": self.journal.at(),
            "goal": goal,
            "score": score,
            "kind": kind,
            "xy": list(xy) if xy is not None else None,
        }
