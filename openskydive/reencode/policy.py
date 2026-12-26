"""Only the isolated C-role study can use this one-opportunity cache override.

The existing passive producer still owns the wait, frame choice, Reader,
latest assignment and signal. No stimulus data or page handle reach this class.
"""

import numpy as np

from ..duplex.streams import Mode
from ..paired.evidence import require
from ..paired.exposure import stamp_ns
from ..paired.record import Passive, RecordedVision
from ..transient.consumer import SubscribedEyes
from .plan import ARMS

LIMIT = 8
FLOOR = 5_000_000
NORMAL_PRIORITY = 25_000_000
SCHEMA = "openskydive.bounded_reencode.v1"


def open_route(view, goal):
    if view is None or goal is None:
        return None
    try:
        kind, xy = view.locate(goal)
    except LookupError:
        return None
    return list(xy) if kind == "open" else None


def branch(arm, *, used, active, adjacent_match, roi, gap, original_gap):
    """Only integer differences of already sampled host stamps enter the guard."""
    require(
        arm in ARMS
        and type(used) is int
        and 0 <= used <= LIMIT
        and all(type(t) is int or t is None for t in (gap, original_gap))
        and all(type(v) is bool for v in (active, adjacent_match, roi)),
        "unknown arm, budget or clock",
    )
    if active and gap is not None and gap >= FLOOR:
        if adjacent_match and used < LIMIT:
            return {"A": "shadow", "S": "paced", "F": "repeat", "R": "repeat"}[arm]
        if (
            arm == "R"
            and original_gap is not None
            and original_gap >= NORMAL_PRIORITY
            and roi
        ):
            return "reserve"
    return "stock"


class BoundedEyes(SubscribedEyes):
    """Latest-only publication and actual localization run in the frozen parent."""

    def __init__(self, source, vision, journal, arm):
        require(arm in ARMS, "unknown experimental schedule")
        super().__init__(
            Passive(source),
            RecordedVision(vision, journal),
            Mode(priority_vision=True, use_fast_planner=False, lookahead=False),
            journal=journal,
            role="C",
        )
        self.arm = arm
        self.used = 0
        self.last_real = None
        self.pending_move = None
        self.anchor = None
        self.gate = None
        self.log = {"schema": SCHEMA, "arm": arm, "entries": []}
        journal.reencode = self.log

    def inspect_entry(self, frame):
        """Record the guard before the original Instrumented.encode entry."""
        begin = self.journal.at()
        previous, moved = self.last_real, self.pending_move
        self.pending_move = None
        latest = self.feed.latest
        require(latest is not None and latest.seq >= frame.seq, "lost passive frame")
        if previous is not None:
            require(
                self.latest is not None
                and self.latest.source_seq == self._source_seq == previous["seq"]
                and self.latest.generation == self._encoded_generation == 0
                and self.journal.publications[-1]["status"] == "published"
                and self.journal.publications[-1]["seq"] == self.latest.frame.seq
                and self.journal.publications[-1]["source"] == previous["seq"],
                "previous source is not live",
            )
        if moved is not None or self.anchor is not None:
            require(
                previous["goal_at_entry"] == self.goal
                and previous["version_at_entry"] == self.version
                and previous["busy_at_entry"]
                and (moved is None or self.latest.frame.seq == previous["seq"]),
                "semantic demand changed during an isolated request",
            )
        live = (
            previous is not None
            and self.listening
            and self.busy
            and self.llm_active.is_set()
            and self.version == self._priority_epoch == 1
            and self.goal is not None
            and self.goal == self._priority_target
            and not self.closing
            and not self._action_boost
            and not self._force_fresh
            and self._fresh_generation == 0
            and self._fresh_after == 0
            and latest is frame
        )
        same = (
            moved is not None
            and frame.seq == previous["seq"] + 1
            and np.array_equal(frame.rgb, self._last_encoded_rgb)
        )
        # The reservation survives cache hits only. The original reason function
        # checks the previous actual route, ROI and the freshness boundary.
        roi = False
        if self.anchor is not None:
            xy = open_route(self._last_view, self.goal)
            if xy is not None:
                x, y = xy
                radius = self.mode.priority_roi_radius
                region = np.s_[
                    max(0, y - radius) : y + radius + 1,
                    max(0, x - radius) : x + radius + 1,
                ]
                # Avoid a second full-frame watchdog check on static images.
                roi = (
                    not np.array_equal(
                        self._last_encoded_rgb[region], frame.rgb[region]
                    )
                    and self._priority_reason(frame) == "target_roi"
                )
        now = self.journal.at()
        ns = stamp_ns(now)
        gap = ns - stamp_ns(previous["end"]) if previous is not None else None
        original = ns - stamp_ns(self.anchor["end"]) if self.anchor else None
        choice = branch(
            self.arm,
            used=self.used,
            active=live,
            adjacent_match=same,
            roi=roi,
            gap=gap,
            original_gap=original,
        )
        self.used += int(choice in ("shadow", "paced", "repeat"))
        return {
            "begin": begin,
            "at": now,
            "entry_seq": frame.seq,
            "latest": latest.seq,
            "source": previous["seq"] if previous else None,
            "move": moved,
            "active": live,
            "adjacent_match": same,
            "anchor": self.anchor["seq"] if self.anchor else None,
            "roi": roi,
            "gap_ns": gap,
            "original_gap_ns": original,
            "branch": choice,
            "used": self.used,
            "pace": None,
        }

    async def _pace_priority(self, frame):
        gate = self.gate
        require(
            gate is not None
            and gate["entry_seq"] == frame.seq
            and gate["pace"] is None,
            "pace outside a single observed encode entry",
        )
        skip = gate["branch"] in ("repeat", "reserve")
        record = gate["pace"] = {
            "start": self.journal.at(),
            "skip": skip,
        }
        waits = self.paced_waits
        try:
            return frame if skip else await super()._pace_priority(frame)
        finally:
            record.update(end=self.journal.at(), waited=self.paced_waits > waits)

    async def encode(self, frame, allow_cache=True):
        require(allow_cache is True and self.gate is None, "unexpected producer")
        self.gate = gate = self.inspect_entry(frame)
        self.log["entries"].append(gate)
        previous = self.last_real
        prior_view = self._last_view
        try:
            obs = await super().encode(
                frame, allow_cache=gate["branch"] not in ("paced", "repeat")
            )
            current = self.journal.readings[-1]
            gate["returned"] = obs.frame.seq
            if gate["branch"] in ("repeat", "reserve"):
                # No await separates the latest-frame test from stock selection
                # on these two branches. Never grant a reserve on a replacement.
                require(
                    not obs.cached
                    and obs.frame is frame
                    and obs.source_seq == frame.seq
                    and current["reason"]
                    == ("normal" if gate["branch"] == "repeat" else "target_roi"),
                    "immediate encode did not use its eligible entry",
                )
            if not obs.cached:
                self.last_real = current
                self.anchor = previous if gate["branch"] == "repeat" else None
                if (
                    current["reason"] == "target_roi"
                    and current["busy_at_entry"]
                    and current["goal_at_entry"] == self.goal
                    and current["version_at_entry"] == self.version
                    and self.goal is not None
                ):
                    before = open_route(prior_view, self.goal)
                    after = open_route(obs.view, self.goal)
                    if before is not None and after is not None and before != after:
                        self.pending_move = [before, after]
            return obs
        finally:
            self.gate = None
