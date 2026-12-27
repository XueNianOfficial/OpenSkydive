"""One pending slot driven by command, frame and timer ticks.

No environment labels or future events enter the policy. The replay
scheduler advances a simulated millisecond clock, never a real device.
"""

from dataclasses import dataclass

from .dispatch_design import ARMS
from .source_memory import Frame, Hit, Memory, Proposal
from .source_scene import Command


@dataclass(frozen=True, slots=True)
class Observation:
    at: int
    frame: Frame


@dataclass(frozen=True, slots=True)
class Action:
    """The first observation fixes the deadline. Selection can still change."""

    origin: int
    kind: str
    first: Observation | None = None
    proposal: Proposal | None = None
    due: int | None = None
    selected: Observation | None = None
    hit: Hit | None = None


class PendingAction:
    """Consume one complete tick at a time, with commands before reads.

    Only a pop opens a decision window. A subsequent command or close
    consumes it even at the deadline. The caller must schedule due ticks
    when there are no deliveries. Never backdate a missed deadline.
    """

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown arm")
        self._lag = int(arm[-1])
        self._refresh = arm.startswith("refresh")
        self._memory = Memory("fresh")
        self._now = -1
        self._closed = False
        self._origin = None
        self._first = self._latest = self._proposal = None
        self._due = None

    @property
    def due(self):
        return self._due

    def _finish(self, cancel):
        if self._first is None:
            result = Action(self._origin, "none")
        else:
            head = (self._first, self._proposal, self._due)
            if cancel:
                result = Action(self._origin, "preempt", *head)
            else:
                selected = self._latest if self._refresh else self._first
                hit = selected.frame.unique(self._proposal.target)
                kind = "issue" if hit is not None else "abstain"
                result = Action(self._origin, kind, *head, selected, hit)
        self._origin = self._first = self._latest = self._proposal = self._due = None
        return result

    def _observe(self, now, frame):
        if frame.channel == "slow":
            return
        proposal = self._memory.observe(now, frame)
        if self._origin is None:
            return
        if self._first is None:
            if proposal is not None:
                self._first = self._latest = Observation(now, frame)
                self._proposal = proposal
                self._due = now + self._lag
        elif frame.source > self._latest.frame.source and frame.start >= self._origin:
            # Negative observations replace positives too. A later delivery
            # from an older capture cannot resurrect the old location.
            self._latest = Observation(now, frame)

    def tick(self, at, *, command=None, frames=(), end=False):
        """Return terminal actions in order, including a possible cancellation."""
        if self._closed or type(at) is not int or at <= self._now:
            raise ValueError("expected increasing ticks in an open session")
        if self._due is not None and at > self._due:
            raise ValueError("missed dispatch tick")
        if type(end) is not bool or (
            command is not None
            and (not isinstance(command, Command) or command.at != at)
        ):
            raise ValueError("invalid command time or session end")
        batch = tuple(frames)
        if end and (command is not None or batch):
            raise ValueError("end tick must be empty")
        for frame in batch:
            if type(frame) is not Frame or frame.start > at:
                raise ValueError("undelivered capture")
        results = []
        if command is not None:
            self._memory.command(at, command.op, command.target)
        if (end or command is not None) and self._origin is not None:
            results.append(self._finish(cancel=True))
        if command is not None and command.op == "pop":
            self._origin = at
        self._now, self._closed = at, end
        for frame in sorted(batch, key=lambda f: (f.source, f.channel)):
            self._observe(at, frame)
        if self._due == at:
            results.append(self._finish(cancel=False))
        return tuple(results)


def replay(commands, callbacks, end, arm):
    """Schedule exact ticks. Only the harness knows the playback horizon."""
    policy = PendingAction(arm)
    ticks = {end: (None, [])}
    for c in commands:
        if c.at >= end or c.at in ticks:
            raise ValueError("invalid or repeated command time")
        ticks[c.at] = (c, [])
    for event in callbacks:
        if event.at >= end:
            raise ValueError("late event outside session")
        ticks.setdefault(event.at, (None, []))[1].append(event.frame)
    actions = []
    for now in sorted(ticks):
        if policy.due is not None and policy.due < now:
            actions.extend(policy.tick(policy.due))
        command, frames = ticks[now]
        actions.extend(policy.tick(now, command=command, frames=frames, end=now == end))
    return tuple(actions)
