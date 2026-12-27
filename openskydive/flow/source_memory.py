"""Causal target proposals from asynchronous synthetic visual readouts.

The caller supplies commands and callbacks in arrival order (commands first
at a tie). All clocks are integer milliseconds. A source identifies a single
capture, shared by its fast and slow readers. No dispatch or scoring here.
"""

from dataclasses import dataclass, field

TARGETS = ("A", "B", "C", "D")
MODES = ("hold", "fresh", "double", "linked", "reset")
MAX_AGE = 32
MAX_GAP = 24
HISTORY = 64


def _nonnegative(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer")


def _check_target(target: str | None) -> str:
    if type(target) is not str or target not in TARGETS:
        raise ValueError("unknown target")
    return target


@dataclass(frozen=True, slots=True)
class Hit:
    target: str
    x: int
    y: int

    def __post_init__(self) -> None:
        _check_target(self.target)
        if type(self.x) is not int or type(self.y) is not int:
            raise ValueError("expected integer coordinates")


@dataclass(frozen=True, slots=True)
class Frame:
    source: int
    start: int
    channel: str
    hits: tuple[Hit, ...]

    def __post_init__(self) -> None:
        _nonnegative(self.source)
        _nonnegative(self.start)
        if type(self.channel) is not str or self.channel not in ("fast", "slow"):
            raise ValueError("unknown visual channel")
        if type(self.hits) is not tuple or any(type(h) is not Hit for h in self.hits):
            raise ValueError("expected an immutable tuple of hits")

    def unique(self, target: str) -> Hit | None:
        found = [h for h in self.hits if h.target == target]
        return found[0] if len(found) == 1 else None


@dataclass(frozen=True, slots=True)
class Proposal:
    target: str
    x: int
    y: int
    source: int
    start: int


@dataclass(slots=True)
class _Capture:
    start: int
    reads: dict[str, Frame] = field(default_factory=dict)

    def unique(self, target: str) -> Hit | None:
        # A missing or ambiguous hit in either read breaks agreement.
        votes = {frame.unique(target) for frame in self.reads.values()}
        return votes.pop() if len(votes) == 1 else None


class Memory:
    """Keep command bindings separate from evidence for all four targets.

    hold reuses last known coordinates indefinitely, even on empty callbacks.
    fresh and double decide on first arrival of a new maximum source only.
    linked can join delayed slow evidence to the latest available fast read.
    reset repeats linked with a post-command restriction on the slow anchor.
    """

    def __init__(self, mode: str) -> None:
        if type(mode) is not str or mode not in MODES:
            raise ValueError("unknown memory mode")
        self._mode = mode
        self._tasks: list[str] = []
        self._command_at = self._now = 0
        self._held: dict[str, Proposal] = {}
        self._history: dict[int, _Capture] = {}
        self._expired = self._emitted = -1

    def _check_time(self, now: int) -> None:
        _nonnegative(now)
        if now < self._now:
            raise ValueError("arrival time moved backwards")

    def _advance(self, now: int) -> None:
        self._now = now
        for source, capture in list(self._history.items()):
            if now - capture.start > HISTORY:
                del self._history[source]
                self._expired = max(self._expired, source)

    def command(self, now: int, op: str, target: str | None = None) -> None:
        """Update the binding. Strict modes require a post-command read."""
        self._check_time(now)
        if type(op) is not str or op not in ("bind", "push", "revise", "pop"):
            raise ValueError("unknown command")
        if op != "bind" and not self._tasks:
            raise ValueError("expected an initial binding")
        if op == "pop":
            if target is not None or len(self._tasks) < 2:
                raise ValueError("pop must restore a parent without an explicit target")
            self._tasks.pop()
        else:
            target = _check_target(target)
            if op == "bind":
                self._tasks.clear()
            elif op == "revise":
                self._tasks.pop()
            self._tasks.append(target)
        self._advance(now)
        self._command_at = now

    def _record(self, now: int, frame: Frame) -> bool:
        """Record one read per channel. Return whether it adds live evidence."""
        if type(frame) is not Frame or frame.start > now:
            raise ValueError("expected a frame already captured")
        source = frame.source
        if source <= self._expired and now - frame.start <= HISTORY:
            raise ValueError("expired source reused with a new start")
        # Source IDs strictly order captures. Starts may tie, and the two
        # channels can return in either order, but timestamps cannot invert.
        for other, capture in self._history.items():
            if other == source:
                previous = capture.reads.get(frame.channel, frame)
                if capture.start != frame.start or previous != frame:
                    raise ValueError("conflicting replay")
            elif (other - source) * (capture.start - frame.start) < 0:
                raise ValueError("inconsistent source and capture order")
        self._advance(now)
        if now - frame.start > HISTORY:
            self._expired = max(self._expired, source)
            return False
        capture = self._history.setdefault(source, _Capture(frame.start))
        if frame.channel in capture.reads:
            return False
        capture.reads[frame.channel] = frame
        return True

    def _supports(self, sources: list[int], hit: Hit) -> bool:
        """Check a continuous chain, newest first, with no skipped negatives."""
        latest = self._history[sources[0]]
        if self._mode == "fresh":
            return True
        if self._mode != "double" and "fast" not in latest.reads:
            return False
        later = latest.start
        for source in sources[1:]:
            older = self._history[source]
            if later - older.start > MAX_GAP or older.unique(hit.target) != hit:
                return False
            if self._mode == "double":
                return self._command_at <= older.start < latest.start
            if self._mode == "reset" and older.start < self._command_at:
                return False
            if "slow" in older.reads and older.start < latest.start:
                return True
            later = older.start
        return False

    def observe(self, now: int, frame: Frame) -> Proposal | None:
        """Process one callback. An older anchor can only confirm a newer read."""
        self._check_time(now)
        previous = max(self._history, default=-1)
        changed = self._record(now, frame)
        if self._mode == "hold":
            for target in TARGETS:
                hit = frame.unique(target)
                old = self._held.get(target)
                if hit is not None and (old is None or frame.source > old.source):
                    self._held[target] = Proposal(
                        target, hit.x, hit.y, frame.source, frame.start
                    )
            return self._held.get(self._tasks[-1]) if self._tasks else None

        if not changed or not self._tasks:
            return None
        if self._mode in ("fresh", "double") and frame.source <= previous:
            return None
        sources = sorted(self._history, reverse=True)
        source = sources[0]
        latest = self._history[source]
        if (
            source <= self._emitted
            or latest.start < self._command_at
            or now - latest.start > MAX_AGE
        ):
            return None
        hit = latest.unique(self._tasks[-1])
        if hit is None or not self._supports(sources, hit):
            return None
        self._emitted = source
        return Proposal(hit.target, hit.x, hit.y, source, latest.start)
