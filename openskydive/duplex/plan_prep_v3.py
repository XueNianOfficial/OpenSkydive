"""Read-only V3 prefix preparation; experimental and not a runtime executor.

A confirmed symbolic prefix may request passive localization of the *first
explicit app icon* while language is still decoding. It never publishes a
PlanStep, calls a driver/capture/model, moves a cursor, flips a page, or asks
Eyes for a new generation. Coordinates remain private until full source-bound
PLAN/END *and* transport termination are independently verified. Even then an
advisory hint is one-shot, same-epoch, same-generation and exact latest-source
only; callers must retain normal fresh observation, geometry, state, writer
lock and per-event native safety checks. Misses use the ordinary resolver.

Caller obtains immutable VisualSnapshot from the existing owned observation,
never from a new capture initiated by this module. The Qwen callback should
only observe cumulative text and return False; schedule lookup requests on the
event loop, and do not stop decoding at END.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from math import isfinite
from threading import RLock

from . import APP_TO_TARGET, ARENA_H, ARENA_W
from .plan_ir_v3 import (
    Kind,
    Ledger,
    Operation,
    PlanIRValidationError,
    PlanStatus,
    ToggleMode,
    bind_plan,
    to_typed_steps,
)


class PrepStatus(str, Enum):
    PENDING = "pending"
    INVALID = "invalid"
    CANCELLED = "cancelled"
    FINISHED = "finished"  # Valid complete ready plan; hint may still be a miss.
    NO_HINT = "no_hint"


@dataclass(frozen=True)
class LookupRequest:
    epoch: int
    target: str
    confirmed_at: float
    # No position, action, slot operand, screenshot or driver callback.


@dataclass(frozen=True)
class VisualTarget:
    target: str
    xy: tuple[float, float]
    confidence: float


@dataclass(frozen=True)
class VisualSnapshot:
    generation: int
    frame_seq: int
    frame_start: float
    source_seq: int
    source_start: float
    observation_end: float
    state: str
    targets: tuple[VisualTarget, ...]


@dataclass(frozen=True)
class AdvisoryHint:
    """Non-executable coordinate candidate, not an OS input authorization."""

    epoch: int
    target: VisualTarget
    generation: int
    source_seq: int
    source_start: float
    frame_seq: int
    prepared_at: float
    prefix_at: float

    @property
    def advisory_only(self) -> bool:
        return True


@dataclass(frozen=True)
class _Prefix:
    tokens: tuple[str, ...]
    model_abstention: bool = False


_RUNTIME_OPS = frozenset(
    ("open", "recall", "write_text", "click_target", "drag_slider")
)


def _allowed_tokens(ledger: Ledger) -> frozenset[str]:
    tokens = {"OPEN:" + app.upper() for app, _ in ledger.open_allowance}
    if ledger.recall_allowed:
        tokens.add("RECALL")
    for s in ledger.active_slots:
        if s.kind is Kind.LITERAL:
            op = "WRITE"
        elif s.kind is Kind.EXPR:
            op = "CALC"
        elif s.kind is Kind.PERCENT:
            op = "SLIDER"
        else:
            op = "TOGGLE" if s.value is ToggleMode.FLIP else "SET_TOGGLE"
        tokens.add(op + ":" + s.id)
    return frozenset(tokens)


def _scan_completed(cumulative: str, allowed: frozenset[str]) -> _Prefix:
    """Only pipe/newline-delimited tokens count; partial last token never does.

    Follows the complete route's whitespace canonicalization, more
    conservatively on partial text. END is not a transport-completion signal.
    """
    # A trailing CR can be a partial Windows newline, not a delimiter yet.
    text = cumulative.replace("\r\n", "\n")
    text = text.removesuffix("\r")
    if "\r" in text:
        raise PlanIRValidationError("bare CR inside transport")
    text = text.lstrip()
    lines = text.split("\n")
    head = lines[0]
    headers = ("PLAN", "ABSTAIN", "STOP")
    if len(lines) == 1:
        if not any(h.startswith(head) for h in headers):
            raise PlanIRValidationError("invalid partial header")
        return _Prefix(())
    if head not in headers:
        raise PlanIRValidationError("invalid complete header")
    if head != "PLAN":
        tail = "\n".join(lines[1:])
        if any(h.startswith(tail) for h in ("END", "")):
            return _Prefix((), True)
        parts = tail.split("\n")
        if parts[0] == "END" and all(not p.strip() for p in parts[1:]):
            return _Prefix((), True)
        raise PlanIRValidationError("abstention/stop envelope contains actions")

    tokens = []
    ended = False
    for line in lines[1:-1]:
        if ended:
            if line.strip():
                raise PlanIRValidationError("nonempty suffix after END")
            continue
        if line == "END":
            ended = True
            continue
        parts = [p.strip() for p in line.split("|")]
        if any(not p or p not in allowed for p in parts):
            raise PlanIRValidationError("unknown or empty delimited token")
        tokens.extend(parts)
    tail = lines[-1]
    if ended:
        if tail.strip():
            raise PlanIRValidationError("nonempty suffix after END")
        return _Prefix(tuple(tokens))
    # END may not yet be fully decoded; never use it to release coordinates.
    if "|" not in tail and "END".startswith(tail.strip()):
        return _Prefix(tuple(tokens))
    partial = tail.split("|")
    complete = [p.strip() for p in partial[:-1]]
    if any(not p or p not in allowed for p in complete):
        raise PlanIRValidationError("unknown or empty delimited token")
    tokens.extend(complete)
    unfinished = partial[-1].strip()
    if unfinished and not any(t.startswith(unfinished) for t in allowed):
        raise PlanIRValidationError("impossible partial enum token")
    return _Prefix(tuple(tokens))


def _partial_first_app(ledger: Ledger, tokens: tuple[str, ...]) -> str | None:
    """Apply the reference binder to a source-order prefix with only consumed slots.

    Required future slots/app opens/recall are deferred, never authorized by
    this check. No BoundPlan or operand is exposed to an observer.
    """
    if not tokens:
        return None
    n = sum(":" in t and not t.startswith("OPEN:") for t in tokens)
    consumed = {s.id for s in ledger.active_slots[:n]}
    prefix_ledger = replace(
        ledger,
        slots=tuple(s for s in ledger.slots if not s.active or s.id in consumed),
        required_opens=(),
        recall_allowed=ledger.recall_allowed and "RECALL" in tokens,
    )
    provisional = bind_plan(prefix_ledger, "|".join(tokens))
    if not provisional.operations:
        return None
    first = provisional.operations[0]
    return APP_TO_TARGET.get(first.target) if first.op is Operation.OPEN else None


def _final_first_app(ledger: Ledger, raw: str) -> str | None:
    lines = raw.strip().splitlines()
    if len(lines) == 2 and lines[0] in ("ABSTAIN", "STOP") and lines[1] == "END":
        bind_plan(ledger, lines[0])
        return None
    if len(lines) < 3 or lines[0] != "PLAN" or lines[-1] != "END":
        raise PlanIRValidationError("incomplete/malformed final envelope")
    body = lines[1:-1]
    tokens = [token.strip() for line in body for token in line.split("|")]
    if any(not t for t in tokens):
        raise PlanIRValidationError("empty final token")
    plan = bind_plan(ledger, "|".join(tokens))
    if plan.status is not PlanStatus.READY:
        raise PlanIRValidationError("PLAN envelope requires ready actions")
    if not all(step[0] in _RUNTIME_OPS for step in to_typed_steps(plan)):
        # Current runtime deliberately lacks qualified SET_TOGGLE execution.
        return None
    first = plan.operations[0]
    return APP_TO_TARGET.get(first.target) if first.op is Operation.OPEN else None


def _snapshot_valid(
    s: VisualSnapshot, generation: int, boundary: float, now: float
) -> bool:
    try:
        return (
            type(generation) is int
            and generation >= 0
            and type(s.generation) is int
            and s.generation == generation
            and type(s.frame_seq) is int
            and type(s.source_seq) is int
            and 0 <= s.source_seq <= s.frame_seq
            and all(
                isfinite(x)
                for x in (
                    s.source_start,
                    s.frame_start,
                    s.observation_end,
                    boundary,
                    now,
                )
            )
            and boundary <= s.source_start <= s.frame_start <= s.observation_end <= now
            and s.state == "ready"
        )
    except (AttributeError, TypeError, ValueError):
        return False


def _target(s: VisualSnapshot, name: str, confidence: float) -> VisualTarget | None:
    matching = [x for x in s.targets if x.target == name]
    if len(matching) != 1:
        return None
    x = matching[0]
    try:
        if (
            not isfinite(x.confidence)
            or not confidence <= x.confidence <= 1.0
            or len(x.xy) != 2
            or not all(isfinite(z) for z in x.xy)
        ):
            return None
        return x if 0 <= x.xy[0] < ARENA_W and 0 <= x.xy[1] < ARENA_H else None
    except (TypeError, ValueError):
        return None


class PrefixPreparation:
    """Thread-safe pure advisor for one request, never an action queue."""

    def __init__(
        self,
        ledger: Ledger,
        epoch: int,
        *,
        max_chars: int = 8192,
        max_age_s: float = 0.25,
        confidence: float = 0.45,
    ):
        if type(epoch) is not int or epoch < 1 or max_chars < 1:
            raise ValueError("positive epoch and text bound required")
        if not isfinite(max_age_s) or max_age_s <= 0 or not 0 <= confidence <= 1:
            raise ValueError("invalid freshness/confidence bound")
        self.ledger = ledger
        self.epoch = epoch
        self.max_chars = max_chars
        self.max_age_s = max_age_s
        self.confidence = confidence
        self._allowed = _allowed_tokens(ledger)
        self._lock = RLock()
        self._status = PrepStatus.PENDING
        self._reason = ""
        self._raw = ""
        self._confirmed: LookupRequest | None = None
        self._hint: AdvisoryHint | None = None
        self._final_target: str | None = None
        self._claimed = False
        self._max_generation = -1
        self._last_observe_at = float("-inf")
        self._finished_at: float | None = None

    @property
    def status(self) -> PrepStatus:
        with self._lock:
            return self._status

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    def _clear(self, status: PrepStatus, reason: str) -> None:
        self._status = status
        self._reason = reason
        self._confirmed = None
        self._hint = None
        self._final_target = None

    def _current(self, epoch: int, cancelled: bool) -> bool:
        if type(epoch) is not int or epoch != self.epoch or cancelled:
            self._clear(PrepStatus.CANCELLED, "stale/cancelled epoch")
            return False
        return True

    def observe(
        self, cumulative: str, *, current_epoch: int, cancelled: bool = False, at: float
    ) -> LookupRequest | None:
        """Return only a passive target label for a delimiter-confirmed prefix."""
        with self._lock:
            if not self._current(current_epoch, cancelled):
                return None
            if self._status is not PrepStatus.PENDING:
                if cumulative != self._raw and self._status is PrepStatus.FINISHED:
                    self._clear(
                        PrepStatus.INVALID, "transport changed after completion"
                    )
                return None
            if (
                not isinstance(cumulative, str)
                or not cumulative.startswith(self._raw)
                or len(cumulative) > self.max_chars
                or not isfinite(at)
                or at < self._last_observe_at
            ):
                self._clear(PrepStatus.INVALID, "non-monotonic or oversized prefix")
                return None
            self._raw = cumulative
            self._last_observe_at = at
            if self.ledger.hard_stop:
                return None
            try:
                prefix = _scan_completed(cumulative, self._allowed)
                name = _partial_first_app(self.ledger, prefix.tokens)
            except (PlanIRValidationError, ValueError):
                self._clear(
                    PrepStatus.INVALID, "invalid complete prefix or malformed suffix"
                )
                return None
            if prefix.model_abstention:
                self._confirmed = None
                self._hint = None
                return None
            if name is not None and self._confirmed is None:
                self._confirmed = LookupRequest(self.epoch, name, at)
            elif (
                name is not None
                and self._confirmed is not None
                and name != self._confirmed.target
            ):
                self._clear(PrepStatus.INVALID, "prefix target changed")
                return None
            return self._confirmed

    def record(
        self,
        lookup: LookupRequest,
        snapshot: VisualSnapshot,
        *,
        current_epoch: int,
        current_generation: int,
        boundary: float,
        now: float,
        cancelled: bool = False,
    ) -> bool:
        """Store a precomputed lookup result, never expose its coordinates yet.

        An async CPU result is rejected if it arrives for an obsolete
        generation, epoch, or causal dispatch boundary. An ordinary later
        observation with no target/ready state invalidates older preparation.
        """
        with self._lock:
            if (
                not self._current(current_epoch, cancelled)
                or self._status is not PrepStatus.PENDING
            ):
                return False
            if self._confirmed is None or lookup != self._confirmed:
                return False
            if (
                type(current_generation) is not int
                or current_generation < self._max_generation
            ):
                return False
            if current_generation > self._max_generation:
                self._max_generation = current_generation
                self._hint = None
            if not _snapshot_valid(snapshot, current_generation, boundary, now):
                if (
                    snapshot.generation == current_generation
                    and self._hint is not None
                    and snapshot.frame_seq >= self._hint.frame_seq
                ):
                    self._hint = None
                return False
            if self._hint is not None and (snapshot.source_seq, snapshot.frame_seq) < (
                self._hint.source_seq,
                self._hint.frame_seq,
            ):
                return False
            hit = _target(snapshot, lookup.target, self.confidence)
            if (
                hit is None
                or now - lookup.confirmed_at < 0
                or now - snapshot.source_start > self.max_age_s
            ):
                self._hint = None
                return False
            self._hint = AdvisoryHint(
                self.epoch,
                hit,
                snapshot.generation,
                snapshot.source_seq,
                snapshot.source_start,
                snapshot.frame_seq,
                now,
                lookup.confirmed_at,
            )
            return True

    def finish(
        self,
        cumulative: str,
        *,
        current_epoch: int,
        transport_complete: bool,
        token_limit_hit: bool = False,
        cancelled: bool = False,
        at: float,
    ) -> bool:
        """Verify full transport and source plan. Return no steps or coordinates."""
        with self._lock:
            if not self._current(current_epoch, cancelled):
                return False
            if self._status is not PrepStatus.PENDING:
                if self._status is PrepStatus.FINISHED and cumulative != self._raw:
                    self._clear(
                        PrepStatus.INVALID, "transport changed after completion"
                    )
                return False
            # Preserve earlier prefix confirmation but no hint can be created
            # from final text alone without an earlier passive observation.
            self.observe(
                cumulative, current_epoch=current_epoch, cancelled=cancelled, at=at
            )
            if self._status is not PrepStatus.PENDING:
                return False
            if not transport_complete or token_limit_hit:
                self._clear(PrepStatus.INVALID, "transport incomplete or token limit")
                return False
            try:
                final_target = _final_first_app(self.ledger, cumulative)
            except (PlanIRValidationError, ValueError):
                self._clear(PrepStatus.INVALID, "full source binding/envelope rejected")
                return False
            if (
                final_target is None
                or self._confirmed is None
                or final_target != self._confirmed.target
            ):
                self._clear(
                    PrepStatus.NO_HINT,
                    "valid plan without qualified prepared first app",
                )
                return False
            self._final_target = final_target
            self._finished_at = at
            if self._hint is not None and self._hint.prepared_at > at:
                self._hint = (
                    None  # A late callback cannot masquerade as precommit work.
                )
            self._status = PrepStatus.FINISHED
            return True

    def claim(
        self,
        latest: VisualSnapshot,
        *,
        current_epoch: int,
        current_generation: int,
        boundary: float,
        now: float,
        cancelled: bool = False,
    ) -> AdvisoryHint | None:
        """Consume a same-source advisory ONCE, only after verified full plan."""
        with self._lock:
            if (
                not self._current(current_epoch, cancelled)
                or self._status is not PrepStatus.FINISHED
                or self._claimed
            ):
                return None
            self._claimed = True
            hint = self._hint
            self._hint = None
            if (
                hint is None
                or hint.epoch != self.epoch
                or hint.target.target != self._final_target
            ):
                return None
            if (
                type(current_generation) is not int
                or current_generation < self._max_generation
                or hint.generation != current_generation
                or self._finished_at is None
                or now < self._finished_at
                or not _snapshot_valid(latest, current_generation, boundary, now)
                or hint.source_start < boundary
                or now < hint.prepared_at
                or not 0 <= now - hint.source_start <= self.max_age_s
                or latest.source_seq != hint.source_seq
                or latest.source_start != hint.source_start
                or latest.frame_seq < hint.frame_seq
            ):
                return None
            # A newer cached screenshot may point to the same encoded source;
            # a different encoded source, coordinate or confidence must miss.
            if _target(latest, self._final_target, self.confidence) != hint.target:
                return None
            return hint
