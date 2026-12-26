"""Experimental fail-closed complete-plan commit gate (CPU, no motor I/O).

Wire format is exactly one of:
    PLAN\n[{"op":"open","target":"mail"}, ...]\nEND
    UNSUPPORTED\nEND
    AMBIGUOUS\nEND

The entire generation, including transport termination, must be validated.
No prefixes are executable. This checks syntax, a scoped typed action
vocabulary, literal provenance and request epoch; it does NOT prove that a
syntactically valid plan matches the user's natural-language intention.
Integrators must retain per-input epoch, focus, visibility and safety guards.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from . import APP_CODES, CALC_TARGETS, SETTINGS_TARGETS


@dataclass(frozen=True)
class CommitStep:
    """Subset of Stage 15's typed PlanStep; no coordinate or raw key authority."""

    op: str
    target: str = ""
    text: str = ""
    value: float | None = None
    save: bool = True


@dataclass(frozen=True)
class GateDecision:
    status: str
    reason: str = ""
    # Steps are deliberately not exposed here; use claim() with a current epoch.
    step_count: int = 0


class _InvalidPlan(ValueError):
    pass


# Deliberate limited research arena vocabulary. No modal confirmation, shell,
# arbitrary keyboard chords, coordinates, files, generated literal strings,
# generic web APIs, or new commands. Saving is bound to a user literal record.
CLICK_TARGETS = (
    frozenset(CALC_TARGETS)
    | frozenset(SETTINGS_TARGETS)
    | {
        "page_flip",
    }
)
WRITE_TARGETS = frozenset({"notes_input", "notepad_editor"})


def _exact_keys(obj: dict, wanted: set[str]) -> None:
    if set(obj) != wanted:
        raise _InvalidPlan("missing or extra typed step field")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict:
    out = {}
    for k, v in pairs:
        if k in out:
            raise _InvalidPlan("duplicate JSON key")
        out[k] = v
    return out


def _reject_constant(token: str) -> None:
    raise _InvalidPlan("nonfinite JSON number")


def _parse_steps(
    body: str, literal_payloads: tuple[tuple[str, bool], ...], max_steps: int
) -> tuple[CommitStep, ...]:
    obj = json.loads(
        body, object_pairs_hook=_unique_keys, parse_constant=_reject_constant
    )
    if not isinstance(obj, list) or not 1 <= len(obj) <= max_steps:
        raise _InvalidPlan("PLAN needs a bounded nonempty step array")
    steps = []
    consumed_payloads: set[int] = set()
    for item in obj:
        if not isinstance(item, dict) or not isinstance(item.get("op"), str):
            raise _InvalidPlan("typed step object required")
        op = item["op"]
        if op == "open":
            _exact_keys(item, {"op", "target"})
            target = item["target"]
            if not isinstance(target, str) or target not in APP_CODES:
                raise _InvalidPlan("unknown arena app")
            step = CommitStep(op, target)
        elif op == "click_target":
            _exact_keys(item, {"op", "target"})
            target = item["target"]
            if not isinstance(target, str) or target not in CLICK_TARGETS:
                raise _InvalidPlan("unknown or disallowed click target")
            step = CommitStep(op, target)
        elif op == "drag_slider":
            _exact_keys(item, {"op", "target", "value"})
            value = item["value"]
            if (
                item["target"] != "slider_knob"
                or type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 <= value <= 100
            ):
                raise _InvalidPlan("slider requires an in-range finite numeric value")
            step = CommitStep(op, "slider_knob", value=float(value))
        elif op == "write_text":
            _exact_keys(item, {"op", "target", "payload", "save"})
            target, index, save = item["target"], item["payload"], item["save"]
            if (
                not isinstance(target, str)
                or target not in WRITE_TARGETS
                or type(index) is not int
                or not 1 <= index <= len(literal_payloads)
                or type(save) is not bool
            ):
                raise _InvalidPlan(
                    "write requires a scoped editor and user literal index"
                )
            if index in consumed_payloads:
                raise _InvalidPlan("write literal reference repeated")
            consumed_payloads.add(index)
            literal, user_save = literal_payloads[index - 1]
            if save != user_save:
                raise _InvalidPlan("save/draft disagrees with bound user literal")
            step = CommitStep(op, target, text=literal, save=save)
        else:
            # Explicitly unsupported by this pilot schema, even if a broader
            # language/runtime parser could otherwise accept the token.
            raise _InvalidPlan("unknown typed operation")
        steps.append(step)
    if consumed_payloads != set(range(1, len(literal_payloads) + 1)):
        raise _InvalidPlan("plan did not account for all bound user literals")
    return tuple(steps)


class PlanCommitGate:
    """Single-request cumulative-token buffer and one-shot commit claim.

    observe() receives the cumulative stream text, not distinct token slices.
    finish() receives the final cumulative text and truthful transport status.
    claim() rechecks epoch/cancel and never returns actions twice. Caller must
    make claim under its existing writer/epoch guard; a subsequent OS input
    still requires an immediate per-event guard. This class is deliberately
    not an executor and has no background task, model, or desktop dependency.
    """

    def __init__(
        self,
        epoch: int,
        literal_payloads: Iterable[tuple[str, bool]] = (),
        *,
        max_chars: int = 8192,
        max_steps: int = 32,
    ):
        if type(epoch) is not int or epoch < 1:
            raise ValueError("positive integer epoch required")
        if (
            type(max_chars) is not int
            or type(max_steps) is not int
            or min(max_chars, max_steps) < 1
        ):
            raise ValueError("positive integer bounds required")
        payloads = tuple(literal_payloads)
        for payload in payloads:
            if (
                not isinstance(payload, (tuple, list))
                or len(payload) != 2
                or not isinstance(payload[0], str)
                or not payload[0]
                or type(payload[1]) is not bool
            ):
                raise ValueError(
                    "literal payload records must be nonempty text plus boolean save"
                )
        self.epoch = epoch
        self.literal_payloads = tuple((t, s) for t, s in payloads)
        self.max_chars = max_chars
        self.max_steps = max_steps
        self._raw = ""
        self._steps: tuple[CommitStep, ...] = ()
        self._decision = GateDecision("pending")
        self._claimed = False

    @property
    def decision(self) -> GateDecision:
        return self._decision

    def _close(
        self, status: str, reason: str = "", steps: tuple[CommitStep, ...] = ()
    ) -> GateDecision:
        self._steps = steps
        self._decision = GateDecision(status, reason, len(steps))
        return self._decision

    def _is_current(self, current_epoch: int, cancelled: bool) -> bool:
        return (
            type(current_epoch) is int and current_epoch == self.epoch and not cancelled
        )

    def observe(
        self, cumulative: str, *, current_epoch: int, cancelled: bool = False
    ) -> GateDecision:
        if not self._is_current(current_epoch, cancelled):
            return self._close("cancelled", "request epoch expired")
        if self._decision.status != "pending":
            # A second stream update after END+transport is a protocol violation
            # if it changes text. Never resurrect a committed/abstained plan.
            if self._decision.status == "committed" and cumulative != self._raw:
                return self._close("invalid", "generation changed after completion")
            return self._decision
        if not isinstance(cumulative, str) or not cumulative.startswith(self._raw):
            return self._close("invalid", "nonmonotonic cumulative stream")
        if len(cumulative) > self.max_chars:
            return self._close("invalid", "plan text exceeds configured bound")
        self._raw = cumulative
        return self._decision

    def finish(
        self,
        cumulative: str,
        *,
        current_epoch: int,
        cancelled: bool = False,
        transport_complete: bool,
        token_limit_hit: bool = False,
    ) -> GateDecision:
        decision = self.observe(
            cumulative, current_epoch=current_epoch, cancelled=cancelled
        )
        if decision.status != "pending":
            return decision
        if not transport_complete or token_limit_hit:
            return self._close("truncated", "generation did not terminate cleanly")

        lines = self._raw.strip().splitlines()
        if not lines:
            return self._close("truncated", "empty generation lacks END")
        kind = lines[0]
        if kind not in ("PLAN", "UNSUPPORTED", "AMBIGUOUS"):
            return self._close("invalid", "invalid terminal route header")
        if lines[-1] != "END":
            if "END" in lines[1:]:
                return self._close("invalid", "nonempty suffix after END")
            return self._close("truncated", "missing complete END sentinel")
        if kind != "PLAN":
            if len(lines) != 2:
                return self._close(
                    "invalid", "abstention route contains actions or suffix"
                )
            return self._close(kind.lower(), "explicit model abstention")
        if len(lines) < 3:
            return self._close("invalid", "missing typed plan body")
        try:
            steps = _parse_steps(
                "\n".join(lines[1:-1]), self.literal_payloads, self.max_steps
            )
        except (ValueError, TypeError, OverflowError, RecursionError):
            return self._close("invalid", "malformed or out-of-scope typed plan")
        return self._close("committed", steps=steps)

    def claim(
        self, *, current_epoch: int, cancelled: bool = False
    ) -> tuple[CommitStep, ...]:
        if not self._is_current(current_epoch, cancelled):
            self._close("cancelled", "request epoch expired before commit claim")
            return ()
        if self._claimed or self._decision.status != "committed":
            return ()
        self._claimed = True
        return self._steps
