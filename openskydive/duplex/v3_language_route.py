"""Optional V3 source-bound complete-plan language route.

Combines experimental IR/slot ledger with a transactional transport envelope.
No executable prefix is returned; no action or native UI code lives here.
Default runtime stays legacy until independent native/semantic qualification.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .contextual_navigation_v3 import NavigationRevisionContext

from .plan_ir_v3 import (
    SYSTEM_IR_V3,
    PlanIRValidationError,
    PlanStatus,
    bind_plan,
    build_slot_ledger,
    model_message,
    to_typed_steps,
)

SYSTEM_V3_LEDGER = SYSTEM_IR_V3 + (
    " Copy each ACTIVE_SLOT_ORDER operation including its exact name, e.g. TOGGLE:G1 is not SET_TOGGLE:G1. "
    "Join tokens with | and prefer a single line even for several applications. "
    "Example: OPEN:NOTES|WRITE:L1|OPEN:NOTEPAD|WRITE:L2."
)
SYSTEM_V3_COMPLETE = SYSTEM_V3_LEDGER + (
    "\nWrap a successful symbolic plan in PLAN and END lines. Put all symbolic action tokens between them, "
    "prefer one line with | separators, e.g. PLAN\nOPEN:NOTES|WRITE:L1|OPEN:NOTEPAD|WRITE:L2\nEND. "
    "For abstention write exactly ABSTAIN\nEND; for allowed explicit stop write STOP\nEND. "
    "No extra text before PLAN or after END. Do not emit actions without the final END line."
)


@dataclass(frozen=True)
class V3RouteResult:
    status: str
    reason: str
    steps: tuple[tuple[Any, ...], ...] = ()
    raw: str = ""
    tokens: int = 0

    @property
    def runtime_compatible(self) -> bool:
        # Desired-state toggles must remain desired-state operations; legacy
        # executor has no observed state verification for them. Never downgrade.
        return all(
            s[0] in ("open", "recall", "write_text", "click_target", "drag_slider")
            for s in self.steps
        )


def decode_complete_v3(
    qwen: Any, text: str, cancelled: Callable[[], bool], *, max_new_tokens: int = 96
) -> V3RouteResult:
    return _decode_v3(
        qwen, text, cancelled, max_new_tokens=max_new_tokens, complete_envelope=True
    )


def decode_symbolic_v3(
    qwen: Any, text: str, cancelled: Callable[[], bool], *, max_new_tokens: int = 96
) -> V3RouteResult:
    """Research-only A ablation: source-bound full IR without explicit END framing."""
    return _decode_v3(
        qwen, text, cancelled, max_new_tokens=max_new_tokens, complete_envelope=False
    )


def decode_exact_navigation_v3(qwen: Any, text: str, cancelled: Callable[[], bool],
                               *, max_new_tokens: int = 96) -> V3RouteResult:
    """Experimental navigation-only route; not enabled in any runtime mode."""
    from .exact_navigation_v3 import build_exact_navigation_ledger

    return _decode_v3(qwen, text, cancelled, max_new_tokens=max_new_tokens,
                      complete_envelope=True, ledger_builder=build_exact_navigation_ledger)

def decode_revision_navigation_v3(qwen: Any, text: str, cancelled: Callable[[], bool],
                                  *, max_new_tokens: int = 96) -> V3RouteResult:
    """Opt-in revision-language experiment; no default runtime integration."""
    from .revision_navigation_v3 import build_revision_navigation_ledger
    return _decode_v3(qwen, text, cancelled, max_new_tokens=max_new_tokens,
                      complete_envelope=True, ledger_builder=build_revision_navigation_ledger)

def decode_contextual_navigation_v3(
    qwen: Any,
    text: str,
    cancelled: Callable[[], bool],
    *,
    revision_context: NavigationRevisionContext | None = None,
    request_session: str | None = None,
    request_version: int | None = None,
    max_new_tokens: int = 96,
) -> V3RouteResult:
    """Opt-in context-aware navigation experiment; not a runtime integration."""
    from .contextual_navigation_v3 import build_contextual_navigation_ledger

    def ledger_builder(request: str):
        return build_contextual_navigation_ledger(
            request, revision_context=revision_context,
            request_session=request_session, request_version=request_version,
        )

    return _decode_v3(
        qwen, text, cancelled, max_new_tokens=max_new_tokens,
        complete_envelope=True, ledger_builder=ledger_builder,
    )


def _canonical_body(lines: list[str]) -> str:
    """Canonically separate complete tokens; never infer missing slot IDs or operands.

    V3 dev exposed Qwen inserting harmless spaces or line breaks between
    otherwise exact symbolic tokens. Accept those delimiters only, after the
    full transport has finished. The source binder still checks every token.
    """
    if not lines or any(not line.strip() for line in lines):
        raise PlanIRValidationError("empty symbolic plan line")
    tokens = [token.strip() for line in lines for token in line.split("|")]
    if any(not token for token in tokens):
        raise PlanIRValidationError("empty symbolic plan token")
    return "|".join(tokens)


def _decode_v3(
    qwen: Any,
    text: str,
    cancelled: Callable[[], bool],
    *,
    max_new_tokens: int,
    complete_envelope: bool,
    ledger_builder=build_slot_ledger,
) -> V3RouteResult:
    if cancelled():
        return V3RouteResult("cancelled", "request expired")
    try:
        ledger = ledger_builder(text)
    except PlanIRValidationError as exc:
        return V3RouteResult("abstain", str(exc))
    if cancelled():
        return V3RouteResult("cancelled", "request expired")
    if ledger.hard_stop:
        return V3RouteResult("stop", "explicit hard stop")
    prompt = model_message(ledger)
    tok = getattr(qwen, "tok", None)
    if tok is not None:
        prompt = tok.apply_chat_template(
            [
                {
                    "role": "system",
                    "content": SYSTEM_V3_COMPLETE
                    if complete_envelope
                    else SYSTEM_V3_LEDGER,
                },
                {"role": "user", "content": prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    try:
        # No prefix callback, no early stop at END: wait for actual transport
        # completion so an appended mutation cannot invalidate a released plan.
        raw, n = qwen.generate_stream_json(prompt, max_new_tokens, None, cancelled)
    except (ValueError, RuntimeError) as exc:
        return V3RouteResult("invalid", str(exc))
    if cancelled():
        return V3RouteResult("cancelled", "request expired", raw=raw, tokens=n)
    if n >= max_new_tokens:
        return V3RouteResult("invalid", "truncated transport", raw=raw, tokens=n)
    lines = raw.strip().splitlines()
    try:
        if not complete_envelope:
            plan = bind_plan(ledger, _canonical_body(lines))
        elif len(lines) == 2 and lines[0] in ("ABSTAIN", "STOP") and lines[1] == "END":
            plan = bind_plan(ledger, lines[0])
        elif len(lines) >= 3 and lines[0] == "PLAN" and lines[-1] == "END":
            plan = bind_plan(ledger, _canonical_body(lines[1:-1]))
            if plan.status is not PlanStatus.READY:
                raise PlanIRValidationError("PLAN envelope requires actions")
        else:
            raise PlanIRValidationError(
                "incomplete or malformed complete-plan envelope"
            )
        typed = to_typed_steps(plan)
    except PlanIRValidationError as exc:
        return V3RouteResult("invalid", str(exc), raw=raw, tokens=n)
    if cancelled():
        return V3RouteResult("cancelled", "request expired", raw=raw, tokens=n)
    return V3RouteResult(
        plan.status.value, "complete transport and source-bound plan", typed, raw, n
    )
