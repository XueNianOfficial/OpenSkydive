"""Exact, experimental contract for complete *navigation-only* plans.

This does not execute, recover or invent actions. It accepts a small explicit
Chinese grammar, creates a source ledger, then leaves complete-plan decoding
and binding to the existing V3 route. The legacy V3 route remains unchanged.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re

from . import APP_NAMES
from .plan_ir_v3 import Ledger, MAX_PLAN_TOKENS, MAX_REQUEST_CHARS, PlanIRValidationError

# Exact display names only: don't guess apps or accept ambiguous aliases.
_APP = {name: code for code, name in APP_NAMES.items()}
_NAMES = "|".join(re.escape(s) for s in sorted(_APP, key=len, reverse=True))
_NUM = r"(?:一|1|二|两|2)次"
_OPEN = re.compile(
    rf"(?:首先|先|然后|接着|再|最后)?\s*(?P<only>只)?\s*(?:连续)?\s*"
    rf"(?:打开|进入|启动|去)\s*(?P<before>{_NUM})?\s*(?P<name>{_NAMES})"
    rf"\s*(?P<after>{_NUM})?"
)
_RESET = re.compile(r"(?:刚才|此前|前面)(?:的)?(?:计划|指令|操作)(?:全部)?(?:作废|取消|撤回)")
_REPLACE = re.compile(r"(?:改成|改为)\s*")


@dataclass(frozen=True)
class _Open:
    app: str
    count: int
    only: bool


def _open(clause: str) -> _Open:
    m = _OPEN.fullmatch(clause)
    if not m or (m["before"] and m["after"]):
        raise PlanIRValidationError("Outside exact navigation grammar")
    count = 2 if (m["before"] or m["after"] or "") in ("两次", "二次", "2次") else 1
    return _Open(_APP[m["name"]], count, bool(m["only"]))


def _finalize(segment: list[_Open]) -> tuple[str, ...]:
    if not segment or (any(op.only for op in segment) and len(segment) != 1):
        raise PlanIRValidationError("Empty or conflicting navigation segment")
    if sum(op.count for op in segment) > MAX_PLAN_TOKENS:
        raise PlanIRValidationError("Navigation segment exceeds token budget")
    return tuple(op.app for op in segment for _ in range(op.count))


def build_exact_navigation_ledger(request: str) -> Ledger:
    """Parse complete clauses; never borrow repetitions from adjacent apps.

    Each preceding segment must itself be in grammar (even if revoked). At
    most one explicit, punctuated revision; no silent partial parsing, quote
    unwrapping, app aliasing or fallback to a more permissive route on failure.
    """
    if (not isinstance(request, str) or not request.strip() or len(request) > MAX_REQUEST_CHARS
            or any(ord(c) < 32 for c in request)):
        raise PlanIRValidationError("Empty, oversized or non-text navigation request")
    text = request.strip()
    if text.endswith(("。", ".", "！", "!")):
        text = text[:-1].rstrip()
    clauses = [s.strip() for s in re.split(r"[，,；;]", text)]
    segment: list[_Open] = []
    active_clauses: list[str] = []
    revised = False
    prefix_rule: str | None = None
    for clause in clauses:
        if not clause:
            raise PlanIRValidationError("Empty navigation clause")
        if prefix_rule is not None:
            prefix = _REPLACE.match(clause)
            if prefix_rule == "required" and prefix is None:
                raise PlanIRValidationError("Explicit replacement expected after cancellation")
            if prefix:
                clause = clause[prefix.end():]
            prefix_rule = None
        elif clause == "算了" or _RESET.fullmatch(clause):
            if revised:
                raise PlanIRValidationError("Nested revision outside bounded grammar")
            _finalize(segment)
            segment.clear()
            active_clauses.clear()
            revised = True
            prefix_rule = "required" if clause == "算了" else "optional"
            continue
        segment.append(_open(clause))
        active_clauses.append(clause)
    if prefix_rule is not None:
        raise PlanIRValidationError("Missing replacement after revision")
    expected = _finalize(segment)
    return Ledger(
        "，".join(active_clauses), (), tuple(sorted(Counter(expected).items())),
        False, False, expected,
    )
