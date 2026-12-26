"""Opt-in navigation-only extension with a validated caller context.

Never infer a predecessor from language or an app alias from a substring.
This pure contract cannot stop/undo actions already dispatched by an older
request. It is not plugged into the runtime, cancellation or motor system.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from .plan_ir_v3 import Ledger, PlanIRValidationError
from .revision_navigation_v3 import _build_navigation_ledger, _make_grammar

# Reviewed aliases only for the three shared workbench launchers. Generic
# words (e.g. 文件/文本/选项) and aliases of unrelated desktop apps stay out.
_GRAMMAR = _make_grammar(
    aliases={"收件箱": "mail", "邮箱": "mail", "日程": "calendar",
             "日程安排": "calendar", "网盘": "files"},
    look_targets=frozenset(("mail", "calendar", "files")),
    leading_exclusions=True,
)



def _finite_clock(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    return 0 <= value <= 2**53 and math.isfinite(value)


@dataclass(frozen=True)
class NavigationRevisionContext:
    """Caller-supplied metadata for a *new* request invalidating its immediate predecessor.

    All times must be from the same session-local monotonic clock. The
    caller must obtain them from its real version/cancellation boundary,
    never infer them from request text or set them solely to enable parsing.
    The predecessor may already have produced effects; no undo is implied.
    """

    current_session: str
    predecessor_session: str
    current_version: int
    predecessor_version: int
    submitted_at: float
    invalidated_at: float
    observed_at: float

    def validated(self) -> bool:
        times = (self.submitted_at, self.invalidated_at, self.observed_at)
        if not all(_finite_clock(t) for t in times):
            return False
        return (
            type(self.current_session) is str and type(self.predecessor_session) is str
            and bool(self.current_session.strip())
            and self.current_session == self.predecessor_session
            and type(self.current_version) is int
            and type(self.predecessor_version) is int
            and self.predecessor_version > 0
            and self.current_version == self.predecessor_version + 1
            and self.submitted_at <= self.invalidated_at <= self.observed_at
        )


def build_contextual_navigation_ledger(
    request: str, *, revision_context: NavigationRevisionContext | None = None,
    request_session: str | None = None, request_version: int | None = None,
) -> Ledger:
    """Bind explicit navigation and prefix-only exclusions to an exact ledger.

    A leading replacement marker in a separate request may be used only with
    explicit validated predecessor invalidation context. It still needs an
    explicit navigation command and authorizes no old target. The caller must
    independently identify the current request; a context cannot grant its
    own use to a different request. Intra-request
    revisions follow the earlier bounded grammar; no fallback on abstention.
    """
    if revision_context is not None and (
        type(revision_context) is not NavigationRevisionContext or not revision_context.validated()
        or type(request_session) is not str or request_session != revision_context.current_session
        or type(request_version) is not int or request_version != revision_context.current_version
    ):
        raise PlanIRValidationError("Unverified request supersession context")
    return _build_navigation_ledger(
        request, _GRAMMAR, external_replacement_allowed=revision_context is not None
    )
