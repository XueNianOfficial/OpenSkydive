"""Conservative human-phrasing extension of the opt-in V3 navigation contract.

Only whole clauses may be consumed. Unmarked multi-step revisions, unresolved
references, unknown verbs/targets, compounds and repeated resets abstain.
No default route or executor imports this module.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
import re
from types import MappingProxyType

from . import APP_NAMES
from .exact_navigation_v3 import _Open, _finalize
from .plan_ir_v3 import Ledger, MAX_REQUEST_CHARS, PlanIRValidationError

_APP = {name: code for code, name in APP_NAMES.items()}
_VERB = r"(?:打开|进入|启动|去|前往|切换到|切到)"
_NUM = r"(?:[一二两12]\s*(?:次|遍)|一下)"
_SEQUENCE = r"(?:然后(?:再)?|随后(?:再)?|接着(?:再)?|接下来(?:再)?|之后(?:再)?|最后|再)"
_ORDER = rf"(?:首先|先|现在|{_SEQUENCE})"
_POLITE = r"(?:麻烦(?:帮我|你)?|请(?:帮我|你)?|帮我)"
_ONLY = r"(?:只(?:需|需要)?|仅(?:需)?)"
_MORE = re.compile(rf"(?:后)?(?={_SEQUENCE})")
_SPECIAL = re.compile(rf"^{_SEQUENCE}\s*")
_SEQUENCE_FULL = re.compile(_SEQUENCE)
_RESET = re.compile(
    r"(?:把|将)?(?:刚才|此前|之前|前面)(?:的|那份)?"
    r"(?:所有|全部|整个)?(?:计划|指令|操作)(?:全部|都|一律)?(?:作废|取消|撤回)"
)
_CORRECT = re.compile(r"^(?:算了|不对)\s*")
_REPLACE = re.compile(r"^(?:改成|改为|换成)\s*")


@dataclass(frozen=True)
class _Grammar:
    apps: Mapping[str, str]
    open: re.Pattern[str]
    keep: re.Pattern[str]
    bare: re.Pattern[str]
    negative: re.Pattern[str] | None
    look_targets: frozenset[str]


def _make_grammar(
    *,
    aliases: Mapping[str, str] | None = None,
    look_targets: frozenset[str] = frozenset(),
    leading_exclusions: bool = False,
) -> _Grammar:
    apps = dict(_APP)
    for name, code in (aliases or {}).items():
        if name in apps or code not in APP_NAMES:
            raise ValueError("Invalid navigation alias")
        apps[name] = code
    if not look_targets.issubset(APP_NAMES):
        raise ValueError("Invalid colloquial navigation target")
    names = "|".join(re.escape(s) for s in sorted(apps, key=len, reverse=True))
    verb = rf"(?:{_VERB}|看)" if look_targets else _VERB
    return _Grammar(
        MappingProxyType(apps),
        re.compile(
            rf"(?:{_POLITE}\s*)?(?:(?P<order>{_ORDER})\s*)?(?P<only>{_ONLY})?\s*"
            rf"(?P<repeat>连续|重复)?\s*(?P<verb>{verb})\s*"
            rf"(?P<before>{_NUM})?\s*(?P<name>{names})\s*(?P<after>{_NUM})?"
        ),
        re.compile(rf"(?:只|仅)保留(?:{_VERB})\s*(?P<name>{names})\s*的(?:操作|步骤)"),
        re.compile(rf"(?P<only>{_ONLY})?\s*(?P<name>{names})"),
        (re.compile(rf"(?:不要|别|不必|无需|不用)(?:再)?\s*{_VERB}\s*(?P<name>{names})")
         if leading_exclusions else None),
        look_targets,
    )


_BASE = _make_grammar()


def _error() -> PlanIRValidationError:
    return PlanIRValidationError("Outside conservative navigation revision grammar")


def _count(match: re.Match[str]) -> int:
    if match["before"] and match["after"]:
        raise _error()
    value = re.sub(r"\s", "", match["before"] or match["after"] or "")
    count = 2 if value and value[0] in "两二2" else 1
    if match["repeat"] and count != 2:
        raise _error()  # a qualitative repeat does not specify a count
    return count


def _opens(
    phrase: str,
    *,
    grammar: _Grammar,
    bare_replacement: bool = False,
    prior_open: bool = False,
) -> list[_Open]:
    if bare_replacement and (m := grammar.bare.fullmatch(phrase)):
        return [_Open(grammar.apps[m["name"]], 1, bool(m["only"]))]
    out = []
    rest = phrase
    while rest:
        m = grammar.open.match(rest)
        if not m:
            raise _error()
        code = grammar.apps[m["name"]]
        if m["verb"] == "看":
            # A standalone "看邮件" may be a request to read messages. Only
            # an explicitly sequenced transition in the shared launcher
            # workflow is treated as navigation, not content inspection.
            if (not (prior_open or out) or not _SEQUENCE_FULL.fullmatch(m["order"] or "")
                    or code not in grammar.look_targets or m["name"] != APP_NAMES[code]
                    or m["repeat"] or m["before"] or m["after"]):
                raise _error()
        out.append(_Open(code, _count(m), bool(m["only"])))
        rest = rest[m.end():].strip()
        if rest:
            more = _MORE.match(rest)
            if more is None:
                raise _error()
            rest = rest[more.end():]
    if not out:
        raise _error()
    return out


def _checked(segment: list[_Open], forbidden: set[str]) -> tuple[str, ...]:
    expected = _finalize(segment)
    if forbidden.intersection(expected):
        raise _error()  # contradiction, not an implicit override
    return expected


def _split(request: str) -> list[str]:
    if (not isinstance(request, str) or not request.strip() or len(request) > MAX_REQUEST_CHARS
            or any(ord(c) < 32 for c in request)):
        raise _error()
    text = request.strip()
    if text.endswith(("。", ".", "！", "!")):
        text = text[:-1].rstrip()
    return [s.strip() for s in re.split(r"[，,；;。]", text)]


def _external_prefix(clauses: list[str]) -> bool:
    """Remove a leading explicit replacement marker, never infer one.

    This helper is invoked only after the caller-supplied predecessor
    invalidation context has itself been validated. Bare app targets still
    require explicit navigation wording after the removed marker.
    """
    first = clauses[0]
    correction = _CORRECT.match(first)
    if correction:
        tail = first[correction.end():]
        if not tail:
            clauses.pop(0)
            if not clauses:
                raise _error()
            tail = clauses[0]
        first = tail
    replacement = _REPLACE.match(first)
    if not replacement:
        if correction:
            raise _error()
        return False
    clauses[0] = first[replacement.end():]
    if not clauses[0]:
        raise _error()
    return True


def _build_navigation_ledger(
    request: str, grammar: _Grammar, *, external_replacement_allowed: bool = False
) -> Ledger:
    clauses = _split(request)
    external = external_replacement_allowed and _external_prefix(clauses)
    segment: list[_Open] = []
    forbidden: set[str] = set()
    revised = external
    pending: str | None = None
    correction_is_multi = False
    for i, phrase in enumerate(clauses):
        if not phrase:
            raise _error()
        # Sequence markers may introduce special clauses too. The navigation
        # matcher still consumes them for ordinary opens.
        special = _SPECIAL.sub("", phrase, count=1)
        if grammar.negative is not None and (m := grammar.negative.fullmatch(phrase)):
            # Only leading, whole-clause workbench exclusions. They survive
            # corrections in the same request; a contradictory positive
            # command abstains even when an earlier segment is discarded.
            if segment or pending or (revised and not external):
                raise _error()
            forbidden.add(grammar.apps[m["name"]])
            continue
        if pending:
            replacement = _REPLACE.match(special)
            if pending == "correction" and not replacement:
                raise _error()
            new = _opens(special[replacement.end():] if replacement else special,
                         grammar=grammar, bare_replacement=bool(replacement))
            if pending == "correction" and correction_is_multi and not new[0].only:
                raise _error()
            segment.extend(new)
            pending = None
            continue
        if _RESET.fullmatch(special):
            if revised:
                raise _error()
            _checked(segment, forbidden)
            segment.clear()
            revised, pending = True, "whole"
            continue
        if (m := grammar.keep.fullmatch(special)):
            if revised or i != len(clauses) - 1:
                raise _error()
            _checked(segment, forbidden)
            segment = [op for op in segment if op.app == grammar.apps[m["name"]]]
            _checked(segment, forbidden)
            revised = True
            continue
        correction = _CORRECT.match(special)
        replacement = _REPLACE.match(special[correction.end():] if correction else special)
        if correction or replacement:
            if revised:
                raise _error()
            _checked(segment, forbidden)
            correction_is_multi = len(segment) > 1
            segment.clear()
            revised = True
            if correction and not special[correction.end():]:
                pending = "correction"
                continue
            if not replacement:
                raise _error()
            tail = special[correction.end():] if correction else special
            new = _opens(tail[replacement.end():], grammar=grammar, bare_replacement=True)
            if correction_is_multi and not new[0].only:
                raise _error()
            segment.extend(new)
            continue
        segment.extend(_opens(phrase, grammar=grammar, prior_open=bool(segment)))
    if pending:
        raise _error()
    expected = _checked(segment, forbidden)
    # Only source-derived active OPENs reach the prompt. Canonical wording
    # avoids dangling sequence markers and never repeats discarded app names.
    planner_text = "，".join("打开" + APP_NAMES[op.app] + ("两次" if op.count == 2 else "")
                             for op in segment)
    return Ledger(planner_text, (), tuple(sorted(Counter(expected).items())),
                  False, False, expected)


def build_revision_navigation_ledger(request: str) -> Ledger:
    """Return one source-bound, exact active plan, or fail before any decoder.

    Supported revisions, at most one:
      * explicit whole-plan reset followed by new explicit command(s);
      * '算了' / '不对' plus explicit replacement, or overt '改成';
        replacement of multiple clauses needs an explicit exclusive scope;
      * terminal '只保留打开 APP 的步骤/操作', a filter on existing clauses.
        Preserve all counts and order, never create a new app or action.

    Every discarded source clause must also parse and fit the token budget.
    """
    return _build_navigation_ledger(request, _BASE)
