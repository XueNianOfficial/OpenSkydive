"""Experimental V3 structured symbolic plan contract. No I/O or execution.

Only validated, immutable source-bound operations leave this module. This is
not mounted on the current runtime and does not authorize desktop actions.
A language model receives IDs, never literal values; a deterministic binder
checks the complete final plan and preserves desired toggle state.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from enum import Enum

from . import APP_NAMES, APP_SYNONYMS, RECALL

MAX_REQUEST_CHARS = 512
MAX_LITERAL_CHARS = 64
MAX_EXPRESSION_CHARS = 24
MAX_SLOTS = 16
MAX_PLAN_TOKENS = 24


class PlanIRValidationError(ValueError):
    """Malformed, unsupported or ambiguous source/IR; caller should abstain."""


class Kind(str, Enum):
    LITERAL = "literal"
    EXPR = "expr"
    PERCENT = "percent"
    TOGGLE = "toggle"


class Operation(str, Enum):
    OPEN = "OPEN"
    WRITE = "WRITE"
    CALC = "CALC"
    SLIDER = "SLIDER"
    TOGGLE = "TOGGLE"
    SET_TOGGLE = "SET_TOGGLE"
    RECALL = "RECALL"


class ToggleMode(str, Enum):
    FLIP = "flip"
    ON = "on"
    OFF = "off"


class WriteMode(str, Enum):
    SAVE = "save"
    DRAFT = "draft"


class PlanStatus(str, Enum):
    READY = "ready"
    ABSTAIN = "abstain"
    STOP = "stop"


@dataclass(frozen=True)
class SourceSpan:
    start: int
    end: int


@dataclass(frozen=True)
class Slot:
    id: str
    kind: Kind
    span: SourceSpan  # Python character indices in unmodified request, [start,end).
    value: str | int | ToggleMode
    target: str
    write_mode: WriteMode | None = None
    active: bool = True


@dataclass(frozen=True)
class Ledger:
    planner_text: str
    slots: tuple[Slot, ...]
    open_allowance: tuple[tuple[str, int], ...]
    recall_allowed: bool
    hard_stop: bool
    required_opens: tuple[str, ...] = ()

    @property
    def active_slots(self) -> tuple[Slot, ...]:
        return tuple(s for s in self.slots if s.active)


@dataclass(frozen=True)
class BoundOperation:
    op: Operation
    target: str = ""
    slot_id: str | None = None
    source_span: SourceSpan | None = None
    value: str | int | None = None
    write_mode: WriteMode | None = None
    toggle_mode: ToggleMode | None = None

    @property
    def requires_state_check(self) -> bool:
        # A desired state is never lowered into blind click/toggle.
        return self.op is Operation.SET_TOGGLE


@dataclass(frozen=True)
class BoundPlan:
    status: PlanStatus
    operations: tuple[BoundOperation, ...] = ()


# Only narrowly recognized, existing workbench apps. These are not OS launch paths.
_APP_ALIASES = {
    **APP_NAMES,
}
_APP_NAMES_TO_CODE = {display: code for code, display in _APP_ALIASES.items()}
# Limit ambiguous generic aliases ("文件", "文本", "选项") when source-bound.
for _alias in (
    "文本编辑器",
    "文档编辑器",
    "备忘录",
    "笔记",
    "便笺",
    "算盘",
    "控制面板",
    "偏好设置",
    "网盘",
    "资料库",
    "日程",
    "日程安排",
    "排期",
    "邮箱",
    "收件箱",
    "命令行",
    "控制台",
):
    _code = APP_SYNONYMS.get(_alias) or {
        "文本编辑器": "notepad",
        "文档编辑器": "notepad",
        "便笺": "notes",
        "日程安排": "calendar",
    }.get(_alias)
    if _code:
        _APP_NAMES_TO_CODE[_alias] = _code
_APP_MENTION = re.compile(
    "|".join(map(re.escape, sorted(_APP_NAMES_TO_CODE, key=len, reverse=True)))
)
_OPEN_CODES = {v.upper(): v for v in APP_NAMES}
_EDITOR_TARGET = {"notepad": "notepad_editor", "notes": "notes_input"}
_NEGATED = re.compile(
    r"(?:不要|别|不必|无需|不用|不去|不看|不能|禁止|取消)(?:再|去|打开|启动|访问|进入|切换到|切到|看|点|点击|按一下|按|拨动|切换)?\s*$"
)
_MANDATORY_OPEN_CUE = re.compile(
    r"(?:打开|启动|访问|进入|切换到|切到|切换至|前往|唤出|呼出|来到)\s*(?:一下|那个|这个)?\s*$"
)
_REPEAT_OPEN = re.compile(
    r"(?:连续|重复|打开|启动|访问|进入)(?:打开|启动)?\s*(?:两|二|2)\s*次"
)
_RECALL = re.compile(
    r"^(?:常用|常用项)$|(?:打开|访问|进入|使用|唤出|选择|选|切换到|换到|切回)[^，。；;\r\n]{0,8}(?:常用应用|常用项|常用工具|常用窗口|常用)"
)
_MEMORY_MUTATION = re.compile(
    r"设为常用|设成常用|设置为常用|记住常用|更新常用|覆盖常用|替换常用|设成默认|记住刚才|记住当前|当常用"
)
_HARD_STOP = frozenset(
    (
        "停",
        "停止",
        "暂停",
        "立即停止",
        "住手",
        "停止任务",
        "取消任务",
        "不要继续",
        "不要做了",
    )
)
_GLOBAL_RESET = re.compile(
    r"(?:前面|此前|刚才)(?:的)?(?:所有|全部|整个)?(?:指令|计划|操作)(?:全部|一律)?(?:作废|取消|撤回)"
)
_AMBIG_REVISION = re.compile(
    r"算了|不对[，,。；;]|撤回(?:前面|刚才|上一步)|取消(?:上一步|刚才那一步)"
)
_QUOTE = re.compile(r"「([^「」\r\n]+)」")
_PREFIX = re.compile(
    r"(?P<verb>只输入|仅输入|只写草稿|只写|保存(?:文本|文字|原句|便签)?|"
    r"写入|输入|记录|写下|键入|录入|暂记|填入|填写|留下一行)"
    r"(?:以下|这段|这行|这句话|这一行|这几个字|那行|文字|文本|内容|字面量|原句|原话|草稿)?"
    r"\s*[:：]?\s*$"
)
_MODE_CUE = r"不要保存|不用保存|暂不保存|暂时不保存|先不保存|先别保存|别保存|不保存|不做保存|只写草稿|只输入|仅输入|保存(?:文本|内容|好|下来)?"
_SUFFIX = re.compile(
    r"^[\s，,。；;]*(?:(?:并且|并|然后|随后|接着|最后|再|写完后|完成后|输入后|录入后|写入后|请|记得|务必|"
    r"这次|本次|此时|先|暂时|将|把)\s*){0,5}(?P<mode>" + _MODE_CUE + r")"
)
_PERCENT = re.compile(r"(?<![\d.])([+-]?\d+(?:\.\d+)?)\s*[%％]")
_PERCENT_LEFTOVER = re.compile(r"[%％]")
_EXPR = re.compile(r"(?<![\d.])(\d+(?:\s*[+*\-×]\s*\d+)+)\s*(=)?(?![\d.])")
_EXPR_UNSUPPORTED = re.compile(
    r"\d\s*[/÷]\s*\d|\d+\.\d+\s*[+*\-×]|\d+\s*[+*\-×]\s*\d+\.\d+"
)
_SLIDER_WORDS = re.compile(r"滑块|滑动条|滑杆|拉杆|比例条|百分比滑杆|百分比控件")
_TOGGLE_TARGET = {
    "同步": "toggle_sync",
    "提醒": "toggle_notify",
    "通知": "toggle_notify",
    "加速": "toggle_turbo",
    "性能加速": "toggle_turbo",
    "云同步": "toggle_sync",
}
_TOGGLE_NOUN = re.compile(r"(云同步|性能加速|同步|提醒|通知|加速)开关")
_TOGGLE_CUE = (
    r"设为开启|设为关闭|调为开启|调为关闭|保持开启|保持关闭|"
    r"打开|开启|启用|关闭|禁用|关掉|"
    r"切换|点按|点击|点一下|拨动|扳动|按一下|切一下|按|点|拨"
)
_TOGGLE_BEFORE = re.compile(
    r"(?P<cue>" + _TOGGLE_CUE + r")\s*(?:一下|一次)?(?:那个|这个|该|的)?\s*$"
)
_TOGGLE_AFTER = re.compile(r"^\s*(?:给它|把它)?\s*(?P<cue>" + _TOGGLE_CUE + r")")
_UNSUPPORTED_ACTION = re.compile(
    r"发送邮件|发送消息|群发|下载安装|下载安装包|删除文件|格式化|修改密码|支付款项|付款|执行命令|运行命令"
)
_SLOT_TOKEN = re.compile(
    r"^(WRITE|CALC|SLIDER|TOGGLE|SET_TOGGLE):([LEPG][1-9]\d{0,2})$"
)
_OPEN_TOKEN = re.compile(r"^OPEN:([A-Z]+)$")

SYSTEM_IR_V3 = (
    "You output one complete final plan only, using | separators and the exact grammar: "
    "OPEN:NOTEPAD, OPEN:NOTES, OPEN:CALC, OPEN:SETTINGS, OPEN:FILES, OPEN:CALENDAR, "
    "OPEN:MAIL, OPEN:TERMINAL, WRITE:L#, CALC:E#, SLIDER:P#, TOGGLE:G#, SET_TOGGLE:G#, RECALL. "
    "The provided ACTIVE_SLOT_ORDER is authoritative; consume each active ID exactly once, in order. "
    "Never emit literal text, numbers, percent values, filenames, target names, save keys, or unlisted IDs. "
    "For a desired toggle state use SET_TOGGLE, never TOGGLE. "
    "Use only authorized OPEN targets; for unsupported or ambiguous instructions output ABSTAIN. "
    "STOP is available only for an explicit stop request. Do not output commentary, JSON or code."
)


def _mode(cue: str) -> WriteMode:
    # Negative/draft alternatives precede the positive suffix in regexes.
    if any(ch in cue for ch in ("不", "别", "只", "仅", "草稿")):
        return WriteMode.DRAFT
    return WriteMode.SAVE


def _suffix_mode(text: str) -> WriteMode | None:
    modes = set()
    rest = text
    for _ in range(6):
        match = _SUFFIX.match(rest)
        if not match:
            break
        modes.add(_mode(match.group("mode")))
        rest = rest[match.end() :]
    if len(modes) > 1:
        raise PlanIRValidationError(
            "Conflicting postfix save/draft cues in one literal clause"
        )
    return next(iter(modes)) if modes else None


def _toggle_mode(cue: str) -> ToggleMode:
    if any(x in cue for x in ("关闭", "禁用", "关掉")):
        return ToggleMode.OFF
    if any(x in cue for x in ("开启", "打开", "启用")):
        return ToggleMode.ON
    return ToggleMode.FLIP


def _blank_spans(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for a, b in spans:
        chars[a:b] = [" "] * (b - a)
    return "".join(chars)


def _mentions(outside: str) -> list[tuple[int, int, str]]:
    mentions = []
    for m in _APP_MENTION.finditer(outside):
        if _NEGATED.search(outside[max(0, m.start() - 16) : m.start()]):
            continue
        code = _APP_NAMES_TO_CODE[m.group(0)]
        if (
            code == "settings"
            and re.match(r"\s*(?:为|成|在|到)", outside[m.end() :])
            and not _MANDATORY_OPEN_CUE.search(
                outside[max(0, m.start() - 18) : m.start()]
            )
        ):
            continue  # “把滑块设置为...” is a verb, not a second app mention.
        mentions.append((m.start(), m.end(), code))
    return mentions


def _nearest_owner(mentions, start: int) -> str:
    prior = [code for a, b, code in mentions if b <= start]
    return prior[-1] if prior else ""


def _require_owner(mentions, start: int, allowed: set[str], name: str) -> str:
    owner = _nearest_owner(mentions, start)
    if owner not in allowed:
        raise PlanIRValidationError(
            f"{name} requires an explicit preceding workbench app"
        )
    return owner


def _validate_value_spans(spans: list[tuple[int, int]]) -> None:
    last = -1
    for a, b in sorted(spans):
        if a < last or a >= b:
            raise PlanIRValidationError("Overlapping or empty source slot spans")
        last = b


def build_slot_ledger(request: str) -> Ledger:
    """Extract source slots and local binding metadata; fail closed if ambiguous."""
    if (
        not isinstance(request, str)
        or not request.strip()
        or len(request) > MAX_REQUEST_CHARS
    ):
        raise PlanIRValidationError("Empty or oversized request")
    if any(ord(c) < 32 and c not in "\t\r\n" for c in request):
        raise PlanIRValidationError("Control character in request")
    hard_stop = request.strip().rstrip("。！!").strip() in _HARD_STOP
    if hard_stop:
        return Ledger("Explicit stop request.", (), (), False, True)

    literals = list(_QUOTE.finditer(request))
    quote_spans = [m.span() for m in literals]
    outside = _blank_spans(request, quote_spans)
    if re.search(r"[「」“”‘’]", outside) or outside.count('"'):
        raise PlanIRValidationError("Only complete 「literal」 operands are supported")
    if _MEMORY_MUTATION.search(outside) or _UNSUPPORTED_ACTION.search(outside):
        raise PlanIRValidationError("Operation outside V3 experimental scope")

    resets = list(_GLOBAL_RESET.finditer(outside))
    active_from = resets[-1].end() if resets else 0
    active_outside = outside[active_from:]
    if _AMBIG_REVISION.search(active_outside):
        raise PlanIRValidationError(
            "Ambiguous correction; use a complete replacement request"
        )
    mentions = _mentions(outside)
    active_mentions = [(a, b, owner) for a, b, owner in mentions if a >= active_from]
    found: list[
        tuple[int, int, Kind, str | int | ToggleMode, str, WriteMode | None]
    ] = []

    # First collect each literal's immediately preceding explicit write verb.
    # Its start delimits the preceding literal's suffix scope, so a save/draft
    # marker of the next literal cannot leak backward through a nearby clause.
    prefixes = []
    for i, m in enumerate(literals):
        left_start = literals[i - 1].end() if i else 0
        left = request[left_start : m.start()]
        match = _PREFIX.search(left)
        if not match:
            raise PlanIRValidationError("Literal requires a local write/input verb")
        abs_start = left_start + match.start()
        if _NEGATED.search(request[max(left_start, abs_start - 12) : abs_start]):
            raise PlanIRValidationError("Negated literal write verb is ambiguous")
        prefixes.append((abs_start, match.group("verb")))
    for i, m in enumerate(literals):
        literal = m.group(1)
        if (
            len(literal) > MAX_LITERAL_CHARS
            or not literal.strip()
            or any(ord(c) < 32 for c in literal)
        ):
            raise PlanIRValidationError(
                "Literal is empty, oversized or contains control characters"
            )
        prefix_start, verb = prefixes[i]
        prefix_mode = _mode(verb) if verb.startswith(("只", "仅", "保存")) else None
        right_end = prefixes[i + 1][0] if i + 1 < len(prefixes) else len(request)
        # A clear global reset after this literal is also a hard clause boundary.
        right_end = min(
            [right_end] + [r.start() for r in resets if r.start() >= m.end()]
        )
        suffix_mode = _suffix_mode(request[m.end() : right_end])
        if (
            prefix_mode is not None
            and suffix_mode is not None
            and prefix_mode is not suffix_mode
        ):
            raise PlanIRValidationError(
                "Conflicting save/draft intent in one literal clause"
            )
        mode = prefix_mode or suffix_mode
        if mode is None:
            raise PlanIRValidationError(
                "Explicit save or draft intent required for each literal"
            )
        owner = _require_owner(
            active_mentions if m.start() >= active_from else mentions,
            prefix_start,
            set(_EDITOR_TARGET),
            "literal",
        )
        found.append(
            (m.start(), m.end(), Kind.LITERAL, literal, _EDITOR_TARGET[owner], mode)
        )

    # Validate expressions and percentages outside opaque quoted operands.
    if _EXPR_UNSUPPORTED.search(outside):
        raise PlanIRValidationError(
            "Only bounded integer +, -, * expressions are supported"
        )
    exprs = list(_EXPR.finditer(outside))
    for m in exprs:
        if (m.end() < len(outside) and outside[m.end()] in ".0123456789") or re.match(
            r"\s*=\s*\d", outside[m.end() :]
        ):
            raise PlanIRValidationError("Ambiguous arithmetic suffix")
        expr = re.sub(r"\s+", "", m.group(1)).replace("×", "*") + "="
        if len(expr) > MAX_EXPRESSION_CHARS:
            raise PlanIRValidationError("Expression too long")
        _require_owner(
            active_mentions if m.start() >= active_from else mentions,
            m.start(),
            {"calc"},
            "expression",
        )
        found.append((m.start(), m.end(), Kind.EXPR, expr, "calc", None))

    percents = list(_PERCENT.finditer(outside))
    if _PERCENT_LEFTOVER.search(_blank_spans(outside, [m.span() for m in percents])):
        raise PlanIRValidationError("Malformed/unbound percent operand")
    for m in percents:
        s = m.group(1)
        if not s.isdecimal() or not s.isascii() or not 0 <= int(s) <= 100:
            raise PlanIRValidationError(
                "Slider must be an explicitly bound integer 0..100"
            )
        _require_owner(
            active_mentions if m.start() >= active_from else mentions,
            m.start(),
            {"settings"},
            "percent",
        )
        before = outside[max(0, m.start() - 32) : m.start()]
        after = outside[m.end() : min(len(outside), m.end() + 16)]
        local = (
            re.split(r"[、，,。；;]", before)[-1] + re.split(r"[、，,。；;]", after)[0]
        )
        if not _SLIDER_WORDS.search(local):
            raise PlanIRValidationError("Percent has no local slider target")
        found.append((m.start(), m.end(), Kind.PERCENT, int(s), "slider_knob", None))

    cue_spans = []
    for m in _TOGGLE_NOUN.finditer(outside):
        left_start = max(0, m.start() - 24)
        left = outside[left_start : m.start()]
        right = outside[m.end() : min(len(outside), m.end() + 16)]
        before = _TOGGLE_BEFORE.search(left)
        after = _TOGGLE_AFTER.match(right)
        if before and _NEGATED.search(left[: before.start()]):
            raise PlanIRValidationError("Negated toggle action is unsupported")
        if not before and not after:
            raise PlanIRValidationError("Toggle requires a local explicit flip/set cue")
        modes = [_toggle_mode(q.group("cue")) for q in (before, after) if q]
        if len(set(modes)) != 1:
            raise PlanIRValidationError("Conflicting toggle intent")
        for q, offset in ((before, left_start), (after, m.end())):
            if q:
                cue_spans.append((offset + q.start("cue"), offset + q.end("cue")))
        _require_owner(
            active_mentions if m.start() >= active_from else mentions,
            m.start(),
            {"settings"},
            "toggle",
        )
        found.append(
            (
                m.start(),
                m.end(),
                Kind.TOGGLE,
                modes[0],
                _TOGGLE_TARGET[m.group(1)],
                None,
            )
        )

    _validate_value_spans(
        cue_spans
    )  # one source cue cannot drive two adjacent toggle operands
    if _SLIDER_WORDS.search(active_outside) and not any(
        m.start() >= active_from for m in percents
    ):
        raise PlanIRValidationError(
            "Slider operation requires an explicit percent unit and value"
        )
    if len(found) > MAX_SLOTS:
        raise PlanIRValidationError("Too many operand slots")
    found.sort(key=lambda x: x[0])
    _validate_value_spans([(a, b) for a, b, *_ in found])
    ids = {Kind.LITERAL: "L", Kind.EXPR: "E", Kind.PERCENT: "P", Kind.TOGGLE: "G"}
    counts = Counter()
    slots = []
    for a, b, kind, val, target, mode in found:
        counts[kind] += 1
        slots.append(
            Slot(
                ids[kind] + str(counts[kind]),
                kind,
                SourceSpan(a, b),
                val,
                target,
                mode,
                a >= active_from,
            )
        )
    # Build planner text without values, including explicit toggle desired state.
    # Retain only active clause text after a well-defined global reset.
    pos = active_from
    pieces = []
    for s in slots:
        if not s.active:
            continue
        pieces.append(request[pos : s.span.start])
        marker = s.id + ":" + s.kind.value + ":" + s.target
        if s.write_mode:
            marker += ":" + s.write_mode.value
        if s.kind is Kind.TOGGLE:
            marker += ":" + s.value.value
        pieces.append("[" + marker + "]")
        pos = s.span.end
    pieces.append(request[pos:])
    planner_text = "".join(pieces).strip()
    op_counts = Counter(code for _, _, code in active_mentions)
    # A named app may be repeated only when the source explicitly repeats the
    # mention or says to open the same app twice. No arbitrary duplicate opens.
    for a, b, code in active_mentions:
        local = outside[max(active_from, a - 15) : min(len(outside), b + 15)]
        if _REPEAT_OPEN.search(local):
            op_counts[code] = max(2, op_counts[code])
    # Direct imperative app opens are deterministic enough to enforce an
    # ordered subsequence. More nuanced app intent remains a language task.
    required = []
    for a, b, code in active_mentions:
        if _MANDATORY_OPEN_CUE.search(outside[max(active_from, a - 18) : a]):
            required.append(code)
    recall_allowed = bool(_RECALL.search(active_outside.strip()))
    return Ledger(
        planner_text,
        tuple(slots),
        tuple(sorted(op_counts.items())),
        recall_allowed,
        False,
        tuple(required),
    )


def model_message(ledger: Ledger) -> str:
    """Construct only redacted planning data (no literal/calculation values)."""
    active = []
    for s in ledger.active_slots:
        op = {
            Kind.LITERAL: Operation.WRITE.value,
            Kind.EXPR: Operation.CALC.value,
            Kind.PERCENT: Operation.SLIDER.value,
            Kind.TOGGLE: Operation.TOGGLE.value,
        }[s.kind]
        if s.kind is Kind.TOGGLE and s.value is not ToggleMode.FLIP:
            op = Operation.SET_TOGGLE.value
        active.append(op + ":" + s.id)
    allow = (
        ", ".join("OPEN:" + k.upper() + " x" + str(n) for k, n in ledger.open_allowance)
        or "(none)"
    )
    return (
        "REQUEST: "
        + ledger.planner_text
        + "\nAUTHORIZED_OPEN: "
        + allow
        + "\nACTIVE_SLOT_ORDER: "
        + (", ".join(active) or "(none)")
        + "\nREQUIRED_OPEN_SUBSEQUENCE: "
        + (", ".join("OPEN:" + x.upper() for x in ledger.required_opens) or "(none)")
        + "\nRECALL_ALLOWED: "
        + str(ledger.recall_allowed)
        + "\nSTOP_ALLOWED: "
        + str(ledger.hard_stop)
    )


def bind_plan(ledger: Ledger, raw: str) -> BoundPlan:
    """Validate the complete symbolic plan; produce no partial operations on error."""
    if not isinstance(raw, str) or len(raw) > 1024 or not raw.strip():
        raise PlanIRValidationError("Empty or oversized plan")
    text = raw.strip()
    if text == "ABSTAIN":
        return BoundPlan(PlanStatus.ABSTAIN)
    if text == "STOP":
        if not ledger.hard_stop:
            raise PlanIRValidationError("Unrequested stop")
        return BoundPlan(PlanStatus.STOP)
    if ledger.hard_stop:
        raise PlanIRValidationError("No actions permitted for hard stop")
    tokens = text.split("|")
    if len(tokens) > MAX_PLAN_TOKENS or any(not t or t != t.strip() for t in tokens):
        raise PlanIRValidationError("Invalid delimiters/length")
    sources = {s.id: s for s in ledger.slots}
    order = [s.id for s in ledger.active_slots]
    used = []
    current = ""
    opened = Counter()
    allowance = dict(ledger.open_allowance)
    recall_count = 0
    out = []
    for t in tokens:
        if t == "RECALL":
            recall_count += 1
            if not ledger.recall_allowed or recall_count > 1:
                raise PlanIRValidationError("Unrequested or repeated recall")
            out.append(BoundOperation(Operation.RECALL, RECALL))
            current = ""  # recall target is not known without runtime state
            continue
        m = _OPEN_TOKEN.fullmatch(t)
        if m:
            app = _OPEN_CODES.get(m.group(1))
            if app is None or app not in allowance:
                raise PlanIRValidationError("Unsupported or unrequested app")
            opened[app] += 1
            if opened[app] > allowance[app]:
                raise PlanIRValidationError("Unrequested duplicate open")
            out.append(BoundOperation(Operation.OPEN, app))
            current = app
            continue
        m = _SLOT_TOKEN.fullmatch(t)
        if not m:
            raise PlanIRValidationError("Unknown action, raw value or invalid token")
        operation = Operation(m.group(1))
        name = m.group(2)
        slot = sources.get(name)
        if slot is None or not slot.active or name in used:
            raise PlanIRValidationError("Missing, inactive or duplicate slot reference")
        if len(used) >= len(order) or order[len(used)] != name:
            raise PlanIRValidationError("Slot references must preserve source order")
        if operation is Operation.WRITE:
            if (
                slot.kind is not Kind.LITERAL
                or _EDITOR_TARGET.get(current) != slot.target
                or slot.write_mode is None
            ):
                raise PlanIRValidationError(
                    "Literal must bind exact current editor and write mode"
                )
            out.append(
                BoundOperation(
                    operation,
                    slot.target,
                    name,
                    slot.span,
                    slot.value,
                    write_mode=slot.write_mode,
                )
            )
        elif operation is Operation.CALC:
            if slot.kind is not Kind.EXPR or current != "calc":
                raise PlanIRValidationError("Expression must bind the calculator")
            out.append(
                BoundOperation(operation, slot.target, name, slot.span, slot.value)
            )
        elif operation is Operation.SLIDER:
            if slot.kind is not Kind.PERCENT or current != "settings":
                raise PlanIRValidationError("Percent must bind the settings slider")
            out.append(
                BoundOperation(operation, slot.target, name, slot.span, slot.value)
            )
        else:
            if slot.kind is not Kind.TOGGLE or current != "settings":
                raise PlanIRValidationError(
                    "Toggle must bind an explicit settings control"
                )
            if (operation is Operation.TOGGLE) != (slot.value is ToggleMode.FLIP):
                raise PlanIRValidationError(
                    "Flip and desired-state set are not interchangeable"
                )
            out.append(
                BoundOperation(
                    operation, slot.target, name, slot.span, toggle_mode=slot.value
                )
            )
        used.append(name)
    if used != order:
        raise PlanIRValidationError("Missing required source operand(s)")
    opens = iter(op.target for op in out if op.op is Operation.OPEN)
    for required in ledger.required_opens:
        if not any(a == required for a in opens):
            raise PlanIRValidationError("Missing/reordered direct requested app open")
    if ledger.recall_allowed and recall_count == 0:
        raise PlanIRValidationError("Missing explicitly requested recall")
    if not out:
        raise PlanIRValidationError("Empty action plan")
    return BoundPlan(PlanStatus.READY, tuple(out))


type TypedStep = tuple[str, str, str, int | bool | None, bool | None]
_CALC_KEYS = {"+": "calc_plus", "-": "calc_minus", "*": "calc_mul", "=": "calc_eq"}


def to_typed_steps(plan: BoundPlan) -> tuple[TypedStep, ...]:
    """Offline semantic projection for evaluation; not a runtime API.

    SET_TOGGLE stays an explicit desired-state operation: a future caller must
    observe that exact control and verify state rather than perform a blind flip.
    """
    out = []
    for op in plan.operations:
        if op.op is Operation.OPEN:
            out.append(("open", op.target, "", None, None))
        elif op.op is Operation.RECALL:
            out.append(("recall", op.target, "", None, None))
        elif op.op is Operation.WRITE:
            out.append(
                (
                    "write_text",
                    op.target,
                    str(op.value),
                    None,
                    op.write_mode is WriteMode.SAVE,
                )
            )
        elif op.op is Operation.CALC:
            for char in str(op.value):
                out.append(
                    (
                        "click_target",
                        "calc_" + char if char.isdigit() else _CALC_KEYS[char],
                        "",
                        None,
                        None,
                    )
                )
        elif op.op is Operation.SLIDER:
            out.append(("drag_slider", op.target, "", op.value, None))
        elif op.op is Operation.TOGGLE:
            out.append(("click_target", op.target, "", None, None))
        elif op.op is Operation.SET_TOGGLE:
            out.append(
                ("set_toggle", op.target, "", op.toggle_mode is ToggleMode.ON, None)
            )
    return tuple(out)
