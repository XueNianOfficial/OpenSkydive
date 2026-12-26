"""Frame freshness, adaptive vision scheduling and speculative language planning.

The caller supplies the frame feed and inference backends. Priority encoding is opt-in.
"""

from __future__ import annotations

import asyncio
import inspect
import re
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from time import perf_counter as now
from typing import Any, Self

import numpy as np

from ..atlas.actions import FastInterrupt
from ..studio.capture import Frame, drain_worker
from . import (
    APP_CODES,
    APP_SYNONYMS,
    APP_TO_TARGET,
    CALC_SYMBOL_TO_TARGET,
    MEMORIZE,
    MODE_NAMES,
    RECALL,
    TARGETS,
    TOGGLE_SYNONYMS,
    ViewPrediction,
)

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


@dataclass(frozen=True)
class Mode:
    """Execution mode configuration for controlled paired Stage 15 ablations."""

    name: str = "duplex_full"
    continuous: bool = True
    delta_gate: bool = True
    llm_pacing: bool = True
    streaming: bool = True
    use_fast_planner: bool = True
    lookahead: bool = True
    preempt: bool = True
    verify: str = "learned"  # "learned" | "none" | "pixel"
    fast_threshold: float = 0.85
    delta_threshold: float = 0.20
    paced_interval: float = 0.050
    feedback_replan: bool = False
    plan_protocol: str = "v2_stream"
    priority_vision: bool = False  # Opt-in research ablation only.
    priority_watchdog_interval: float = 0.100
    priority_min_interval: float = 0.025
    priority_roi_radius: int = 8

    def __post_init__(self) -> None:
        if self.name not in MODE_NAMES:
            raise ValueError(
                f"Unknown mode {self.name!r}; expected one of {MODE_NAMES}"
            )
        if self.plan_protocol not in ("v2_stream", "v3_complete"):
            raise ValueError("Unknown language plan protocol")
        if self.priority_vision and (
            not isfinite(self.paced_interval)
            or self.paced_interval <= 0
            or not isfinite(self.priority_watchdog_interval)
            or not 0 < self.priority_watchdog_interval <= 1.0
            or not isfinite(self.priority_min_interval)
            or not 0 < self.priority_min_interval <= min(0.250, self.paced_interval)
            or type(self.priority_roi_radius) is not int
            or not 1 <= self.priority_roi_radius <= 32
        ):
            raise ValueError("Invalid priority vision experiment bounds")


MODES: dict[str, Mode] = {
    "duplex_full": Mode(name="duplex_full", feedback_replan=True),
    "naive_parallel": Mode(
        name="naive_parallel",
        continuous=True,
        delta_gate=False,
        llm_pacing=False,
        streaming=True,
        use_fast_planner=False,
        lookahead=False,
        preempt=True,
        verify="learned",
    ),
    "serial_ondemand": Mode(
        name="serial_ondemand",
        continuous=False,
        delta_gate=False,
        llm_pacing=False,
        streaming=False,
        use_fast_planner=False,
        lookahead=False,
        preempt=True,
        verify="learned",
    ),
    "no_verify": Mode(
        name="no_verify",
        verify="none",
    ),
    "no_preempt": Mode(
        name="no_preempt",
        preempt=False,
    ),
}


_EXTRA_HARD_STOP_PATTERNS = (
    re.compile(
        r"^\s*(?:算了|停|停止|暂停|取消|等一下|等等)?[，,、\s]*"
        r"(?:别动|先别动|不要动|别操作|先别操作|停下|停手|住手|立刻停|马上停|立刻停止|马上停止|全部取消|停止操作)"
        r"[！!。.\s]*$"
    ),
)


class DuplexInterrupt(FastInterrupt):
    """Sub-millisecond hard-stop and preemption cue detector for real-time Chinese input."""

    @staticmethod
    def is_hard_stop(text: str) -> bool:
        s = text.strip()
        if FastInterrupt.is_hard_stop(s):
            return True
        return any(p.match(s) for p in _EXTRA_HARD_STOP_PATTERNS)

    @staticmethod
    def is_preempt_cue(text: str) -> bool:
        s = text.strip()
        return DuplexInterrupt.is_hard_stop(s) or FastInterrupt.is_preempt_cue(s)


def frame_delta_fast(
    prev_rgb: np.ndarray | None,
    curr_rgb: np.ndarray | None,
    threshold: float = 0.20,
    pixel_diff: int = 12,
    min_changed_values: int = 4,
) -> tuple[bool, float]:
    """Subsampled ``::4, ::4`` RGB pixel-delta gate on CPU.

    Checks both global mean L1 and count of locally changed subsampled channel values
    so even a single newly typed character or toggle flip invalidates the cache while
    genuinely static lossless ``mss`` frames hit the cache 100% of the time.
    """
    if prev_rgb is None or curr_rgb is None or prev_rgb.shape != curr_rgb.shape:
        return True, 255.0
    if prev_rgb is curr_rgb:
        return False, 0.0
    a = prev_rgb[::4, ::4]
    b = curr_rgb[::4, ::4]
    if cv2 is not None and a.dtype == np.uint8 and b.dtype == np.uint8:
        diff = cv2.absdiff(a, b)
    else:
        diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    mean_l1 = float(diff.mean())
    if mean_l1 >= threshold:
        return True, mean_l1
    if min_changed_values >= 0:
        hot = int(np.count_nonzero(diff >= pixel_diff))
        if hot > min_changed_values:
            return True, mean_l1
    # The sparse grid can miss a change entirely (e.g. a one-pixel control).
    # Only reuse the old spatial prediction when the full lossless frame is
    # identical, or when insignificant full-resolution noise is bounded.
    if np.array_equal(prev_rgb, curr_rgb):
        return False, mean_l1
    if cv2 is not None and prev_rgb.dtype == np.uint8 and curr_rgb.dtype == np.uint8:
        full_delta = cv2.absdiff(prev_rgb, curr_rgb)
    else:
        full_delta = np.abs(prev_rgb.astype(np.int16) - curr_rgb.astype(np.int16))
    if (
        min_changed_values >= 0
        and np.count_nonzero(full_delta >= pixel_diff) > min_changed_values
    ):
        return True, float(full_delta.mean())
    return False, mean_l1


@dataclass(frozen=True)
class PlanStep:
    """Canonical high-level execution step emitted into ``GoalBuffer``."""

    op: str  # "open", "click_target", "write_text", "hotkey", "drag_slider", "memorize", "recall"
    target: str = ""
    text: str = ""
    value: float | None = None
    save: bool = True


DUPLEX_SYSTEM = (
    "你是桌面操作规划器。按最终意图按顺序列出操作步骤，只输出步骤词，以竖线|分隔，不解释。"
    "可用步骤词："
    "打开应用：记事本、便签、计算器、设置、云盘、日历、邮件、终端、常用；"
    "文本操作：保存文本1、保存文本2、输入文本1、输入文本2、清空便签；"
    "计算与滑块：计算:<算式>（仅含0-9+-*=C，如计算:12+35=）、清零、滑块:<0到100整数>（如滑块:65）；"
    "设置开关：同步开关、提醒开关、加速开关。"
    "规则：重复操作必须重复写出；若目标控件所属窗口尚未打开，先写出对应应用（如计算或滑块先写计算器，开关先写设置）；"
    "用户中途改口、反悔、说不对/算了/改成时，丢弃前面作废部分，只保留最终确认的步骤；忽略被否定的动作；暂停或未知功能只输出 - 。"
    "示例："
    "先打开记事本写入保存文本1，再去邮件→记事本|保存文本1|邮件。"
    "先点设置，不对算了，改成打开计算器算 24 加 18→计算器|计算:24+18=。"
    "去计算器把滑块拉到 70%→计算器|滑块:70。"
    "不要打开日历，去设置开启云同步和极速模式→设置|同步开关|加速开关。"
    "打开便签只输入文本1不要保存→便签|输入文本1。"
    "打开常用应用→常用。"
)

_MEMORY_CUES = (
    "设为常用",
    "设成常用",
    "改成常用",
    "当成常用",
    "作为常用",
    "默认工具",
    "默认应用",
    "默认窗口",
    "默认入口",
    "默认设置",
    "默认项",
    "记住刚才",
    "记住这个",
    "记住当前",
    "把刚才",
    "记下来",
    "记好了",
    "保留之前",
    "保留旧",
    "保留原来",
    "不要替换常用",
    "别替换常用",
    "不要覆盖常用",
    "别覆盖常用",
    "不改常用",
    "覆盖旧",
    "替换旧",
    "更新常用",
    "更新我的常用",
    "以后设为常用",
    "设成默认",
    "更新之前的记忆",
    "常用项保持",
    "替换成新的常用",
    "当常用工具",
    "改常用工具",
)

_ACTION_VERB_RE = re.compile(
    r"打开|启动|进入|查看|回到|返回|前往|点击|切换到|切到|去看|去|计算|算一下|输入|记录|写下|写入|保存|拖动|拉到|调到|调节|开启|关闭|切换|清空"
)
_BACKREF_RE = re.compile(
    r"(?:刚才|刚刚|刚|之前|上次|已经|当前|眼前)(?:打开|启动|进入|查看|点击|选|用|去过)?(?:了|过)?的?"
    r"(?:工具|应用|窗口|程序|软件|那个|这个)?"
)
_DRAFT_ONLY_RE = re.compile(
    r"不要保存|不保存|别保存|暂不保存|不用保存|只写草稿|只输入|仅输入|先别发"
)
_QUOTE_VERB_RE = re.compile(
    r"(?:只输入|仅输入|只写草稿|只写|记录|写下|写入|保存便签|保存文本|保存|输入|填写|键入)?\s*「([^「」\r\n]*)」"
)


def is_memory_utterance(text: str) -> bool:
    s = text.strip()
    return s.startswith(MEMORIZE) or any(cue in s for cue in _MEMORY_CUES)


def extract_instruction(text: str) -> tuple[str, list[tuple[str, bool]]]:
    """Isolate ``「...」`` literal payloads from planner instructions.

    Prevents quoted payload text (e.g. ``记录「不要点设置」``) from leaking into intent
    planning while supporting multiple quotes across mid-sentence self-corrections.
    Returns ``(sanitized_command, [(literal_text, should_save), ...])``.
    """
    raw = text.strip()
    if raw.count("「") != raw.count("」"):
        raise ValueError("引号「」不匹配，请使用完整的「文本内容」")

    payloads: list[tuple[str, bool]] = []
    pos = 0
    pieces: list[str] = []
    for match in re.finditer(r"「([^「」\r\n]*)」", raw):
        start, end = match.span()
        content = match.group(1)
        if not content:
            raise ValueError("文本内容不能为空")
        if len(content) > 64:
            raise ValueError("文本内容超出长度上限（64 字）")

        before_seg = raw[pos:start]
        after_window = raw[end : min(len(raw), end + 16)]
        local_context = raw[max(0, start - 16) : min(len(raw), end + 16)]
        # Verify the quote is attached to a write/input/record verb, not e.g. 点击「邮件」
        verb_check = raw[max(0, start - 12) : start]
        if re.search(r"(?:点击|打开|切换到|进入)\s*$", verb_check):
            raise ValueError("「」仅用于输入或记录的文本字面量，请勿包裹目标窗口名")

        draft_only = bool(
            _DRAFT_ONLY_RE.search(local_context) or _DRAFT_ONLY_RE.search(after_window)
        )
        should_save = not draft_only
        payloads.append((content, should_save))
        idx = len(payloads)

        # Strip immediate write verb at tail of before_seg so placeholder reads cleanly.
        cleaned_before = re.sub(
            r"(?:只输入|仅输入|只写草稿|只写|记录|写下|写入|保存便签|保存文本|保存|输入|填写|键入)\s*$",
            "",
            before_seg,
        )
        token = f"写入保存文本{idx}" if should_save else f"只输入文本{idx}"
        pieces.append(cleaned_before + token)
        pos = end

    pieces.append(raw[pos:])
    sanitized = "".join(pieces).strip()
    return sanitized, payloads


def split_memory_instruction(text: str) -> tuple[str, str | None]:
    """Split an utterance into ``(planner_command, memory_request_or_None)``."""
    s = text.strip()
    if s.startswith(MEMORIZE):
        body = s[len(MEMORIZE) :].strip()
        if not body:
            raise ValueError("记忆指令不能为空")
        return "", body
    if not is_memory_utterance(s):
        return s, None

    cue_positions = [s.index(c) for c in _MEMORY_CUES if c in s]
    first = min(cue_positions)
    prefix = s[:first]
    stripped_prefix = _BACKREF_RE.sub("", prefix)
    if not _ACTION_VERB_RE.search(stripped_prefix):
        return "", s

    # Action followed by memory clause (e.g. "打开日历并设为常用").
    clauses = re.split(r"[，,。；;]|然后|并且|并|接着", prefix)
    while clauses and not _ACTION_VERB_RE.search(_BACKREF_RE.sub("", clauses[-1])):
        clauses.pop()
    if not clauses:
        return "", s
    return "，".join(c.strip() for c in clauses if c.strip()), s


_DIRECT_TARGET_ALIASES: dict[str, str] = {
    "清空便签": "notes_clear",
    "notes_clear": "notes_clear",
    "notes_save": "notes_save",
    "点击保存": "notes_save",
    "notepad_editor": "notepad_editor",
    "notes_input": "notes_input",
    "page_flip": "page_flip",
    "翻页": "page_flip",
    "清零": "calc_clear",
    "计算器清零": "calc_clear",
    "calc_clear": "calc_clear",
    "同步开关": "toggle_sync",
    "提醒开关": "toggle_notify",
    "通知开关": "toggle_notify",
    "加速开关": "toggle_turbo",
    **TOGGLE_SYNONYMS,
}
for _t in TARGETS:
    if _t.startswith(("calc_", "toggle_", "notes_", "notepad_", "modal_")):
        _DIRECT_TARGET_ALIASES[_t] = _t

_CHINESE_CALC_OPS = (
    ("乘以", "*"),
    ("乘", "*"),
    ("×", "*"),
    ("加上", "+"),
    ("加", "+"),
    ("减去", "-"),
    ("减", "-"),
    ("等于", "="),
)


def _expand_calc_expression(expr: str, auto_equals: bool = True) -> list[PlanStep]:
    s = expr.strip()
    for zh, sym in _CHINESE_CALC_OPS:
        s = s.replace(zh, sym)
    s = s.replace(" ", "")
    if not s:
        raise ValueError("empty calculator expression")
    steps: list[PlanStep] = []
    for ch in s:
        if ch not in CALC_SYMBOL_TO_TARGET:
            raise ValueError(f"Unsupported calculator symbol {ch!r} in {expr!r}")
        steps.append(PlanStep(op="click_target", target=CALC_SYMBOL_TO_TARGET[ch]))
    if (
        auto_equals
        and steps
        and steps[-1].target != "calc_eq"
        and any(st.target in ("calc_plus", "calc_minus", "calc_mul") for st in steps)
    ):
        steps.append(PlanStep(op="click_target", target="calc_eq"))
    return steps


def parse_clause(
    clause: str,
    payloads: list[tuple[str, bool]] | None = None,
) -> list[PlanStep]:
    """Parse a single ``|``-delimited planner clause into one or more ``PlanStep``s."""
    token = clause.strip()
    if not token or token == "-":
        return []

    # 1. Recall alias ("常用" / "常用应用" / "常用项" / "recall")
    if token in (RECALL, "常用项", "常用应用", "常用工具", "常用窗口", "recall"):
        return [PlanStep(op="recall", target=RECALL)]

    # 2. Memory write step ("@" / "记住" / "memorize")
    if token in (MEMORIZE, "记住", "设为常用", "memorize"):
        return [PlanStep(op="memorize", target=RECALL, text=token)]

    # 3. Application launch/focus (Chinese name, synonym, English code, or app_<code>)
    if token in APP_SYNONYMS:
        return [PlanStep(op="open", target=APP_SYNONYMS[token])]
    if token in APP_CODES:
        return [PlanStep(op="open", target=token)]
    if token.startswith("app_") and token[4:] in APP_CODES:
        return [PlanStep(op="open", target=token[4:])]
    for prefix in ("打开", "进入", "切换到", "前往", "查看"):
        if token.startswith(prefix):
            rest = token[len(prefix) :].strip()
            if rest in (RECALL, "常用项", "常用应用", "常用工具", "常用窗口"):
                return [PlanStep(op="recall", target=RECALL)]
            if rest in APP_SYNONYMS:
                return [PlanStep(op="open", target=APP_SYNONYMS[rest])]

    # 4. Text write / save reference ("保存文本1", "输入文本1", "写入保存", "只写草稿", "write:...")
    m_text = re.fullmatch(
        r"(保存文本|写入保存文本|写入保存|保存便签|记录文本|记录|输入文本|只输入文本|只写草稿)(\d*)",
        token,
    )
    if m_text:
        kind_word, idx_str = m_text.group(1), m_text.group(2)
        idx = (int(idx_str) - 1) if idx_str else 0
        if not payloads or idx < 0 or idx >= len(payloads):
            raise ValueError(
                f"Text clause {token!r} references missing literal payload"
            )
        lit_text, lit_save = payloads[idx]
        save_flag = lit_save and not kind_word.startswith(("输入", "只输入", "只写"))
        if kind_word.startswith(("保存", "写入保存", "记录")):
            save_flag = lit_save
        return [PlanStep(op="write_text", text=lit_text, save=save_flag)]

    for prefix, default_save in (
        ("save_text:", True),
        ("write_text:", True),
        ("type_text:", False),
        ("draft_text:", False),
    ):
        if token.startswith(prefix):
            lit = token[len(prefix) :]
            if not lit:
                raise ValueError(f"Empty text in {token!r}")
            return [PlanStep(op="write_text", text=lit, save=default_save)]

    # 5. Hotkey ("ctrl+s" / "保存快捷键")
    if token.lower() in ("ctrl+s", "保存快捷键", "hotkey:ctrl+s"):
        return [PlanStep(op="hotkey", target="notepad_editor", text="ctrl+s")]

    # 6. Slider drag ("滑块:65", "滑块:65%", "slider:65")
    m_slider = re.fullmatch(
        r"(?:滑块|拖动滑块|slider)\s*[:：=]?\s*(\d{1,3}(?:\.\d+)?)\s*%?",
        token,
        re.IGNORECASE,
    )
    if m_slider:
        pct = float(m_slider.group(1))
        if not (0.0 <= pct <= 100.0):
            raise ValueError(f"Slider percentage out of [0, 100]: {pct}")
        return [PlanStep(op="drag_slider", target="slider_knob", value=pct)]

    # 7. Calculator expression ("计算:12+35=", "算式:7*8=", "calc:12+35=")
    m_calc = re.fullmatch(
        r"(?:计算|算式|按键|calc)\s*[:：]\s*(.+)", token, re.IGNORECASE
    )
    if m_calc:
        return _expand_calc_expression(m_calc.group(1), auto_equals=True)

    # 8. Direct UI widget targets (toggles, calc keys, notes buttons)
    if token in _DIRECT_TARGET_ALIASES:
        return [PlanStep(op="click_target", target=_DIRECT_TARGET_ALIASES[token])]
    for toggle_prefix in ("开启", "关闭", "切换", "点击"):
        if token.startswith(toggle_prefix):
            rest = token[len(toggle_prefix) :].strip()
            if rest in _DIRECT_TARGET_ALIASES:
                return [
                    PlanStep(op="click_target", target=_DIRECT_TARGET_ALIASES[rest])
                ]

    raise ValueError(f"Unsupported plan clause: {clause!r}")


def parse_duplex_plan(
    raw: str,
    payloads: list[tuple[str, bool]] | None = None,
    max_clauses: int = 12,
) -> list[PlanStep]:
    """Parse a full or prefix ``|``-separated plan string into validated ``PlanStep``s."""
    s = raw.strip()
    if s == "-":
        return []
    if not s:
        raise ValueError("empty plan")
    parts = [p.strip() for p in s.split("|")]
    if any(not p for p in parts):
        raise ValueError(f"Malformed delimiter in plan: {raw!r}")
    if len(parts) > max_clauses:
        raise ValueError(f"Plan exceeds {max_clauses} clauses: {len(parts)}")
    if len(parts) == 1 and parts[0] == "-":
        return []
    steps: list[PlanStep] = []
    for part in parts:
        if part == "-":
            raise ValueError(f"Stop token '-' mixed with actions in {raw!r}")
        steps.extend(parse_clause(part, payloads=payloads))
    return steps


class GoalBuffer:
    """Async lookahead buffer streaming validated ``PlanStep`` items from language to action."""

    def __init__(self, version: int) -> None:
        self.version = version
        self._items: list[PlanStep] = []
        self._closed = False
        self._changed = asyncio.Event()

    @property
    def items(self) -> tuple[PlanStep, ...]:
        return tuple(self._items)

    @property
    def closed(self) -> bool:
        return self._closed

    def put(self, step: PlanStep) -> None:
        if not self._closed:
            self._items.append(step)
            self._changed.set()

    def extend(self, steps: list[PlanStep] | tuple[PlanStep, ...]) -> None:
        if not self._closed and steps:
            self._items.extend(steps)
            self._changed.set()

    def close(self) -> None:
        self._closed = True
        self._changed.set()

    def peek(self, index: int) -> PlanStep | None:
        """Non-blocking lookahead for step ``index`` while step ``index - 1`` verifies."""
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    async def get(
        self, index: int, cancel_check: Callable[[], bool] | None = None
    ) -> PlanStep | None:
        """Await step ``index``, returning ``None`` once closed and exhausted or cancelled."""
        while True:
            if cancel_check is not None and cancel_check():
                return None
            if index < len(self._items):
                return self._items[index]
            if self._closed:
                return None
            self._changed.clear()
            if index < len(self._items) or self._closed:
                continue
            await self._changed.wait()


@dataclass
class Observation:
    """Timestamped visual observation produced by ``DuplexEyes``."""

    frame: Frame
    view: ViewPrediction | Any
    start: float
    end: float
    cached: bool = False
    delta_l1: float = 0.0
    source_start: float | None = None
    source_seq: int | None = None
    generation: int = 0

    def __post_init__(self) -> None:
        if self.source_start is None:
            self.source_start = self.frame.start
        if self.source_seq is None:
            self.source_seq = self.frame.seq


class _PriorityFeedEOF(EOFError):
    """The passive priority waiter observed normal feed closure."""


class DuplexEyes:
    """Adaptive frame-delta gated & LLM-paced continuous vision producer."""

    priority_targets = frozenset(APP_TO_TARGET.values())

    def __init__(
        self,
        feed: Any,
        vision: Any,
        mode: Mode = MODES["duplex_full"],
        llm_active: threading.Event | None = None,
    ) -> None:
        self.feed = feed
        self._terminal_feed = feed if all(
            callable(getattr(feed, name, None))
            for name in ("watch_terminal", "unwatch_terminal")
        ) else None
        self.vision = vision
        self.mode = mode
        self.llm_active = llm_active if llm_active is not None else threading.Event()
        self.latest: Observation | None = None
        self.signal = asyncio.Event()
        self._wake_event = asyncio.Event()
        self.spans: deque[tuple[float, float]] = deque(maxlen=8192)
        self.cache_hits: int = 0
        self.gpu_calls: int = 0
        self.paced_waits: int = 0
        self.cached_timestamps: deque[float] = deque(maxlen=8192)
        self.total_observations: int = 0
        self.worker: asyncio.Task[None] | None = None
        self._feed_wait: asyncio.Future[Frame] | None = None
        self.seq: int = 0
        self.closing: bool = False
        self._last_encoded_rgb: np.ndarray | None = None
        self._last_view: Any = None
        self._last_gpu_end: float = 0.0
        self._source_start: float = -1.0
        self._source_seq: int = 0
        self._encoded_generation: int = -1
        self._fresh_generation: int = 0
        self._fresh_after: float = 0.0
        self._force_fresh: bool = False
        self._action_boost: bool = False
        self._priority_epoch = 0
        self._priority_target: str | None = None
        self.priority_roi_encodes = 0
        self.priority_watchdog_encodes = 0
        self.priority_feed_wakes = 0

    async def __aenter__(self) -> Self:
        if self.mode.continuous:
            if self._terminal_feed is not None:
                self._terminal_feed.watch_terminal(self.signal)
                self._terminal_feed.watch_terminal(self._wake_event)
            self.worker = asyncio.create_task(self.produce())
        return self

    async def __aexit__(self, *args: object) -> None:
        self.closing = True
        self._wake_event.set()
        self.signal.set()
        # Wake only an idle feed read. A running encoder must drain normally.
        if self._feed_wait is not None:
            self._feed_wait.cancel()
        if self.worker is not None:
            try:
                await drain_worker(self.worker)
            finally:
                if self._terminal_feed is not None:
                    self._terminal_feed.unwatch_terminal(self.signal)
                    self._terminal_feed.unwatch_terminal(self._wake_event)

    def set_llm_active(self, active: bool) -> None:
        """Toggle LLM decode state; clearing immediately wakes paced vision back to full FPS."""
        if active:
            self._action_boost = False
            self.llm_active.set()
        else:
            self.llm_active.clear()
            self._wake_event.set()

    def notify_action_dispatched(self) -> None:
        """Immediately wake vision out of LLM-pacing sleep as soon as an OS action fires."""
        self._action_boost = True
        # Invalidate in-flight captures/encodes at a monotonic causal boundary,
        # not just a boolean consumed by the next queued frame.
        self.request_fresh()

    def request_fresh(self, after: float | None = None) -> None:
        """A new generation requires an actual encode of a qualifying capture."""
        self._fresh_generation += 1
        self._fresh_after = max(
            self._fresh_after, now() if after is None else float(after)
        )
        self._force_fresh = True
        self._wake_event.set()

    async def _pace_if_llm_active(self) -> None:
        if not (
            self.mode.llm_pacing
            and self.llm_active.is_set()
            and not self._action_boost
            and not self._force_fresh
        ):
            return
        if self._last_gpu_end <= 0.0:
            return
        elapsed = now() - self._last_gpu_end
        remaining = self.mode.paced_interval - elapsed
        if remaining <= 0.0:
            return
        self.paced_waits += 1
        self._wake_event.clear()
        if (
            not self.llm_active.is_set()
            or self._action_boost
            or self._force_fresh
            or self.closing
        ):
            return
        try:
            await asyncio.wait_for(self._wake_event.wait(), timeout=remaining)
        except TimeoutError:
            pass

    def set_priority_target(self, epoch: int, target: str | None) -> None:
        """Read-only semantic demand from a committed navigation step; no coordinates."""
        if not self.mode.priority_vision:
            return
        if type(epoch) is not int or epoch < 1:
            raise ValueError("priority target requires a positive request epoch")
        if target is not None and target not in self.priority_targets:
            raise ValueError("priority target must be a registered app icon")
        if epoch < self._priority_epoch:
            return
        if epoch != self._priority_epoch or target != self._priority_target:
            self._priority_epoch, self._priority_target = epoch, target
            self._wake_event.set()

    def _check_passive_feed(self, *, require_latest: bool = False) -> None:
        """Fail closed on the owned latest-feed's existing fault/empty latch.

        MssArenaFeed stores a capture fault and clears latest. A simultaneous
        pace wake can cancel its passive waiter before that waiter raises.
        This check does not replace the capture guard or native dispatch gate.
        """
        if not self.mode.continuous:
            return
        # Studio Latest can also be used without a passive pacing wrapper.
        # Wrappers keep their existing public error/cause contract below.
        check_live = getattr(self.feed, "check_live", None)
        if callable(check_live):
            check_live()
        if getattr(self.feed, "continuous", False) is not True:
            return
        fault = getattr(self.feed, "_error", None)  # Existing MssArenaFeed latch.
        if fault is not None:
            cause = fault if isinstance(fault, BaseException) else None
            raise RuntimeError("Continuous passive feed fault") from cause
        if require_latest and getattr(self.feed, "latest", None) is None:
            raise RuntimeError("Continuous passive feed lost its latest frame")

    def _check_producer(self) -> None:
        """Continuous readers cannot use an old observation after producer failure/close."""
        if not self.mode.continuous:
            return
        if self.worker is not None and self.worker.done():
            self.worker.result()  # Preserve the original worker fault, including encoder EOF.
            self._check_passive_feed()
            raise EOFError("DuplexEyes producer stopped")
        if self.closing:
            self._check_passive_feed()
            raise EOFError("DuplexEyes closing")

    def _priority_reason(self, frame: Frame) -> str | None:
        """Local change at a model-predicted target, or an aged nonidentical frame.

        This only schedules an encoder pass. It never supplies an action position
        or relaxes a generation/causal freshness requirement.
        """
        if (
            not self.mode.priority_vision
            or not self.mode.continuous
            or self._last_encoded_rgb is None
            or self._last_view is None
            or self._encoded_generation != self._fresh_generation
            or self._source_start < self._fresh_after
        ):
            return None
        prev, rgb = self._last_encoded_rgb, frame.rgb
        if prev.shape != rgb.shape or rgb.ndim != 3:
            return "watchdog"
        if self._priority_target is not None:
            try:
                h, w = rgb.shape[:2]
                view = self._last_view
                # Follow the previous visual prediction's actual motor route.
                # Relay and Duplex can have different locator thresholds. A
                # scheduling-local duplicate threshold could pick the wrong ROI.
                allowed = (self._priority_target, "page_flip")
                locate = getattr(view, "locate", None)
                routed = callable(locate)
                if routed:
                    resolved, xy = locate(self._priority_target)
                    if resolved in ("page", ">"):
                        resolved = "page_flip"
                    elif resolved == "open":
                        resolved = self._priority_target
                    candidates = ((resolved, xy),) if resolved in allowed else ()
                else:
                    # Legacy visual mocks/adapters lacking a route cannot tell
                    # which candidate is actionable. Check both plausible ROIs
                    # only in this opt-in path, still subject to pacing bounds.
                    candidates = ((target, view.xy_of(target)) for target in allowed)
                for target, xy in candidates:
                    score = float(view.score_of(target))
                    if (
                        not isfinite(score)
                        or (not routed and score < 0.45)
                        or xy is None
                    ):
                        continue
                    x, y = map(float, xy)
                    if not (isfinite(x) and isfinite(y) and 0 <= x < w and 0 <= y < h):
                        continue
                    radius = self.mode.priority_roi_radius
                    roi = np.s_[
                        max(0, int(y) - radius) : min(h, int(y) + radius + 1),
                        max(0, int(x) - radius) : min(w, int(x) + radius + 1),
                    ]
                    if not np.array_equal(prev[roi], rgb[roi]):
                        return "target_roi"
            except (AttributeError, LookupError, TypeError, ValueError):
                pass  # Unknown/unqualified target: global gate and watchdog only.
        if (
            frame.start - self._source_start >= self.mode.priority_watchdog_interval
            and not np.array_equal(prev, rgb)
        ):
            return "watchdog"
        return None

    async def _pace_priority(self, frame: Frame) -> Frame:
        """Latest-only passive arrival race against normal and priority deadlines.

        The priority interval limits extra encodes while Qwen is active;
        accepted-action/causal force-fresh and LLM idle keep their existing
        bypass. Only continuously passive feeds may offer a second wait.
        No shortened feed timeout is passed because a real feed's own timeout
        can latch an ownership/capture fault.
        """
        if (
            not self.mode.llm_pacing
            or not self.llm_active.is_set()
            or self._action_boost
            or self._force_fresh
            or self._last_gpu_end <= 0
        ):
            return frame
        normal_deadline = self._last_gpu_end + self.mode.paced_interval
        priority_deadline = self._last_gpu_end + self.mode.priority_min_interval
        reason = self._priority_reason(frame)
        if now() >= (priority_deadline if reason is not None else normal_deadline):
            return frame
        if (
            getattr(self.feed, "continuous", False) is not True
            or not callable(getattr(self.feed, "get", None))
            or (self.worker is None and getattr(self.feed, "latest", None) is None)
        ):
            await self._pace_if_llm_active()
            return frame
        self.paced_waits += 1
        entry_seq = frame.seq
        while True:
            self._check_passive_feed(require_latest=self.worker is not None)
            newest = getattr(self.feed, "latest", None)
            if newest is not None and newest.seq > frame.seq:
                frame = newest
            if self.closing:
                raise _PriorityFeedEOF("DuplexEyes closing")
            if not self.llm_active.is_set() or self._action_boost or self._force_fresh:
                return frame
            reason = self._priority_reason(frame)
            stamp = now()
            deadline = priority_deadline if reason is not None else normal_deadline
            remaining = deadline - stamp
            if remaining <= 0:
                if (
                    reason is not None
                    and frame.seq > entry_seq
                    and stamp < normal_deadline
                ):
                    self.priority_feed_wakes += 1
                return frame
            self._wake_event.clear()
            # No await between state check and installing these two waiters.
            # Both are always drained; never queue extra inference/capture work.
            arrival = asyncio.create_task(self.feed.get(seq=frame.seq))
            wake = asyncio.create_task(self._wake_event.wait())
            try:
                await asyncio.wait(
                    (arrival, wake),
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                for task in (arrival, wake):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(arrival, wake, return_exceptions=True)
            if not arrival.cancelled():
                try:
                    arrived = arrival.result()  # Preserve real feed faults.
                    self._check_passive_feed(require_latest=self.worker is not None)
                except EOFError as exc:
                    raise _PriorityFeedEOF("Passive feed closed") from exc
                if arrived.seq <= frame.seq:
                    raise RuntimeError("continuous feed did not advance")
                frame = arrived

    async def encode(self, frame: Frame, allow_cache: bool = True) -> Observation:
        if self.mode.continuous and self.closing:
            raise _PriorityFeedEOF("DuplexEyes closing")
        t0 = now()
        self._check_passive_feed(require_latest=self.worker is not None)
        priority_reason = self._priority_reason(frame)
        use_cache = (
            allow_cache
            and priority_reason is None
            and self.mode.delta_gate
            and not self._force_fresh
            and self._last_view is not None
            and self._last_encoded_rgb is not None
            and self._encoded_generation == self._fresh_generation
            and self._source_start >= self._fresh_after
        )
        delta_l1 = 255.0
        if use_cache:
            changed, delta_l1 = frame_delta_fast(
                self._last_encoded_rgb,
                frame.rgb,
                threshold=self.mode.delta_threshold,
            )
            if not changed:
                self._check_passive_feed(require_latest=self.worker is not None)
                t1 = now()
                self.cache_hits += 1
                self.cached_timestamps.append(t1)
                self.total_observations += 1
                return Observation(
                    frame=frame,
                    view=self._last_view,
                    start=t0,
                    end=t1,
                    cached=True,
                    delta_l1=delta_l1,
                    source_start=self._source_start,
                    source_seq=self._source_seq,
                    generation=self._encoded_generation,
                )

        if self.mode.continuous:
            if self.mode.priority_vision:
                frame = await self._pace_priority(frame)
            else:
                await self._pace_if_llm_active()
            # A closing wake is not permission to start another Reader.
            # No await separates this check from preparing the encode below;
            # already-started work still drains through __aexit__.
            if self.closing:
                raise _PriorityFeedEOF("DuplexEyes closing")
            # Re-fetch newest frame if a fresher one arrived while paced!
            newest = getattr(self.feed, "latest", None)
            if newest is not None and newest.seq > frame.seq:
                frame = newest
                self.seq = frame.seq
            if self.mode.priority_vision:
                self.seq = max(self.seq, frame.seq)

        self._check_passive_feed(require_latest=self.worker is not None)
        priority_reason = self._priority_reason(frame)
        if priority_reason == "target_roi":
            self.priority_roi_encodes += 1
        elif priority_reason == "watchdog":
            self.priority_watchdog_encodes += 1
        gpu_start = now()
        encoded_generation = self._fresh_generation
        eligible = frame.start >= self._fresh_after
        self._action_boost = False
        view = await asyncio.to_thread(self.vision.see, frame.rgb)
        self._check_passive_feed(require_latest=self.worker is not None)
        gpu_end = now()
        self._last_gpu_end = gpu_end
        self._last_encoded_rgb = frame.rgb
        self._last_view = view
        self._source_start = frame.start
        self._source_seq = frame.seq
        self._encoded_generation = (
            encoded_generation if eligible else encoded_generation - 1
        )
        if (
            eligible
            and encoded_generation == self._fresh_generation
            and frame.start >= self._fresh_after
        ):
            self._force_fresh = False
        self.gpu_calls += 1
        self.total_observations += 1
        self.spans.append((gpu_start, gpu_end))
        return Observation(
            frame=frame,
            view=view,
            start=gpu_start,
            end=gpu_end,
            cached=False,
            delta_l1=delta_l1,
            source_start=frame.start,
            source_seq=frame.seq,
            generation=self._encoded_generation,
        )

    async def produce(self) -> None:
        try:
            while not self.closing:
                try:
                    self._feed_wait = asyncio.ensure_future(self.feed.get(seq=self.seq))
                    frame = await self._feed_wait
                except asyncio.CancelledError:
                    if self.closing and not asyncio.current_task().cancelling():
                        break
                    raise
                except EOFError:
                    break
                finally:
                    self._feed_wait = None
                if self.closing:
                    break
                self.seq = frame.seq
                try:
                    obs = await self.encode(frame, allow_cache=True)
                except _PriorityFeedEOF:
                    break
                if self.closing:
                    break
                self._check_passive_feed(require_latest=True)
                self.latest = obs
                self.signal.set()
        finally:
            self.signal.set()

    async def _acquire_ondemand(self) -> Frame:
        start = now()
        if hasattr(self.feed, "acquire") and callable(self.feed.acquire):
            res = self.feed.acquire()
            rgb_or_frame = await res if inspect.isawaitable(res) else res
            if isinstance(rgb_or_frame, Frame):
                self.seq = max(self.seq + 1, rgb_or_frame.seq)
                return rgb_or_frame
            self.seq += 1
            return Frame(self.seq, start, now(), rgb_or_frame)
        frame = await self.feed.get(after=start, seq=self.seq)
        self.seq = frame.seq
        return frame

    async def get(
        self,
        after: float,
        seq: int = 0,
        timeout: float = 5.0,
        require_fresh: bool = True,
    ) -> Observation:
        self._check_producer()
        # A newer screenshot timestamp does not make a cached prediction newer.
        # Force once if the actual encoder provenance predates this boundary.
        if require_fresh and self._source_start < after and self._fresh_after < after:
            self.request_fresh(after)

        def acceptable(obs: Observation | None) -> bool:
            return bool(
                obs is not None
                and obs.frame.start >= after
                and obs.frame.seq > seq
                and (
                    not require_fresh
                    or (
                        obs.source_start is not None
                        and obs.source_start >= after
                        and obs.generation == self._fresh_generation
                        and obs.source_start >= self._fresh_after
                    )
                )
            )

        if not self.mode.continuous:
            async with asyncio.timeout(timeout):
                while True:
                    frame = await self._acquire_ondemand()
                    if frame.start >= after and frame.seq > seq:
                        obs = await self.encode(frame, allow_cache=False)
                        if acceptable(obs):
                            return obs
                    await asyncio.sleep(0)
        async with asyncio.timeout(timeout):
            while True:
                self._check_producer()
                self._check_passive_feed(require_latest=self.seq > 0)
                obs = self.latest
                if acceptable(obs):
                    return obs
                if self.worker is not None and self.worker.done():
                    self.worker.result()
                    raise EOFError("DuplexEyes producer stopped")
                self.signal.clear()
                self._check_producer()
                self._check_passive_feed(require_latest=self.seq > 0)
                obs = self.latest
                if acceptable(obs):
                    return obs
                await self.signal.wait()


def _normalize_fast_prediction(
    pred: Any,
    payloads: list[tuple[str, bool]],
    threshold: float,
    original_text: str = "",
) -> tuple[bool, float, list[PlanStep], str]:
    """Adapt ``FastSpeculativePlanner.predict(...)`` return values into ``PlanStep``s."""
    from .fast_planner import PlanStep as _FastPlanStep

    if pred is None:
        return False, 0.0, [], ""

    accepted: bool | None = None
    conf: float = 0.0
    raw_or_steps: Any = None
    is_stop = False

    if isinstance(pred, dict):
        conf = float(pred.get("confidence", 0.0))
        accepted = pred.get("accepted", pred.get("confident"))
        is_stop = bool(pred.get("is_stop", False))
        raw_or_steps = pred.get(
            "steps", pred.get("plan", pred.get("raw", pred.get("targets")))
        )
    elif isinstance(pred, tuple):
        if len(pred) == 2:
            raw_or_steps, conf = pred[0], float(pred[1])
        elif len(pred) >= 3:
            raw_or_steps, conf, accepted = pred[0], float(pred[1]), bool(pred[2])
    else:
        conf = float(getattr(pred, "confidence", 0.0))
        accepted = getattr(pred, "accepted", getattr(pred, "confident", None))
        is_stop = bool(getattr(pred, "is_stop", False))
        for attr in ("steps", "plan", "raw", "targets"):
            val = getattr(pred, attr, None)
            if val is not None:
                raw_or_steps = val
                break

    if accepted is None:
        accepted = conf >= threshold
    else:
        accepted = bool(accepted) and (conf >= threshold)

    if not accepted:
        return False, conf, [], ""
    if is_stop:
        return True, conf, [], "-"

    steps: list[PlanStep] = []
    raw_repr = ""
    if isinstance(raw_or_steps, str):
        raw_repr = raw_or_steps.strip()
        steps = parse_duplex_plan(raw_repr, payloads=payloads)
    elif isinstance(raw_or_steps, (list, tuple)):
        parts_repr: list[str] = []
        for item in raw_or_steps:
            if isinstance(item, PlanStep):
                steps.append(item)
                parts_repr.append(f"{item.op}:{item.target or item.text}")
            elif isinstance(item, _FastPlanStep):
                # The trainable planner uses a semantic step schema; the
                # action consumer uses primitive target-based steps. Treat
                # this as an explicit conversion, never silently fall back.
                if item.op == "open_app" and item.app in APP_CODES:
                    steps.append(PlanStep(op="open", target=item.app))
                elif item.op == "recall":
                    steps.append(PlanStep(op="recall", target=RECALL))
                elif item.op == "calc_expr" and item.expr:
                    steps.extend(_expand_calc_expression(item.expr))
                elif (
                    item.op == "set_slider"
                    and item.percent is not None
                    and 0 <= item.percent <= 100
                ):
                    steps.append(
                        PlanStep(
                            op="drag_slider", target="slider_knob", value=item.percent
                        )
                    )
                elif item.op == "click_target" and item.target:
                    steps.append(PlanStep(op="click_target", target=item.target))
                elif item.op == "write_text" and item.text:
                    flags = {flag for literal, flag in payloads if literal == item.text}
                    if len(flags) != 1:
                        return False, conf, [], ""
                    steps.append(
                        PlanStep(
                            op="write_text",
                            target=item.target,
                            text=item.text,
                            save=flags.pop(),
                        )
                    )
                elif item.op in ("memorize", "keep_memory") and original_text:
                    steps.append(
                        PlanStep(op="memorize", target=RECALL, text=original_text)
                    )
                else:
                    return False, conf, [], ""
                parts_repr.append(item.token or item.op)
            elif isinstance(item, str):
                steps.extend(parse_clause(item, payloads=payloads))
                parts_repr.append(item)
            elif isinstance(item, dict):
                op = item.get("op", "open")
                target = item.get("target", "")
                text = item.get("text", "")
                val = item.get("value")
                save = bool(item.get("save", True))
                steps.append(
                    PlanStep(op=op, target=target, text=text, value=val, save=save)
                )
                parts_repr.append(f"{op}:{target or text}")
            else:
                return False, conf, [], ""
        raw_repr = "|".join(parts_repr)
    else:
        return False, conf, [], ""

    # If FastSpeculativePlanner returned app-only steps when the prompt had a trailing literal
    # payload (and fast planner didn't emit write_text itself), bind any explicit note attribute
    # or trailing single payload if fast_planner attached `.note` / `.payload`.
    extra_note = (
        pred.get("note", pred.get("payload"))
        if isinstance(pred, dict)
        else getattr(pred, "note", getattr(pred, "payload", None))
    )
    if extra_note and not any(st.op == "write_text" for st in steps):
        save_flag = payloads[-1][1] if payloads else True
        steps.append(PlanStep(op="write_text", text=str(extra_note), save=save_flag))

    # Safety check: if input prompt had literal payloads ("记录「...」") that were completely
    # dropped by fast_planner, abstain cleanly to Qwen3.5-4B rather than losing user data!
    if payloads and not any(st.op == "write_text" for st in steps):
        return False, conf, [], ""

    return True, conf, steps, raw_repr


def stream_qwen_plan(
    qwen: Any,
    command: str,
    payloads: list[tuple[str, bool]],
    streaming: bool,
    emit_step: Callable[[PlanStep], None],
    cancelled: Callable[[], bool],
    max_new_tokens: int = 64,
) -> tuple[str, int]:
    """Stream validated ``PlanStep`` prefixes from ``Qwen3.5-4B`` token-by-token.

    Defers ``write_text(save=True)`` commit steps until the full plan validates without
    truncation so a truncated/malformed suffix can never commit corrupt text to disk.
    """
    if hasattr(qwen, "tok") and hasattr(qwen.tok, "apply_chat_template"):
        prompt = qwen.tok.apply_chat_template(
            [
                {"role": "system", "content": DUPLEX_SYSTEM},
                {"role": "user", "content": command},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    else:
        prompt = command

    emitted_steps: list[PlanStep] = []

    def _publish(steps: list[PlanStep], final: bool) -> None:
        nonlocal emitted_steps
        if (
            len(steps) < len(emitted_steps)
            or steps[: len(emitted_steps)] != emitted_steps
        ):
            raise ValueError("Non-monotonic streamed plan prefix")
        # During streaming (final=False), hold back any write_text(save=True) step
        # until final=True confirms the entire plan was not truncated!
        safe_end = len(steps)
        if not final:
            for idx in range(len(emitted_steps), len(steps)):
                if steps[idx].op == "write_text" and steps[idx].save:
                    safe_end = idx
                    break
        for step in steps[len(emitted_steps) : safe_end]:
            if not cancelled():
                emit_step(step)
        emitted_steps = list(steps[:safe_end])

    def _on_prefix(raw_so_far: str) -> bool:
        if "|" in raw_so_far:
            completed_prefix = raw_so_far.rsplit("|", 1)[0].strip()
            if completed_prefix:
                parsed = parse_duplex_plan(completed_prefix, payloads=payloads)
                _publish(parsed, final=False)
        return False

    raw, n_tokens = qwen.generate_stream_json(
        prompt,
        max_new_tokens,
        _on_prefix if streaming else None,
        cancelled,
    )
    if not cancelled():
        if n_tokens >= max_new_tokens:
            raise ValueError("truncated plan")
        final_steps = parse_duplex_plan(raw, payloads=payloads)
        _publish(final_steps, final=True)
    return raw.strip(), int(n_tokens)


class LanguageStream:
    """Dual-speed speculative + streaming language producer."""

    def __init__(
        self,
        qwen: Any,
        fast_planner: Any = None,
        mode: Mode = MODES["duplex_full"],
        eyes: DuplexEyes | None = None,
    ) -> None:
        self.qwen = qwen
        self.fast_planner = fast_planner
        self.mode = mode
        self.eyes = eyes
        self._lock = asyncio.Lock()

    @staticmethod
    async def await_decode(req: Any, fn: Callable, *args: Any) -> Any:
        """Hold the model lock until the decode thread exits.

        Cancellation requests cooperative stop but does not release the shared
        Qwen lock or clear llm_active until the already-started thread exits.
        A non-cooperative worker remains busy rather than allowing overlap.
        """
        worker = asyncio.create_task(asyncio.to_thread(fn, *args))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            req.cancel.set()
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    # A repeated caller cancellation still cannot end a thread.
                    req.cancel.set()
                except Exception:  # noqa: BLE001 - caller cancellation takes precedence
                    break
            if worker.done() and not worker.cancelled():
                worker.exception()  # Retrieve any failure while cancellation wins.
            raise

    async def replan_navigation(
        self, req: Any, app: str, obs: Observation, reason: str
    ) -> str:
        from .feedback_replan import (
            feedback_from_observation,
            request_navigation_replan,
        )

        feedback = feedback_from_observation(req.version, app, obs)
        record = {
            "epoch": feedback.epoch,
            "seq": feedback.seq,
            "frame_start": feedback.frame_start,
            "reason": reason,
            "goal": app,
            "foreground": feedback.foreground,
            "allowed": list(feedback.allowed_routes()),
            "start": now(),
            "route": "STOP",
        }
        req.feedback.append(record)
        paced = False
        try:
            if req.cancel.is_set() or self.qwen is None:
                return "STOP"
            async with self._lock:
                if req.cancel.is_set():
                    return "STOP"
                if self.eyes is not None:
                    self.eyes.set_llm_active(True)
                    paced = True
                record["inference_start"] = now()
                try:
                    route, raw, tokens = await self.await_decode(
                        req,
                        request_navigation_replan,
                        self.qwen,
                        feedback,
                        req.cancel.is_set,
                    )
                finally:
                    record["inference_end"] = now()
                record.update(route=route, raw=raw, tokens=tokens)
                return route if not req.cancel.is_set() else "STOP"
        finally:
            if paced:
                self.eyes.set_llm_active(False)
            record["end"] = now()

    async def produce(self, req: Any, buffer: GoalBuffer) -> None:
        """Populate ``buffer`` asynchronously via hard-stop, memory gate, fast planner, or Qwen."""
        start = now()
        try:
            text = req.text.strip()
            if req.cancel.is_set():
                return

            # 1. Sub-millisecond hard-stop fast path.
            if DuplexInterrupt.is_hard_stop(text):
                req.planner_route = "hard_stop"
                req.raw = "-"
                req.language = (start, now())
                return

            # Optional V3 transaction: visual encoding remains concurrent,
            # but no physical action prefix leaves language before full commit.
            # Default V2 behavior unchanged.
            if self.mode.plan_protocol == "v3_complete":
                from .v3_language_route import decode_complete_v3

                if self.qwen is None:
                    raise ValueError("V3 plan route requires local Qwen")
                req.planner_route = "qwen_v3_complete"
                async with self._lock:
                    qwen_start = now()
                    if req.cancel.is_set():
                        return
                    if self.eyes is not None:
                        self.eyes.set_llm_active(True)
                    try:
                        result = await self.await_decode(
                            req, decode_complete_v3, self.qwen, text, req.cancel.is_set
                        )
                        req.raw = result.raw
                        req.tokens = result.tokens
                        if (
                            result.status == "ready"
                            and result.runtime_compatible
                            and not req.cancel.is_set()
                        ):
                            # A fully validated typed plan becomes visible at once.
                            steps = [
                                PlanStep(
                                    op=op,
                                    target=target,
                                    text=literal,
                                    value=value,
                                    save=True if save is None else save,
                                )
                                for op, target, literal, value, save in result.steps
                            ]
                            req.first_prefix = now()
                            buffer.extend(steps)
                        elif result.status == "ready" and not result.runtime_compatible:
                            req.error = "V3 semantic plan uses a currently unqualified runtime operation"
                        elif result.status == "invalid":
                            req.error = result.reason
                    finally:
                        if self.eyes is not None:
                            self.eyes.set_llm_active(False)
                        req.language = (qwen_start, now())
                return

            # 2. Extract literal payloads & separate trailing/standalone memory request.
            sanitized, payloads = extract_instruction(text)
            action_command, memory_text = split_memory_instruction(sanitized)

            if not action_command and memory_text is not None:
                req.planner_route = "memory_gate"
                req.raw = MEMORIZE
                req.first_prefix = now()
                buffer.put(PlanStep(op="memorize", target=RECALL, text=text))
                req.language = (start, now())
                return

            # 3. Speculative Fast Planner.
            threshold = float(
                getattr(
                    self.fast_planner,
                    "tau",
                    getattr(self.fast_planner, "threshold", self.mode.fast_threshold),
                )
            )
            if (
                self.mode.use_fast_planner
                and self.fast_planner is not None
                and threshold <= 1.0
            ):
                # Synchronous CPU inference must not block capture, the
                # motor writer, or preemption callbacks on the event loop.
                pred = await asyncio.to_thread(self.fast_planner.predict, text)
                if inspect.isawaitable(pred):
                    pred = await pred
                accepted, conf, fast_steps, fast_raw = _normalize_fast_prediction(
                    pred, payloads=payloads, threshold=threshold, original_text=text
                )
                req.fast_confidence = round(float(conf), 4)
                if accepted and not req.cancel.is_set():
                    req.planner_route = "fast_speculative"
                    req.raw = (
                        fast_raw
                        or "|".join(st.target or st.op for st in fast_steps)
                        or "-"
                    )
                    if memory_text is not None and not any(
                        st.op == "memorize" for st in fast_steps
                    ):
                        fast_steps.append(
                            PlanStep(op="memorize", target=RECALL, text=text)
                        )
                    if fast_steps:
                        req.first_prefix = now()
                        buffer.extend(fast_steps)
                    req.language = (start, now())
                    return

            # 4. Streaming Qwen3.5-4B fallback with LLM-active pacing signal.
            if self.qwen is None:
                raise ValueError(
                    "Qwen fallback required for low-confidence/novel command, but qwen is None"
                )

            loop = asyncio.get_running_loop()

            def _emit_from_thread(step: PlanStep) -> None:
                def _push() -> None:
                    if not req.cancel.is_set():
                        if not req.first_prefix:
                            req.first_prefix = now()
                        buffer.put(step)

                loop.call_soon_threadsafe(_push)

            async with self._lock:
                if req.cancel.is_set():
                    return
                req.planner_route = "qwen_stream"
                qwen_start = now()
                if self.eyes is not None:
                    self.eyes.set_llm_active(True)
                try:
                    raw, n_tok = await self.await_decode(
                        req,
                        stream_qwen_plan,
                        self.qwen,
                        action_command,
                        payloads,
                        self.mode.streaming,
                        _emit_from_thread,
                        req.cancel.is_set,
                    )
                    req.raw = raw
                    req.tokens = n_tok
                    if (
                        not req.cancel.is_set()
                        and memory_text is not None
                        and raw != "-"
                    ):
                        if not req.first_prefix:
                            req.first_prefix = now()
                        buffer.put(PlanStep(op="memorize", target=RECALL, text=text))
                finally:
                    if self.eyes is not None:
                        self.eyes.set_llm_active(False)
                    req.language = (qwen_start, now())
        except ValueError as exc:
            req.error = str(exc)
            if not req.language:
                req.language = (start, now())
        finally:
            buffer.close()


__all__ = [
    "DUPLEX_SYSTEM",
    "MODES",
    "DuplexEyes",
    "DuplexInterrupt",
    "GoalBuffer",
    "LanguageStream",
    "Mode",
    "Observation",
    "PlanStep",
    "extract_instruction",
    "frame_delta_fast",
    "is_memory_utterance",
    "parse_clause",
    "parse_duplex_plan",
    "split_memory_instruction",
    "stream_qwen_plan",
]
