"""Stage 15 FastSpeculativePlanner: neural speculative Chinese sequence planner with calibrated abstention."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter as now
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from ..atlas.actions import FastInterrupt
from . import (
    APP_TO_TARGET,
    CALC_SYMBOL_TO_TARGET,
    NAME_TO_APP,
    OUT,
    RECALL,
    ActionCommand,
    ViewPrediction,
)

# Canonical 18 semantic plan tokens shared identically between FastSpeculativePlanner and streaming Qwen3.5-4B.
EOS_TOKEN = "<EOS>"
STEP_TOKENS: tuple[str, ...] = (
    EOS_TOKEN,
    "记事本",
    "便签",
    "计算器",
    "设置",
    "云盘",
    "日历",
    "邮件",
    "终端",
    "常用",
    "写入",
    "计算",
    "滑块",
    "同步开关",
    "提醒开关",
    "加速开关",
    "记住常用",
    "保留常用",
    "停止",
)
STEP_TO_ID: dict[str, int] = {tok: i for i, tok in enumerate(STEP_TOKENS)}
ID_TO_STEP: dict[int, str] = {i: tok for i, tok in enumerate(STEP_TOKENS)}
NUM_STEP_CLASSES = len(STEP_TOKENS)  # 19
MAX_STEPS = 8

_TOKEN_TO_TOGGLE: dict[str, str] = {
    "同步开关": "toggle_sync",
    "提醒开关": "toggle_notify",
    "加速开关": "toggle_turbo",
}

DUPLEX_SYSTEM_PROMPT = (
    "你是桌面操作规划器。按照用户的最终真实意图，按执行顺序输出动作词，用竖线 | 分隔，不要输出任何解释。"
    "动作词严格从以下词表选择："
    "记事本、便签、计算器、设置、云盘、日历、邮件、终端、常用、"
    "写入、计算、滑块、同步开关、提醒开关、加速开关、记住常用、保留常用。"
    "规则："
    "1. 用户中途改口、反悔、说“算了/不对/改成/改为/换成”时，丢弃前面的旧步骤，只输出改口后确认的步骤。"
    "2. 忽略“不要/别点/跳过/不用”所否定的对象。"
    "3. 若要求输入或记录「文本」，在打开目标应用后输出 写入；若要求算式求值，输出 计算；若要求拖动滑块百分比，输出 滑块。"
    "4. 若要求将刚才或当前工具设为常用/覆盖旧常用，输出 记住常用；若要求不要覆盖/保留原常用项，只输出 保留常用。"
    "5. 遇到暂停、停止或词表外未知软件，只输出 - 。"
    "示例：先打开记事本，不对改成打开计算器并算 12+5= → 计算器|计算。"
    "不要点设置，先看日历再去便签记录「开会」 → 日历|便签|写入。"
)


@dataclass(frozen=True)
class PlanStep:
    """Single executable semantic step emitted identically by FastSpeculativePlanner or streaming Qwen3.5-4B."""

    op: str  # open_app | recall | write_text | calc_expr | set_slider | click_target | memorize | keep_memory
    target: str = ""
    app: str = ""
    text: str | None = None
    expr: str | None = None
    percent: float | None = None
    update_memory: bool | None = None
    token: str = ""


@dataclass
class PlanPrediction:
    """Calibrated speculative plan prediction with explicit confidence & abstention flag."""

    text: str
    steps: list[PlanStep]
    canonical: str
    confidence: float
    accepted: bool
    abstained: bool
    is_stop: bool = False
    is_preempt: bool = False
    threshold: float = 0.86
    latency_ms: float = 0.0
    extracted: dict[str, Any] = field(default_factory=dict)
    step_confidences: list[float] = field(default_factory=list)
    ood_score: float = 0.0
    representation: torch.Tensor | None = None


_CORNER_QUOTE_RE = re.compile(r"「([^「」\r\n]{1,64})」")
_ALT_QUOTE_RE = re.compile(
    r"(?:记录|输入|写下|写入|填写|键入|保存便签|内容为|写上)\s*[“\"']([^“”\"'\r\n]{1,64})[”\"']"
)
_CALC_EXPR_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\s*[+\-*×xX]\s*\d+)+)\s*=?")
_PCT_EXPLICIT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*[%％]")
_SLIDER_IMPLICIT_RE = re.compile(
    r"(?:滑块|滑动条|进度条|比例|数值)(?:拖到|调到|拉到|设为|设成|改为|移到|至|到)\s*(\d{1,3})(?![0-9.%％+\-*×])"
)


def extract_structured_args(text: str) -> tuple[str, dict[str, Any]]:
    """Isolate literal payloads, arithmetic expressions, and slider percentages before neural encoding."""
    raw = text.strip()
    texts: list[str] = []

    def _sub_corner(m: re.Match[str]) -> str:
        texts.append(m.group(1))
        return "「#」"

    masked = _CORNER_QUOTE_RE.sub(_sub_corner, raw)
    if not texts:

        def _sub_alt(m: re.Match[str]) -> str:
            texts.append(m.group(1))
            prefix = m.group(0)[: m.start(1) - m.start(0) - 1]
            return f"{prefix}「#」"

        masked = _ALT_QUOTE_RE.sub(_sub_alt, masked)

    # Check malformed unclosed corner quotes
    if ("「" in masked or "」" in masked) and "「#」" not in masked:
        raise ValueError("文字内容请使用成对书名号引号，例如：记录「会议纪要」")

    exprs: list[str] = []

    def _sub_expr(m: re.Match[str]) -> str:
        cleaned = re.sub(r"\s+", "", m.group(1))
        cleaned = cleaned.replace("×", "*").replace("x", "*").replace("X", "*")
        exprs.append(cleaned + "=")
        return " $E "

    masked = _CALC_EXPR_RE.sub(_sub_expr, masked)

    percents: list[float] = []

    def _sub_pct(m: re.Match[str]) -> str:
        val = max(0.0, min(100.0, float(m.group(1))))
        percents.append(val)
        return "$P%"

    masked = _PCT_EXPLICIT_RE.sub(_sub_pct, masked)
    if not percents:

        def _sub_slider_num(m: re.Match[str]) -> str:
            val = max(0.0, min(100.0, float(m.group(1))))
            percents.append(val)
            full = m.group(0)
            return full[: m.start(1) - m.start(0)] + "$P%"

        masked = _SLIDER_IMPLICIT_RE.sub(_sub_slider_num, masked)

    masked = re.sub(r"\s+", " ", masked).strip()
    extracted: dict[str, Any] = {
        "texts": texts,
        "text": texts[-1] if texts else None,
        "exprs": exprs,
        "expr": exprs[-1] if exprs else None,
        "percents": percents,
        "percent": percents[-1] if percents else None,
    }
    return masked, extracted


def parse_canonical_plan(
    raw: str, extracted: dict[str, Any] | None = None
) -> list[PlanStep]:
    """Parse `|`-separated canonical tokens into executable PlanStep objects with bound arguments."""
    extracted = extracted or {}
    s = raw.strip()
    if not s or s in ("-", "停止"):
        return []
    tokens = [part.strip() for part in s.split("|") if part.strip()]
    if len(tokens) > MAX_STEPS:
        raise ValueError(f"Plan exceeds max length {MAX_STEPS}: {raw!r}")

    steps: list[PlanStep] = []
    current_editor_app = ""
    text_list = list(extracted.get("texts") or [])
    expr_list = list(extracted.get("exprs") or [])
    pct_list = list(extracted.get("percents") or [])

    write_total = sum(1 for t in tokens if t == "写入")
    calc_total = sum(1 for t in tokens if t == "计算")
    slider_total = sum(1 for t in tokens if t == "滑块")
    write_seen = 0
    calc_seen = 0
    slider_seen = 0

    for tok in tokens:
        if tok in ("-", "停止"):
            continue
        if tok in NAME_TO_APP:
            app_code = NAME_TO_APP[tok]
            if app_code in ("notepad", "notes"):
                current_editor_app = app_code
            steps.append(
                PlanStep(
                    op="open_app",
                    target=APP_TO_TARGET[app_code],
                    app=app_code,
                    token=tok,
                )
            )
        elif tok == RECALL:
            steps.append(PlanStep(op="recall", target=RECALL, token=tok))
        elif tok == "写入":
            idx = len(text_list) - write_total + write_seen
            payload = (
                text_list[idx] if 0 <= idx < len(text_list) else extracted.get("text")
            )
            write_seen += 1
            if not payload:
                raise ValueError("写入 step requires literal text payload in 「...」")
            target = (
                "notepad_editor"
                if current_editor_app == "notepad"
                else ("notes_input" if current_editor_app == "notes" else "")
            )
            steps.append(
                PlanStep(
                    op="write_text",
                    target=target,
                    app=current_editor_app,
                    text=str(payload),
                    token=tok,
                )
            )
        elif tok == "计算":
            idx = len(expr_list) - calc_total + calc_seen
            expr = (
                expr_list[idx] if 0 <= idx < len(expr_list) else extracted.get("expr")
            )
            calc_seen += 1
            if not expr:
                raise ValueError("计算 step requires an arithmetic expression")
            steps.append(
                PlanStep(
                    op="calc_expr",
                    target="app_calc",
                    app="calc",
                    expr=str(expr),
                    token=tok,
                )
            )
        elif tok == "滑块":
            idx = len(pct_list) - slider_total + slider_seen
            pct = (
                pct_list[idx] if 0 <= idx < len(pct_list) else extracted.get("percent")
            )
            slider_seen += 1
            if pct is None:
                raise ValueError("滑块 step requires a target percentage")
            steps.append(
                PlanStep(
                    op="set_slider",
                    target="slider_knob",
                    percent=float(pct),
                    token=tok,
                )
            )
        elif tok in _TOKEN_TO_TOGGLE:
            steps.append(
                PlanStep(
                    op="click_target",
                    target=_TOKEN_TO_TOGGLE[tok],
                    app="settings",
                    token=tok,
                )
            )
        elif tok == "记住常用":
            steps.append(PlanStep(op="memorize", update_memory=True, token=tok))
        elif tok == "保留常用":
            steps.append(PlanStep(op="keep_memory", update_memory=False, token=tok))
        else:
            raise ValueError(f"Unsupported plan token: {tok!r}")
    return steps


def steps_to_canonical(steps: list[PlanStep]) -> str:
    if not steps:
        return "-"
    return "|".join(s.token for s in steps if s.token)


def expand_step_to_commands(
    step: PlanStep,
    view: ViewPrediction | None = None,
    active_app: str = "notepad",
) -> list[ActionCommand]:
    """Expand a high-level semantic PlanStep into atomic Win32Driver ActionCommands."""
    if step.op == "open_app":
        xy = view.xy_of(step.target) if view is not None else None
        return [ActionCommand(kind="click", target=step.target, xy=xy)]
    if step.op == "recall":
        xy = view.xy_of(RECALL) if view is not None else None
        return [ActionCommand(kind="click", target=RECALL, xy=xy)]
    if step.op == "click_target":
        xy = view.xy_of(step.target) if view is not None else None
        return [ActionCommand(kind="click", target=step.target, xy=xy)]
    if step.op == "write_text":
        editor_app = step.app or (
            view.foreground_app
            if (view is not None and view.foreground_app in ("notepad", "notes"))
            else active_app
        )
        if editor_app == "notes":
            in_xy = view.xy_of("notes_input") if view is not None else None
            sv_xy = view.xy_of("notes_save") if view is not None else None
            return [
                ActionCommand(
                    kind="type",
                    target="notes_input",
                    xy=in_xy,
                    text=step.text or "",
                ),
                ActionCommand(kind="click", target="notes_save", xy=sv_xy),
            ]
        ed_xy = view.xy_of("notepad_editor") if view is not None else None
        return [
            ActionCommand(
                kind="type",
                target="notepad_editor",
                xy=ed_xy,
                text=step.text or "",
            ),
            ActionCommand(
                kind="hotkey",
                target="notepad_editor",
                keys=("ctrl", "s"),
            ),
        ]
    if step.op == "calc_expr":
        expr = step.expr or ""
        cmds: list[ActionCommand] = []
        for ch in expr:
            tgt = CALC_SYMBOL_TO_TARGET.get(ch)
            if tgt is None:
                raise ValueError(f"Unsupported calculator character {ch!r} in {expr!r}")
            xy = view.xy_of(tgt) if view is not None else None
            cmds.append(ActionCommand(kind="click", target=tgt, xy=xy))
        return cmds
    if step.op == "set_slider":
        pct = 50.0 if step.percent is None else float(step.percent)
        if view is not None:
            start_xy, end_xy = view.slider_drag_endpoints(pct)
        else:
            start_xy, end_xy = None, None
        return [
            ActionCommand(
                kind="drag",
                target="slider_knob",
                xy=start_xy,
                end_xy=end_xy,
                meta={"percent": pct},
            )
        ]
    # `memorize` and `keep_memory` update internal visual memory rather than sending OS motor events.
    return []


def stream_qwen_plan(
    qwen: Any,
    text: str,
    send_step: Callable[[PlanStep], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    *,
    streaming: bool = True,
    max_new_tokens: int = 40,
) -> tuple[list[PlanStep], str, int]:
    """Stream the stable prefix and defer argument binding until the plan is complete."""
    if FastInterrupt.is_hard_stop(text):
        return [], "-", 0
    masked, extracted = extract_structured_args(text)
    prompt = qwen.tok.apply_chat_template(
        [
            {"role": "system", "content": DUPLEX_SYSTEM_PROMPT},
            {"role": "user", "content": masked},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    emitted: list[PlanStep] = []
    observed_tokens: list[str] = []
    cancelled = False

    def _cancelled() -> bool:
        nonlocal cancelled
        if not cancelled and cancel_check is not None:
            cancelled = cancel_check()
        return cancelled

    def _publish(raw_prefix: str, *, final: bool) -> list[PlanStep]:
        nonlocal observed_tokens
        # The generic parser discards empty and stop tokens. Reject these
        # inside an action sequence before releasing any deferred actions.
        if raw_prefix not in ("-", "停止") and any(
            part.strip() in ("", "-", "停止") for part in raw_prefix.split("|")
        ):
            raise ValueError(f"Invalid action sequence: {raw_prefix!r}")
        steps = parse_canonical_plan(raw_prefix, extracted)
        tokens = [s.token for s in steps]
        if final:
            # Never guess which value to discard or reuse if the decoded
            # actions do not account for the supplied arguments of a kind.
            for token, argument_list in (
                ("写入", "texts"),
                ("计算", "exprs"),
                ("滑块", "percents"),
            ):
                used = tokens.count(token)
                if used and used != len(extracted[argument_list]):
                    raise ValueError(f"Ambiguous argument count for {token}")
        if (
            tokens[: len(observed_tokens)] != observed_tokens
            or steps[: len(emitted)] != emitted
        ):
            raise ValueError(f"Non-monotonic streaming prefix: {raw_prefix!r}")
        observed_tokens = tokens
        if send_step is not None:
            for step in steps[len(emitted) :]:
                # Arguments bind from the end of their source lists. A later
                # action of the same kind can change an earlier binding.
                if not final and step.op in ("write_text", "calc_expr", "set_slider"):
                    break
                if _cancelled():
                    break
                send_step(step)
                emitted.append(step)
        return steps

    def _on_token(partial: str) -> bool:
        if "\n" in partial:
            return True
        if streaming and "|" in partial:
            completed = partial.rsplit("|", 1)[0].strip()
            if completed:
                _publish(completed, final=False)
                return cancelled
        return False

    raw, n_tok = qwen.generate_stream_json(
        prompt,
        max_new_tokens,
        _on_token,
        _cancelled if cancel_check is not None else None,
    )
    raw_clean = raw.splitlines()[0].strip() if raw.strip() else "-"
    if _cancelled():
        return [], raw_clean, n_tok
    if n_tok >= max_new_tokens and "\n" not in raw:
        raise ValueError("Truncated Qwen plan")
    final_steps = _publish(raw_clean, final=True)
    return ([] if _cancelled() else final_steps), raw_clean, n_tok


# Compact character vocabulary for neural encoder (special tokens: 0=<PAD>, 1=<UNK>, 2=<BOS>).
_BASE_CHARS = (
    " #$%+-*/=@|，,。！？!?.、；;：:「」“”\"'()（）0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    "先再然后接着随后最后并且并去到回看打开进入点击单击双击选择选中切换返回回到前往查看浏览启动运行聚焦关闭取消"
    "记事本文本编辑器文档便签备忘录笔记计算器算盘设置控制面板偏好选项云盘文件网盘资料库日历日程排期邮件邮箱收件箱终端命令行监控"
    "常用默认工具应用软件窗口入口项目设置项刚刚才刚刚之前上次已经当前现在眼前旧原原来以前先前新"
    "设设为设成改改成改为换换成当当成作作为存保存记住记下记好留保留维持继续覆盖替换更新删除作废清掉放弃忽略跳过"
    "不不要别勿未没算了等等等一下不对反悔撤回撤销停停止暂停中止住手立刻马上立即只仅直接顺便麻烦请帮我把将给在向往从至"
    "输入写入写下填写键入记录内容草稿文字算式求值等于加减乘滑块滑动条进度条比例数值拖拖动拉调调节移动百分比"
    "开关开启启用关闭禁用点一下按一下同步云同步提醒通知消息性能加速极速模式状态弹窗确认框"
    "的了着过吗呢吧啊呀就还又也再都全部所有只用需要想让我打算准备试试顺手随便第一第二第三步次个项条页翻页下一页"
)
DEFAULT_CHAR_LIST: tuple[str, ...] = tuple(dict.fromkeys(_BASE_CHARS))


class CharTokenizer:
    """Deterministic character tokenizer tracking in-domain coverage for OOD sensitivity."""

    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2

    def __init__(
        self,
        chars: tuple[str, ...] | list[str] = DEFAULT_CHAR_LIST,
        domain_ids: set[int] | None = None,
    ) -> None:
        unique = list(dict.fromkeys(chars))
        self.chars = tuple(unique)
        self.stoi = {ch: idx + 3 for idx, ch in enumerate(self.chars)}
        self.vocab_size = len(self.chars) + 3
        self.domain_ids = (
            set(domain_ids) if domain_ids is not None else set(self.stoi.values())
        )

    def encode(self, masked_text: str, max_len: int = 80) -> tuple[list[int], float]:
        s = masked_text[:max_len]
        if not s:
            return [self.BOS_ID], 1.0
        ids = [self.BOS_ID]
        known = 0
        total = 0
        for ch in s:
            tid = self.stoi.get(ch, self.UNK_ID)
            ids.append(tid)
            if not ch.isspace():
                total += 1
                if tid != self.UNK_ID and tid in self.domain_ids:
                    known += 1
        known_ratio = float(known / max(1, total))
        return ids, known_ratio

    def to_dict(self) -> dict[str, Any]:
        return {
            "chars": list(self.chars),
            "domain_ids": sorted(self.domain_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CharTokenizer:
        return cls(
            chars=data["chars"],
            domain_ids=set(data.get("domain_ids", [])),
        )


class FastSpeculativePlannerModel(nn.Module):
    """~0.68M-param Multi-Scale Dilated Conv1D + 2-Layer BiGRU + Cross-Attention Sequence Pointer & Calibration Net."""

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 96,
        conv_dim: int = 64,
        hidden_dim: int = 96,
        distill_dim: int = 192,
        num_prototypes: int = 48,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.enc_dim = hidden_dim * 2  # 192
        self.distill_dim = distill_dim
        self.num_prototypes = num_prototypes

        self.char_emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(96, emb_dim)
        self.conv_local = nn.Conv1d(emb_dim, conv_dim, kernel_size=3, padding=1)
        self.conv_dilated = nn.Conv1d(
            emb_dim, conv_dim, kernel_size=5, dilation=2, padding=4
        )
        self.conv_norm = nn.LayerNorm(conv_dim * 2)

        self.bigru = nn.GRU(
            conv_dim * 2,
            hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.1,
        )
        self.pool_score = nn.Linear(self.enc_dim, 1)

        # Autoregressive Cross-Attention GRU Sequence Decoder
        self.step_emb = nn.Embedding(
            NUM_STEP_CLASSES + 1, self.enc_dim
        )  # +1 for BOS step
        self.STEP_BOS = NUM_STEP_CLASSES
        self.dec_gru = nn.GRUCell(self.enc_dim, self.enc_dim)
        self.attn_q = nn.Linear(self.enc_dim, self.enc_dim, bias=False)
        self.attn_k = nn.Linear(self.enc_dim, self.enc_dim, bias=False)
        self.step_head = nn.Sequential(
            nn.Linear(self.enc_dim * 2, self.enc_dim),
            nn.LayerNorm(self.enc_dim),
            nn.GELU(),
            nn.Linear(self.enc_dim, NUM_STEP_CLASSES),
        )

        # Qwen3.5-4B top-192 PCA hidden-state distillation head
        self.distill_head = nn.Sequential(
            nn.Linear(self.enc_dim, self.enc_dim),
            nn.LayerNorm(self.enc_dim),
            nn.GELU(),
            nn.Linear(self.enc_dim, distill_dim),
        )

        # Calibration & OOD abstention head + post-hoc temperature + prototype manifold bank
        self.register_buffer("temperature", torch.tensor(1.0))
        self.register_buffer(
            "prototype_bank",
            F.normalize(torch.randn(num_prototypes, self.enc_dim), dim=-1),
        )
        self.register_buffer("proto_sim_floor", torch.tensor(0.55))
        self.accept_head = nn.Sequential(
            nn.Linear(self.enc_dim + 4, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

    def encode(
        self, token_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, seq_len = token_ids.shape
        mask = token_ids.ne(0)
        pos = (
            torch.arange(seq_len, device=token_ids.device)
            .clamp_max(95)
            .unsqueeze(0)
            .expand(b, -1)
        )
        x = self.char_emb(token_ids) + 0.25 * self.pos_emb(pos)
        xt = x.transpose(1, 2)
        c = torch.cat(
            [F.gelu(self.conv_local(xt)), F.gelu(self.conv_dilated(xt))], dim=1
        ).transpose(1, 2)
        c = self.conv_norm(c)
        h, _ = self.bigru(c)

        attn_logits = self.pool_score(h).squeeze(-1).masked_fill(~mask, -1e9)
        attn_w = attn_logits.softmax(dim=-1).unsqueeze(-1)
        sent_repr = (h * attn_w).sum(dim=1)
        return h, sent_repr, mask

    def forward_teacher_forced(
        self, token_ids: torch.Tensor, target_steps: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Teacher-forced training pass over (B, MAX_STEPS) target step IDs."""
        h, sent_repr, mask = self.encode(token_ids)
        b = token_ids.shape[0]
        keys = self.attn_k(h)
        scale = 1.0 / math.sqrt(self.enc_dim)

        dec_h = sent_repr
        prev = torch.full(
            (b,), self.STEP_BOS, dtype=torch.long, device=token_ids.device
        )
        logits_seq: list[torch.Tensor] = []

        for t in range(target_steps.shape[1]):
            dec_h = self.dec_gru(self.step_emb(prev), dec_h)
            q = self.attn_q(dec_h).unsqueeze(1)
            scores = (q @ keys.transpose(1, 2)).squeeze(1) * scale
            scores = scores.masked_fill(~mask, -1e9)
            ctx = (scores.softmax(dim=-1).unsqueeze(-1) * h).sum(dim=1)
            step_logits = self.step_head(torch.cat([dec_h, ctx], dim=-1))
            logits_seq.append(step_logits)
            prev = target_steps[:, t].clamp(0, NUM_STEP_CLASSES - 1)

        all_logits = torch.stack(logits_seq, dim=1)  # (B, T, 19)
        distill_pred = self.distill_head(sent_repr)
        return {
            "logits": all_logits,
            "sent_repr": sent_repr,
            "distill_pred": distill_pred,
        }

    def greedy_decode(
        self, token_ids: torch.Tensor, known_char_ratio: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Fast autoregressive greedy decode with temperature-calibrated confidence & OOD scoring."""
        h, sent_repr, mask = self.encode(token_ids)
        b = token_ids.shape[0]
        keys = self.attn_k(h)
        scale = 1.0 / math.sqrt(self.enc_dim)
        temp = self.temperature.clamp(0.2, 5.0)

        dec_h = sent_repr
        prev = torch.full(
            (b,), self.STEP_BOS, dtype=torch.long, device=token_ids.device
        )
        finished = torch.zeros(b, dtype=torch.bool, device=token_ids.device)

        preds: list[torch.Tensor] = []
        probs_list: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []

        for _ in range(MAX_STEPS):
            dec_h = self.dec_gru(self.step_emb(prev), dec_h)
            q = self.attn_q(dec_h).unsqueeze(1)
            scores = (q @ keys.transpose(1, 2)).squeeze(1) * scale
            scores = scores.masked_fill(~mask, -1e9)
            ctx = (scores.softmax(dim=-1).unsqueeze(-1) * h).sum(dim=1)
            logits = self.step_head(torch.cat([dec_h, ctx], dim=-1)) / temp
            probs = logits.softmax(dim=-1)
            ent = -(probs * probs.clamp_min(1e-9).log()).sum(dim=-1) / math.log(
                NUM_STEP_CLASSES
            )
            top_prob, top_id = probs.max(dim=-1)

            top_id = torch.where(finished, torch.zeros_like(top_id), top_id)
            top_prob = torch.where(finished, torch.ones_like(top_prob), top_prob)
            ent = torch.where(finished, torch.zeros_like(ent), ent)

            preds.append(top_id)
            probs_list.append(top_prob)
            entropies.append(ent)

            finished = finished | top_id.eq(0)
            prev = top_id
            if bool(finished.all()):
                break

        pred_mat = torch.stack(preds, dim=1)
        prob_mat = torch.stack(probs_list, dim=1)
        ent_mat = torch.stack(entropies, dim=1)

        min_step_prob = prob_mat.min(dim=1).values
        mean_entropy = ent_mat.mean(dim=1)

        norm_repr = F.normalize(sent_repr, dim=-1)
        norm_protos = F.normalize(self.prototype_bank, dim=-1)
        max_proto_sim = (norm_repr @ norm_protos.T).max(dim=-1).values

        gate_in = torch.cat(
            [
                sent_repr,
                min_step_prob.unsqueeze(-1),
                mean_entropy.unsqueeze(-1),
                max_proto_sim.unsqueeze(-1),
                known_char_ratio.unsqueeze(-1),
            ],
            dim=-1,
        )
        accept_prob = self.accept_head(gate_in).squeeze(-1).sigmoid()

        # Penalize representations far from in-distribution prototype manifold or low character familiarity
        floor = float(self.proto_sim_floor.item())
        manifold_weight = ((max_proto_sim - floor) / max(0.15, 1.0 - floor)).clamp(
            0.0, 1.0
        )
        manifold_factor = 0.35 + 0.65 * manifold_weight
        char_factor = (known_char_ratio / 0.85).clamp(0.0, 1.0) ** 2
        calibrated_conf = (
            min_step_prob * accept_prob * manifold_factor * char_factor
        ).clamp(0.0, 1.0)
        ood_score = (1.0 - manifold_weight * char_factor).clamp(0.0, 1.0)

        return {
            "pred_ids": pred_mat,
            "step_probs": prob_mat,
            "confidence": calibrated_conf,
            "min_step_prob": min_step_prob,
            "mean_entropy": mean_entropy,
            "gate_inputs": gate_in,
            "accept_prob": accept_prob,
            "max_proto_sim": max_proto_sim,
            "ood_score": ood_score,
            "sent_repr": sent_repr,
        }


class FastSpeculativePlanner:
    """calibrated neural speculative planner with automatic abstention to Qwen3.5-4B."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        device: str = "cpu",
        threshold: float | None = None,
        strict_load: bool = False,
    ) -> None:
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.tokenizer = CharTokenizer()
        self.model = FastSpeculativePlannerModel(self.tokenizer.vocab_size)
        self.threshold = 0.86 if threshold is None else float(threshold)
        self.loaded_checkpoint: str | None = None

        ckpt_path = (
            Path(checkpoint) if checkpoint is not None else (OUT / "fast_planner.pt")
        )
        if checkpoint is not None and not ckpt_path.is_file():
            raise FileNotFoundError(
                f"FastSpeculativePlanner checkpoint not found: {ckpt_path}"
            )
        if ckpt_path.is_file():
            self._load_weights(ckpt_path, override_threshold=threshold)
        elif strict_load:
            raise FileNotFoundError(
                f"FastSpeculativePlanner checkpoint not found: {ckpt_path}"
            )

        self.model.to(self.device).eval()

    @classmethod
    def load(
        cls,
        path: str | Path | None = None,
        device: str = "cpu",
        threshold: float | None = None,
    ) -> FastSpeculativePlanner:
        return cls(
            checkpoint=path,
            device=device,
            threshold=threshold,
            strict_load=True,
        )

    def _load_weights(
        self, path: Path, override_threshold: float | None = None
    ) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if "tokenizer" in ckpt:
            self.tokenizer = CharTokenizer.from_dict(ckpt["tokenizer"])
        cfg = ckpt.get("config", {})
        self.model = FastSpeculativePlannerModel(
            vocab_size=self.tokenizer.vocab_size,
            emb_dim=int(cfg.get("emb_dim", 96)),
            conv_dim=int(cfg.get("conv_dim", 64)),
            hidden_dim=int(cfg.get("hidden_dim", 96)),
            distill_dim=int(cfg.get("distill_dim", 192)),
            num_prototypes=int(cfg.get("num_prototypes", 48)),
        )
        self.model.load_state_dict(ckpt["model"])
        if override_threshold is None and "threshold" in ckpt:
            self.threshold = float(ckpt["threshold"])
        self.loaded_checkpoint = str(path)

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path is not None else (OUT / "fast_planner.pt")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tokenizer": self.tokenizer.to_dict(),
            "config": {
                "emb_dim": self.model.emb_dim,
                "conv_dim": 64,
                "hidden_dim": self.model.enc_dim // 2,
                "distill_dim": self.model.distill_dim,
                "num_prototypes": self.model.num_prototypes,
            },
            "threshold": float(self.threshold),
            "model": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
        }
        torch.save(payload, target)
        return target

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def predict(self, text: str, *, threshold: float | None = None) -> PlanPrediction:
        """Predict speculative plan; sets `accepted=False` (`abstained=True`) when confidence < tau."""
        t0 = now()
        tau = self.threshold if threshold is None else float(threshold)
        s = text.strip()
        is_preempt = FastInterrupt.is_preempt_cue(s)

        if FastInterrupt.is_hard_stop(s):
            return PlanPrediction(
                text=text,
                steps=[],
                canonical="-",
                confidence=1.0,
                accepted=True,
                abstained=False,
                is_stop=True,
                is_preempt=True,
                threshold=tau,
                latency_ms=round((now() - t0) * 1000.0, 3),
            )

        masked, extracted = extract_structured_args(s)
        token_ids_list, known_ratio = self.tokenizer.encode(masked)
        ids_t = torch.tensor([token_ids_list], dtype=torch.long, device=self.device)
        ratio_t = torch.tensor([known_ratio], dtype=torch.float32, device=self.device)

        decoded = self.model.greedy_decode(ids_t, ratio_t)
        pred_ids = decoded["pred_ids"][0].tolist()
        step_probs = decoded["step_probs"][0].tolist()
        conf = float(decoded["confidence"][0].item())
        ood = float(decoded["ood_score"][0].item())
        sent_repr = decoded["sent_repr"][0].detach().cpu()

        raw_tokens: list[str] = []
        chosen_probs: list[float] = []
        hit_eos = False
        for tid, pr in zip(pred_ids, step_probs):
            if tid == 0:
                hit_eos = True
                chosen_probs.append(round(float(pr), 4))
                break
            raw_tokens.append(ID_TO_STEP[tid])
            chosen_probs.append(round(float(pr), 4))

        canonical = "|".join(raw_tokens) if raw_tokens else "-"
        valid_structure = hit_eos and bool(raw_tokens)
        steps: list[PlanStep] = []
        if canonical == "停止":
            return PlanPrediction(
                text=text,
                steps=[],
                canonical="-",
                confidence=round(conf, 4),
                accepted=conf >= tau,
                abstained=conf < tau,
                is_stop=(conf >= tau),
                is_preempt=True,
                threshold=tau,
                latency_ms=round((now() - t0) * 1000.0, 3),
                extracted=extracted,
                step_confidences=chosen_probs,
                ood_score=round(ood, 4),
                representation=sent_repr,
            )

        if valid_structure:
            try:
                steps = parse_canonical_plan(canonical, extracted)
                # Verify all extracted arguments were actually bound (no orphan literals/expressions dropped!)
                if extracted.get("text") and not any(
                    st.op == "write_text" for st in steps
                ):
                    valid_structure = False
                if extracted.get("expr") and not any(
                    st.op == "calc_expr" for st in steps
                ):
                    valid_structure = False
                if extracted.get("percent") is not None and not any(
                    st.op == "set_slider" for st in steps
                ):
                    valid_structure = False
            except ValueError:
                valid_structure = False
                steps = []

        if not valid_structure:
            conf = min(conf, tau * 0.5)

        accepted = bool(valid_structure and conf >= tau)
        return PlanPrediction(
            text=text,
            steps=steps if accepted or valid_structure else [],
            canonical=canonical if valid_structure else "-",
            confidence=round(conf, 4),
            accepted=accepted,
            abstained=not accepted,
            is_stop=False,
            is_preempt=is_preempt,
            threshold=tau,
            latency_ms=round((now() - t0) * 1000.0, 3),
            extracted=extracted,
            step_confidences=chosen_probs,
            ood_score=round(ood, 4),
            representation=sent_repr,
        )


__all__ = [
    "DEFAULT_CHAR_LIST",
    "DUPLEX_SYSTEM_PROMPT",
    "EOS_TOKEN",
    "ID_TO_STEP",
    "MAX_STEPS",
    "NUM_STEP_CLASSES",
    "STEP_TOKENS",
    "STEP_TO_ID",
    "CharTokenizer",
    "FastSpeculativePlanner",
    "FastSpeculativePlannerModel",
    "PlanPrediction",
    "PlanStep",
    "expand_step_to_commands",
    "extract_structured_args",
    "parse_canonical_plan",
    "steps_to_canonical",
    "stream_qwen_plan",
]
