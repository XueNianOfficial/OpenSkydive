"""Original T1 text-only inference with read-only, position-specific observations."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import torch

from ..revision_memory.language_run import CONTEXT
from ..revision_memory.time_worker import LABELS, LETTERS, PROMPT_FORMAT, SYSTEM
from .cache import Prompt

LAYERS = (8, 16, 32)
HIDDEN = 2560
SHAPE = (len(LAYERS), 2, HIDDEN)
REWRITE = (
    "只有用户现在直接要求你执行的动作才选 A、B、C、D 或 E。讲述别人说过的话、举例、试读、询问含义或尚未定案都选 F。"
    "引号内外都可能给出要求。用户若明确让你照引语立刻办理，就按所引用的动作选择。若没有说明要你执行，即使动作本身十分明确，也选 F。"
)
REWRITE_SYSTEM = SYSTEM + "\n" + REWRITE
REWRITE_SHA = hashlib.sha256((REWRITE_SYSTEM + "\n" + PROMPT_FORMAT + "\n" + LETTERS).encode()).hexdigest()
RESERVED = ("<|", "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<tool_response>", "</tool_response>", "<tts_")


class UnsupportedText(ValueError):
    """Do not truncate a message that may reverse its own first clause."""


def encode(proc, text: str | None, rewrite=False) -> Prompt:
    if text is None:
        raise UnsupportedText("missing")
    if not isinstance(text, str) or not text.strip():
        raise UnsupportedText("blank")
    if any(mark in text for mark in RESERVED):
        raise UnsupportedText("reserved_token")
    messages = [
        {"role": "system", "content": REWRITE_SYSTEM if rewrite else SYSTEM},
        {"role": "user", "content": PROMPT_FORMAT.format(context=CONTEXT, text=text)},
    ]
    rendered = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False)
    # The chat formatter may strip trailing whitespace. Keep its rendering for T1.
    body = messages[1]["content"].rstrip()
    start = rendered.rfind(body)
    if start < 0:
        raise UnsupportedText("user_boundary")
    end = start + len(body)
    encoded = proc.tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = tuple(encoded.input_ids)
    if len(ids) > 1024:
        raise UnsupportedText("over_limit")
    # UTF-8 byte fallback can yield several tokens covering the last character.
    user_end = max((i for i, (a, b) in enumerate(encoded.offset_mapping) if a < end <= b), default=-1)
    if not 0 <= user_end < len(ids)-1:
        raise UnsupportedText("token_boundary")
    return Prompt(ids, user_end)


def read_positions(states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Keep [batch, user/prompt, width] without copying a sequence to the CPU."""
    return states.gather(1, positions[..., None].expand(-1, -1, states.shape[-1]))


def select_logits(logits: torch.Tensor, letters: torch.Tensor) -> torch.Tensor:
    # Token ids are under 2**24, exactly representable as FP32.
    return torch.cat((logits.argmax(-1, keepdim=True).float(),
                      logits.index_select(-1, letters).float()), dim=-1)


@dataclass(frozen=True)
class Observation:
    raw_id: int
    logits: tuple[float, ...]
    features: torch.Tensor

    @property
    def prediction(self) -> str:
        return LABELS[max(range(len(self.logits)), key=self.logits.__getitem__)]


def host_rows(packed: torch.Tensor, features: torch.Tensor) -> list[Observation]:
    values = packed.cpu()
    states = features.cpu()
    if not torch.isfinite(values).all() or not torch.isfinite(states).all():
        raise ArithmeticError("Nonfinite hidden state or candidate logits")
    # GPU outputs alias static buffers on replay. CPU test doubles need their own copies too.
    if features.device.type == "cpu":
        states = states.clone()
    return [Observation(int(values[i, 0]), tuple(values[i, 1:].tolist()), states[i])
            for i in range(len(values))]


def eager(net, prompts: list[Prompt]) -> list[Observation]:
    """One unmodified forward. Only fallback extraction permits a batch above one."""
    if not 1 <= len(prompts) <= 4:
        raise ValueError("Expected one request or a small extraction batch")
    root = net.model
    lm = root.model.language_model
    width = max(len(p.ids) for p in prompts)
    device = net.letters.device
    x = torch.tensor([p.ids + (0,)*(width-len(p.ids)) for p in prompts],
                     dtype=torch.long, device=device)
    idx = torch.tensor([p.positions for p in prompts], dtype=torch.long, device=device)
    mask = (torch.ones_like(x) if len(prompts) == 1 else
            (torch.arange(width, device=device)[None] <= idx[:, -1:]).long())
    reads = []

    def capture(module, args, output):
        reads.append(read_positions(output, idx))

    handles = []
    try:
        for module in (lm.layers[7], lm.layers[15], lm.norm):
            handles.append(module.register_forward_hook(capture))
        root.model.rope_deltas = None
        if len(prompts) == 1:
            output = root(input_ids=x, attention_mask=mask, return_dict=True,
                          use_cache=False, logits_to_keep=1)
            logits = output.logits[:, -1]
        else:
            # The wrapper's logits_to_keep applies the same offsets to every row.
            # Gather before the LM head to avoid [batch, width, vocabulary] allocation.
            root.model(input_ids=x, attention_mask=mask, return_dict=True, use_cache=False)
            logits = root.lm_head(reads[-1][:, -1])
    finally:
        for handle in handles:
            handle.remove()
    if len(reads) != 3:
        raise RuntimeError("Mismatch between requested and observed hidden layers")
    return host_rows(select_logits(logits, net.letters), torch.stack(reads, 1))
