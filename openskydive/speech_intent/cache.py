"""Immutable template state for Qwen3.5, backed by the stage-five hybrid buffers."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..streaming.cache import Hybrid, LIMIT, TAIL


PREFIX_WIDTH = 192
FULL_WIDTH = 320
SUFFIX_WIDTH = FULL_WIDTH - PREFIX_WIDTH


@dataclass(frozen=True)
class Prompt:
    ids: tuple[int, ...]
    user_end: int

    @property
    def positions(self) -> tuple[int, int]:
        return self.user_end, len(self.ids)-1

    def __post_init__(self):
        if not 0 <= self.user_end < len(self.ids)-1:
            raise ValueError("Invalid prompt readout positions")


def fallback_reason(prompt: Prompt, prefix: tuple[int, ...]) -> str | None:
    if len(prompt.ids) > FULL_WIDTH:
        return "over_graph_width"
    if prefix:
        if prompt.ids[:len(prefix)] != prefix:
            return "different_tokens"
        if prompt.user_end < len(prefix):
            return "readout_inside_prefix"
    return None


class TemplateCache:
    """Only a real prompt prefix is snapshotted. Every query restores that copy."""

    def __init__(self, lm, prefix: tuple[int, ...]):
        if len(prefix) != PREFIX_WIDTH or LIMIT + TAIL != FULL_WIDTH:
            raise ValueError("Unsupported checkpoint width")
        self.tokens = tuple(prefix)
        self.live = Hybrid(lm)
        self._snapshot = None

    def prefill(self, forward) -> None:
        if self._snapshot is not None:
            raise RuntimeError("Cannot overwrite a template checkpoint")
        self.live.reset()
        ids = torch.tensor([self.tokens], device=self.live.conv.device, dtype=torch.long)
        forward(ids, self.live)
        self._snapshot = self.live.snapshot()

    def reset(self) -> None:
        if self._snapshot is None:
            raise RuntimeError("Missing template state")
        self.live.restore(self._snapshot)

    def bytes_per_copy(self) -> dict[str, int]:
        return {name: x.numel()*x.element_size()
                for name, x in zip(("conv", "rec", "kv"), self.live.buffers, strict=True)}
