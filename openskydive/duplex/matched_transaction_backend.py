"""Adapter for an already supplied Qwen object; does not import/load any model.

The EOS inference below is specific to the checked existing
atlas.semantic.Qwen._decode implementation with stop_fn=None. No generic
Hugging Face termination assumption is made.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from time import perf_counter

from .matched_transaction_shadow import Generation, InputError


@dataclass(frozen=True)
class DecodeTrace:
    prompt_sha256: str
    limit: int
    returned_tokens: int | None
    termination: str
    cancel_seen: bool
    checks: tuple[float, ...]
    first_argmax_ms: float | None
    elapsed_ms: float
    error_type: str | None


class ExistingTokenizerRenderer:
    """Shared exact rendering/counting, usable offline without model acquisition."""

    def __init__(self, tok):
        if not callable(getattr(tok, "apply_chat_template", None)) or not callable(tok):
            raise InputError("missing existing tokenizer interface")
        self.tok = tok

    def render(self, messages):
        return self.tok.apply_chat_template(messages, tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)

    def count(self, prompt):
        # This exactly matches the single unbatched source in Qwen._decode
        # before converting to its device tensor, with no special tokens added.
        encoded = self.tok(prompt, add_special_tokens=False)
        ids = encoded["input_ids"]
        if type(ids) is not list or any(type(i) is not int for i in ids):
            raise InputError("unexpected single-prompt tokenizer format")
        return len(ids)

class ExistingQwenBackend(ExistingTokenizerRenderer):
    """No Qwen acquisition; actual GPU use belongs to separately authorized caller."""

    def __init__(self, qwen):
        super().__init__(getattr(qwen, "tok", None))
        if not callable(getattr(qwen, "generate_stream_json", None)):
            raise InputError("missing existing Qwen transport interface")
        self.qwen = qwen
        self._traces = []

    @property
    def traces(self):
        return tuple(self._traces)

    def generate(self, prompt, limit, cancelled):
        start = perf_counter()
        checks, cancel_seen = [], False
        n, termination, error_type = None, "error", None
        raw = ""

        def check():
            nonlocal cancel_seen
            checks.append((perf_counter() - start) * 1000)
            if not cancel_seen:
                cancel_seen = cancelled()
            return cancel_seen

        try:
            # Qwen._decode invokes this once before tokenization and after
            # each host argmax, including the EOS argmax. No prefix callback.
            raw, n = self.qwen.generate_stream_json(prompt, limit, None, check)
            if type(raw) is not str or type(n) is not int or not 0 <= n <= limit:
                raise InputError("unexpected existing Qwen return")
            if cancel_seen or cancelled():
                cancel_seen = True
                termination = "cancelled"
            elif n == limit:
                termination = "length" if len(checks) == n + 1 else "other"
            elif len(checks) == n + 2:
                # Known implementation, no stop_fn and uncancelled short return:
                # exactly one extra check belongs to the EOS argmax.
                termination = "eos"
            else:
                termination = "other"
            return Generation(raw, n, termination)
        except Exception as exc:
            error_type = type(exc).__name__
            raise
        finally:
            self._traces.append(DecodeTrace(
                hashlib.sha256(prompt.encode("utf-8")).hexdigest(), limit,
                n if type(n) is int else None, termination, cancel_seen, tuple(checks),
                checks[1] if len(checks) >= 2 else None,
                (perf_counter() - start) * 1000, error_type,
            ))
