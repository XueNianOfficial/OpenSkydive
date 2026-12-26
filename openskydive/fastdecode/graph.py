"""Bounded, single-request Qwen3.5 generation with two reusable CUDA graphs.

Only tensor operations are captured. Tokenization, cancellation checks and
prefix parsing stay on the host. No prompt, KV or recurrent state is reused
between requests; the prefill graph starts by resetting every cache layer.
"""

import threading
from time import perf_counter

import torch
from torch import nn

EXECUTIONS = ("native", "static", "step", "graph")


def masks(slots, offset, width, cursor=None):
    """Unpadded position IDs, causal valid keys, and an explicit linear mask.

    The physical KV write cursor includes the left padding. Position IDs
    exclude it. A decode token can attend to its own newly written key.
    """
    prefill = cursor is None
    query = slots[:width] if prefill else cursor.view(1)
    position_ids = (query - offset).clamp_min(0).unsqueeze(0)
    active = (slots >= offset)[None, :]
    allowed = (slots[None, :] <= query[:, None]) & active
    attention_mask = {
        "full_attention": allowed[None, None, :, :],
        "linear_attention": active[:, :width] if prefill else None,
    }
    return position_ids, attention_mask


def greedy(token, tokenizer, eos, limit, stop_fn, cancelled):
    """Atlas generation semantics including cancellation during a forward pass."""
    output = []
    for index in range(limit):
        if cancelled and cancelled():
            break
        value = token(index)
        if (cancelled and cancelled()) or value in eos:
            break
        output.append(value)
        if stop_fn is not None:
            text = tokenizer.decode(output, skip_special_tokens=True)
            if stop_fn(text):
                return text, len(output)
    return tokenizer.decode(output, skip_special_tokens=True), len(output)


class Forward(nn.Module):
    """One measurement boundary around either a graph replay or the same eager ops."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.graph = None
        self.result = None

    def capture(self, stream):
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.result = self.fn()

    def forward(self, captured):
        if captured:
            self.graph.replay()
            return self.result
        return self.fn()


class GraphDecoder:
    """Private state for one frozen, batch-one, text-only, greedy decoder."""

    modes = EXECUTIONS[1:]

    @torch.inference_mode()
    def __init__(self, model, width=192, max_new_tokens=32):
        from transformers import StaticCache

        vocab = model._head.out_features
        if width < 2 or max_new_tokens < 2 or not 0 <= model.tok.pad_token_id < vocab:
            raise ValueError("invalid graph dimensions or padding token")
        if model._lm.training or model._head.training:
            raise ValueError("a frozen evaluation model is required")
        if model._device().type != "cuda":
            raise ValueError("a CUDA language tower is required")
        self.model = model
        self.tok = model.tok
        self.lock = threading.Lock()
        self.width = width
        self.limit = max_new_tokens
        self.execution = "graph"
        self.ids = []
        self.cache = StaticCache(
            config=model._lm.config, max_cache_len=width + max_new_tokens
        )
        self.stream = torch.cuda.Stream(device=model._device())
        self.stream.wait_stream(torch.cuda.current_stream())
        self.startup = {}
        with torch.cuda.stream(self.stream):
            self.slots = torch.arange(width + max_new_tokens, device="cuda")
            self.prompt = torch.full(
                (1, width), self.tok.pad_token_id, device="cuda", dtype=torch.long
            )
            self.offset = self.slots.new_zeros(())
            self.cursor = self.slots.new_zeros(())
            self.previous = self.prompt.new_zeros((1, 1))
            self.prefill = Forward(self._prefill)
            self.step = Forward(self._step)
            start = perf_counter()
            for _ in range(3):
                self.prefill(False)
                self.step(False)
            self.stream.synchronize()
            self.startup["warm_ms"] = round(1000 * (perf_counter() - start), 3)
            for label, phase in (("prefill", self.prefill), ("step", self.step)):
                start = perf_counter()
                phase.capture(self.stream)
                phase(True)
                self.stream.synchronize()
                self.startup[label + "_capture_ms"] = round(
                    1000 * (perf_counter() - start), 3
                )

    def _forward(self, ids, cursor):
        pos, mask = masks(self.slots, self.offset, self.width, cursor)
        state = self.model._lm(
            input_ids=ids,
            position_ids=pos,
            attention_mask=mask,
            cache=self.cache,
            use_cache=True,
        ).last_hidden_state
        logits = self.model._head(state[:, -1:])[0, 0]
        self.previous.copy_(logits.argmax().view(1, 1))
        return self.previous

    def _prefill(self):
        self.cache.reset()
        self.cursor.fill_(self.width)
        return self._forward(self.prompt, None)

    def _step(self):
        token = self._forward(self.previous, self.cursor)
        self.cursor.add_(1)
        return token

    def _next(self, i):
        token = (
            self.prefill(self.execution not in ("step", "static"))
            if i == 0
            else self.step(self.execution != "static")
        )
        value = int(token[0, 0])
        self.ids.append(value)
        return value

    def stage(self, tokens):
        n = tokens.shape[1]
        self.prompt.fill_(self.tok.pad_token_id)
        self.prompt[:, -n:].copy_(tokens)
        self.offset.fill_(self.width - n)

    @torch.inference_mode()
    def generate_stream_json(
        self, prompt, max_new_tokens=32, stop_fn=None, cancel_check=None
    ):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("shared graph already in use")
        try:
            self.ids = []
            if max_new_tokens <= 0 or (cancel_check and cancel_check()):
                return "", 0
            if self.execution not in self.modes or max_new_tokens > self.limit:
                raise ValueError("invalid execution mode or token budget")
            tokens = self.tok(
                prompt, add_special_tokens=False, return_tensors="pt"
            ).input_ids
            n = tokens.shape[1]
            if not 1 <= n <= self.width or tokens.shape[0] != 1:
                raise ValueError(f"expected one prompt of 1 to {self.width} tokens")
            with torch.cuda.stream(self.stream):
                self.stage(tokens)
                return greedy(
                    self._next,
                    self.tok,
                    self.model._eos_ids,
                    max_new_tokens,
                    stop_fn,
                    cancel_check,
                )
        finally:
            self.lock.release()
