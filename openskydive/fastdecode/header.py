"""Optional exact-length prefill and immutable system-prefix caches for Qwen3.5.

The fixed prefix is compiled from the existing system message before we receive
any requests. Never retain user content in the seed. Only batch one is supported.
"""

from functools import partial
from hashlib import sha256
from time import perf_counter

import torch
from torch import nn

from ..atlas.semantic import SYSTEM
from ..paired.evidence import require
from .graph import Forward, GraphDecoder

HEADER_ARMS = ("native", "graph", "aligned", "header")
SYSTEM_TOKENS = 128


def header_ids(tok):
    header = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n"
    return tok.encode(header, add_special_tokens=False)


class PrefixState:
    """Retain private copies of the static KV, recurrent and convolution tensors."""

    def __init__(self, cache):
        self.pairs = []
        self.flags = []
        for layer in cache.layers:
            if hasattr(layer, "conv_states"):
                require(
                    layer.has_previous_state == {0: True}, "unexpected linear cache"
                )
                self.flags.append(layer.has_previous_state)
                values = (
                    layer.conv_states[0],
                    layer.recurrent_states[0],
                    layer.cumulative_length_linear,
                )
            else:
                values = (layer.keys, layer.values, layer.cumulative_length)
            for value in values:
                self.pairs.append((value, value.clone()))

    def restore(self):
        # Python flags determine which tensor operations get captured. All
        # mutable tensor state is copied in the graph every time it replays.
        for fields in self.flags:
            fields[0] = True
        for work, seed in self.pairs:
            work.copy_(seed)

    def digest(self):
        """Run outside trials, after the private stream has drained."""
        h = sha256()
        for work, seed in self.pairs:
            require(work.data_ptr() != seed.data_ptr(), "mutable prefix alias")
            h.update(str((tuple(seed.shape), seed.dtype)).encode("ascii"))
            h.update(seed.reshape(-1).view(torch.uint8).cpu().numpy())
        return h.hexdigest()


class Routes(nn.Module):
    def __init__(self, standard):
        super().__init__()
        self.paths = {("graph", None): standard}
        self.key = ("graph", None)

    def forward(self, captured):
        return self.paths[self.key](captured)


class HeaderDecoder(GraphDecoder):
    """Build a small fixed set of shapes before any live decode or side stream."""

    modes = HEADER_ARMS[1:]

    @torch.inference_mode()
    def __init__(
        self,
        model,
        sizes,
        board,
        prefix_len=SYSTEM_TOKENS,
        routes=("aligned", "header"),
    ):
        super().__init__(model)
        self.header = header_ids(self.tok)
        self.prefix_len = prefix_len
        require(2 <= prefix_len <= len(self.header), "invalid immutable prefix")
        require(
            all(len(self.header) < n <= self.width for n in sizes),
            "invalid prompt size set",
        )
        require(
            set(routes) <= set(self.modes) - {"graph"}, "unsupported prefill routes"
        )
        self.prefill = Routes(self.prefill)
        self.startup.update(
            prefix_len=prefix_len, header_tokens=len(self.header), shapes=[]
        )
        with torch.cuda.stream(self.stream):
            start = perf_counter()
            self.prompt.zero_()
            self.prompt[0, :prefix_len].copy_(torch.tensor(self.header[:prefix_len]))
            self._run_segment(0, prefix_len)
            self.seed = PrefixState(self.cache)
            self.stream.synchronize()
            self.startup["seed_ms"] = round(1000 * (perf_counter() - start), 3)
            # No trial-specific input is used for warmup or capture.
            self.prompt[0, : len(self.header)].copy_(torch.tensor(self.header))
            for n in sorted(set(sizes)):
                for kind in routes:
                    board.check()
                    if torch.cuda.mem_get_info()[0] < 14336 * 2**20:
                        raise RuntimeError("insufficient headroom for another shape")
                    start = perf_counter()
                    left = prefix_len if kind == "header" else 0
                    phase = Forward(partial(self._run_segment, left, n))
                    phase(False)
                    self.stream.synchronize()
                    phase.capture(self.stream)
                    phase(True)
                    self.stream.synchronize()
                    self.prefill.paths[kind, n] = phase
                    self.startup["shapes"].append(
                        {
                            "route": kind,
                            "tokens": n,
                            "setup_ms": round(1000 * (perf_counter() - start), 3),
                            "allocated_mib": round(
                                torch.cuda.memory_allocated() / 2**20, 3
                            ),
                            "free_mib": int(torch.cuda.mem_get_info()[0] / 2**20),
                        }
                    )

    def _run_segment(self, left, n):
        if left:
            self.seed.restore()
        else:
            self.cache.reset()
        self.cursor.fill_(n)
        self.offset.zero_()
        pos = self.slots[left:n]
        full = self.slots[None, :] <= pos[:, None]
        mask = {"full_attention": full[None, None, :, :], "linear_attention": None}
        state = self.model._lm(
            input_ids=self.prompt[:, left:n],
            position_ids=pos[None, :],
            attention_mask=mask,
            cache=self.cache,
            use_cache=True,
        ).last_hidden_state
        logits = self.model._head(state[:, -1:])[0, 0]
        self.previous.copy_(logits.argmax().view(1, 1))
        return self.previous

    def stage(self, tokens):
        n = tokens.shape[1]
        if self.execution == "graph":
            self.prefill.key = ("graph", None)
            return super().stage(tokens)
        key = self.execution, n
        require(key in self.prefill.paths, "uncaptured input length")
        require(
            tokens[0, : len(self.header)].tolist() == self.header,
            "system header mismatch",
        )
        self.prefill.key = key
        self.prompt[:, :n].copy_(tokens)
