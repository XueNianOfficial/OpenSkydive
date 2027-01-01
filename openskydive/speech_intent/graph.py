"""Single-request, full-depth inference with optional immutable prefix reuse."""

from __future__ import annotations

from time import perf_counter_ns

import torch

from .backbone import LAYERS, Observation, eager, host_rows, read_positions, select_logits
from .cache import FULL_WIDTH, PREFIX_WIDTH, SUFFIX_WIDTH, Prompt, TemplateCache, fallback_reason


def unroll(lm, ids: torch.Tensor, cache=None, offset=0, readout=None) -> torch.Tensor | None:
    """Only right padding is allowed, and no padded state is ever reused."""
    h = lm.embed_tokens(ids)
    pos = torch.arange(ids.shape[1], device=ids.device) + offset
    rot = lm.rotary_emb(h, pos.view(1, 1, -1).expand(3, 1, -1))
    attention = None
    if cache is not None:
        cache.positions = pos
        attention = (torch.arange(FULL_WIDTH, device=ids.device)[None] <= pos[:, None])[None, None]
    reads = []
    for depth, layer in enumerate(lm.layers, 1):
        h = layer(h, position_embeddings=rot, position_ids=pos[None],
                  attention_mask=attention if layer.block_type == "full_attention" else None,
                  cache=cache)
        if readout is not None and depth in LAYERS[:-1]:
            reads.append(read_positions(h, readout))
    if readout is None:
        return None
    reads.append(read_positions(lm.norm(h), readout))
    return torch.stack(reads, 1)


class Runner:
    """Own one shape and one static graph. Requests must be serialized."""

    def __init__(self, net, prefix: tuple[int, ...] = ()):
        self.net = net
        self.lm = net.model.model.language_model
        self.prefix = tuple(prefix)
        if len(self.lm.layers) != 32:
            raise ValueError("E requires all 32 Qwen layers")
        self.width = SUFFIX_WIDTH if self.prefix else FULL_WIDTH
        self.device = net.letters.device
        self.tokens = torch.zeros(1, self.width, device=self.device, dtype=torch.long)
        self.indices = torch.tensor([[self.width-2, self.width-1]], device=self.device, dtype=torch.long)
        self.template = None
        if self.prefix:
            self.template = TemplateCache(self.lm, self.prefix)
            self.template.prefill(lambda ids, buf: unroll(self.lm, ids, buf))
        self.graph = None

    def reset(self):
        if self.template is not None:
            self.template.reset()

    def stage(self):
        cache = self.template.live if self.template is not None else None
        states = unroll(self.lm, self.tokens, cache, len(self.prefix), self.indices)
        logits = self.net.model.lm_head(states[:, -1, -1])
        return select_logits(logits, self.net.letters), states

    def capture(self):
        if self.graph is not None:
            raise RuntimeError("Runner already captured")
        if self.device.type != "cuda":
            raise RuntimeError("CUDA graph capture requires a CUDA model")
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.reset()
                self.stage()
            self.reset()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = self.stage()
        self.graph, self.outputs = graph, output
        torch.cuda.synchronize(self.device)

    def run(self, prompt: Prompt) -> tuple[Observation, str | None]:
        reason = fallback_reason(prompt, self.prefix)
        if reason:
            return eager(self.net, [prompt])[0], reason
        self.reset()
        offset = len(self.prefix)
        ids = prompt.ids[offset:]
        self.tokens.copy_(torch.tensor([ids + (0,)*(self.width-len(ids))], dtype=torch.long))
        self.indices.copy_(torch.tensor([[i-offset for i in prompt.positions]], dtype=torch.long))
        if self.graph is None:
            if self.device.type == "cuda":
                raise RuntimeError("Uncaptured CUDA runner")
            packed, features = self.stage()
        else:
            self.graph.replay()
            packed, features = self.outputs
        return host_rows(packed, features)[0], None


def prepare(net, kind: str, example: Prompt):
    if kind not in ("graph", "prefix"):
        raise ValueError("Unsupported graph mode")
    start = perf_counter_ns()
    prefix = example.ids[:PREFIX_WIDTH] if kind == "prefix" else ()
    runner = Runner(net, prefix)
    torch.cuda.synchronize()
    built = perf_counter_ns()
    runner.capture()
    done = perf_counter_ns()
    sizes = runner.template.bytes_per_copy() if runner.template else {}
    return runner, dict(setup_ns=built-start, capture_ns=done-built, prefix_tokens=len(prefix),
                        static_bytes_per_copy=sizes, width=runner.width)
