"""Three independent graph captures over a single suffix and prefix checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns

import torch

from ..speech_intent.backbone import Observation, eager, read_positions, select_logits
from ..speech_intent.cache import FULL_WIDTH, PREFIX_WIDTH, Prompt, fallback_reason
from ..speech_intent.graph import Runner
from ..speech_intent.probe_runtime import Service
from .heads import DEPTHS, exits, score


BOUNDARIES = (0, *DEPTHS, 32)


class EarlyReject(Exception):
    """A partial forward can only signal an unconditional refusal."""

    def __init__(self, depth):
        super().__init__("early_unsure")
        self.depth = depth


@dataclass
class Block:
    hidden: torch.Tensor | None
    readout: torch.Tensor
    logits: torch.Tensor | None


class Segmented(Runner):
    """Keep every intermediate graph output alive until the next replay."""

    def __init__(self, net, prefix, heads, cutoffs):
        if len(prefix) != PREFIX_WIDTH or set(heads) != set(DEPTHS) or set(cutoffs) != set(DEPTHS):
            raise ValueError("The registered depths and prefix are required")
        super().__init__(net, prefix)
        self.heads = heads
        self.cutoffs = cutoffs
        self.graphs = {}
        self.blocks = {}
        self.allow_exit = False
        self.scores = {}
        self.execution = []

    def stage_at(self, index: int):
        cache = self.template.live
        if index == 0:
            h = self.lm.embed_tokens(self.tokens)
            self.pos = torch.arange(self.width, device=self.device) + PREFIX_WIDTH
            self.rot = self.lm.rotary_emb(h, self.pos.view(1, 1, -1).expand(3, 1, -1))
            self.mask = (torch.arange(FULL_WIDTH, device=self.device)[None] <= self.pos[:, None])[None, None]
        else:
            # Continue from the preceding block, never replay its decoder layers.
            h = self.blocks[index-1].hidden
        cache.positions = self.pos
        for layer_number in range(BOUNDARIES[index], BOUNDARIES[index+1]):
            layer = self.lm.layers[layer_number]
            h = layer(h, position_embeddings=self.rot, position_ids=self.pos[None],
                      attention_mask=self.mask if layer.block_type == "full_attention" else None,
                      cache=cache)
        if index == 2:
            states = read_positions(self.lm.norm(h), self.indices)
            logits = self.net.model.lm_head(states[:, -1])
            return Block(None, states, select_logits(logits, self.net.letters))
        return Block(h, read_positions(h, self.indices), None)

    def capture(self):
        if self.device.type != "cuda" or self.graphs:
            raise RuntimeError("Capture each CUDA segment only once")
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.reset()
                for i in range(3):
                    self.blocks[i] = self.stage_at(i)
        stream.synchronize()
        self.blocks.clear()
        self.reset()
        torch.cuda.synchronize(self.device)
        for i in range(3):
            graph = torch.cuda.CUDAGraph()
            # No shared pool. Requests may stop after either of the first two blocks.
            with torch.cuda.graph(graph, stream=stream):
                block = self.stage_at(i)
            self.graphs[i], self.blocks[i] = graph, block
            graph.replay()
            torch.cuda.synchronize(self.device)
        self.reset()
        torch.cuda.synchronize(self.device)

    def discard(self, last_index: int):
        # No saved snapshot ever includes the right padding or a partial computation.
        self.reset()
        self.tokens.zero_()
        self.indices.zero_()
        for i in range(last_index+1):
            self.blocks[i].readout.zero_()
            self.blocks[i].hidden.zero_()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def run(self, prompt: Prompt):
        self.scores, self.execution = {}, []
        reason = fallback_reason(prompt, self.prefix)
        if reason:
            return eager(self.net, [prompt])[0], reason
        self.reset()
        ids = prompt.ids[PREFIX_WIDTH:]
        self.tokens.copy_(torch.tensor([ids + (0,)*(self.width-len(ids))], dtype=torch.long))
        self.indices.copy_(torch.tensor([[p-PREFIX_WIDTH for p in prompt.positions]], dtype=torch.long))
        reads = []
        for i, depth in enumerate(BOUNDARIES[1:]):
            if self.device.type == "cuda":
                self.graphs[i].replay()
                block = self.blocks[i]
            else:
                self.blocks[i] = block = self.stage_at(i)
            self.execution.append(depth)
            value = block.readout[0].cpu()
            if not torch.isfinite(value).all():
                raise ArithmeticError("Nonfinite early readout")
            reads.append(value)
            if depth in DEPTHS:
                self.scores[depth] = score(self.heads[depth], value)
                refuse = exits(self.scores[depth], self.cutoffs[depth])
                if self.allow_exit and refuse:
                    self.discard(i)
                    raise EarlyReject(depth)
        packed = self.blocks[2].logits[0].cpu()
        if not torch.isfinite(packed).all():
            raise ArithmeticError("Nonfinite candidate logits")
        return Observation(int(packed[0]), tuple(packed[1:].tolist()), torch.stack(reads)), None


def timed(service: Service, text: str, *, allow_exit=False) -> dict:
    """Measure receipt through the host decision, including actual early cleanup."""
    runner = service.runner
    segmented = isinstance(runner, Segmented)
    if allow_exit and not segmented:
        raise ValueError("A full graph cannot provide an early return")
    if segmented:
        runner.allow_exit = allow_exit
        runner.scores, runner.execution = {}, []
    start = perf_counter_ns()
    try:
        output = service.run(text)
        depth = 32 if not output["error"] else 0
        reason = output["error"] or output["fallback"] or "complete"
    except EarlyReject as rejected:
        if not allow_exit or rejected.depth not in DEPTHS:
            raise RuntimeError("Unregistered exit")
        depth, reason = rejected.depth, "early_unsure"
        output = dict(raw=None, raw_token_id=None, raw_token=None, logits=None,
                      final="unsure", multi="unsure", conf90=None, scores=None,
                      gates={"final": False, "multi": False}, error=None, fallback=None,
                      authorized={"final": False, "multi": False})
    elapsed = perf_counter_ns()-start
    return dict(decision=output["multi"], depth=depth, reason=reason, elapsed_ns=elapsed,
                readout_scores=runner.scores if segmented else {},
                blocks=runner.execution if segmented else [32], answer=output)
