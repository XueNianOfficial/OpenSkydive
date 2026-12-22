"""One Qwen engine, one serialized CUDA stream, replaceable text hypotheses."""

import json
from dataclasses import dataclass
from threading import RLock
from time import perf_counter

import torch
from safetensors.torch import load_file
from torch import nn

from ..encode import Encoder
from .cache import BLOCK, LIMIT, PREFIX_TOKENS, TAIL, Hybrid, matching
from .data import HOLD, OUT, encode, suffix
from .heads import DEPTHS, Probe, readout


@dataclass
class Result:
    probs: torch.Tensor
    depth: int
    tokens: int
    reused: int
    blocks: int

    @property
    def label(self):
        if not torch.isfinite(self.probs).all() or self.probs.max() < 0.6:
            return HOLD
        return int(self.probs.argmax())


class Runner:
    """Fixed-size layer ranges. A host decision precedes each deeper replay."""

    def __init__(self, engine, width, cached):
        self.engine = engine
        self.width = width
        self.cache = engine.cache if cached else None
        self.ids = torch.zeros((1, width), dtype=torch.long, device="cuda")
        self.offset = torch.zeros((), dtype=torch.long, device="cuda")
        self.end = torch.zeros(1, dtype=torch.long, device="cuda") + width - 1
        self.graphs = []
        self.outputs = []

    def stage(self, i):
        lm = self.engine.lm
        if i == 0:
            h = lm.embed_tokens(self.ids)
            self.pos = torch.arange(self.width, device="cuda") + self.offset
            self.rot = lm.rotary_emb(h, self.pos.view(1, 1, -1).expand(3, 1, -1))
            self.mask = None
            if self.cache is not None:
                self.cache.positions = self.pos
                self.mask = (
                    torch.arange(LIMIT + TAIL, device="cuda")[None, :]
                    <= self.pos[:, None]
                )[None, None]
        else:
            h = self.h
        if self.cache is not None:
            self.cache.positions = self.pos
        depth = DEPTHS[i]
        for j in range(DEPTHS[i - 1] if i else 0, depth):
            layer = lm.layers[j]
            h = layer(
                h,
                position_embeddings=self.rot,
                position_ids=self.pos[None],
                attention_mask=self.mask
                if layer.block_type == "full_attention"
                else None,
                cache=self.cache,
            )
        self.h = h
        if depth == DEPTHS[-1]:
            h = lm.norm(h)
        x = readout(h, self.end, self.engine.tail)
        return self.engine.heads[str(depth)](x).softmax(-1)[0]

    def capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                for i in range(len(DEPTHS)):
                    self.stage(i)
        stream.synchronize()
        for i in range(len(DEPTHS)):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = self.stage(i)
            self.graphs.append(graph)
            self.outputs.append(output)
            graph.replay()
        torch.cuda.synchronize()

    def run(self, ids, offset, early, commit=False):
        if not (
            self.engine.tail + 6 < len(ids) <= self.width
            and offset + self.width <= LIMIT + TAIL
        ):
            raise ValueError("Token range outside captured shapes")
        self.ids.zero_()
        self.ids[0, : len(ids)].copy_(torch.tensor(ids, dtype=torch.long))
        self.end.fill_(len(ids) - 1)
        self.offset.fill_(offset)
        for i, d in enumerate(DEPTHS):
            if self.graphs:
                self.graphs[i].replay()
                output = self.outputs[i]
            else:
                output = self.stage(i)
            if not commit and (early or d == 32):
                p = output.cpu()
                if d == 32 or float(p.max()) >= self.engine.thresholds[d]:
                    return p, d
        return None


class Engine:
    """One request at a time. Per-utterance checkpoints live on Session."""

    @torch.no_grad()
    def __init__(self, encoder=None):
        self.lock = RLock()
        enc = Encoder() if encoder is None else encoder
        self.lm, self.tok = enc.model.language_model, enc.proc.tokenizer
        self.tail = suffix(self.tok)
        self.heads = nn.ModuleDict({str(d): Probe() for d in DEPTHS})
        self.heads.load_state_dict(load_file(OUT / "heads.safetensors"))
        self.heads.cuda().eval()
        stats = json.loads((OUT / "training.json").read_text())
        self.thresholds = {d: stats[str(d)]["threshold"] for d in DEPTHS}
        self.cache = Hybrid(self.lm)
        self.runners = {}
        self.cold = {}
        ids = encode(self.tok, "去主站")[:PREFIX_TOKENS]
        self.cache.reset()
        Runner(self, len(ids), True).run(ids, 0, False, commit=True)
        self.prefix = (ids, self.cache.snapshot())

    def runner(self, width, cached):
        key = (width, cached)
        if key not in self.runners:
            # Capture touches all static state buffers. Preserve the live prefix.
            start = perf_counter()
            saved = self.cache.snapshot() if cached else None
            r = Runner(self, width, cached)
            r.capture()
            if cached:
                self.cache.restore(saved)
            self.runners[key] = r
            self.cold[str(key)] = (perf_counter() - start) * 1000
        return self.runners[key]

    @torch.no_grad()
    def warm(self, widths=(64, 128, 192, 256)):
        with self.lock:
            for width in widths:
                self.runner(width, False)
            self.runner(BLOCK, True)
            self.runner(TAIL, True)
            torch.cuda.synchronize()

    @torch.no_grad()
    def eager(self, ids):
        x = torch.tensor([ids], device="cuda")
        h = self.lm(input_ids=x, use_cache=False).last_hidden_state
        features = readout(h, torch.tensor([len(ids) - 1], device="cuda"), self.tail)
        return self.heads["32"](features).softmax(-1)[0].cpu(), 32


class Session:
    """Append or replace text. Never reuse a padded tail or a shallow-layer state."""

    def __init__(self, engine, mode="stream"):
        if mode not in {"eager", "graph", "exit", "reuse", "stream"}:
            raise ValueError(mode)
        self.engine, self.mode = engine, mode
        self.reset()

    def reset(self):
        self.history = {PREFIX_TOKENS: self.engine.prefix}
        self.text = ""

    def append(self, fragment):
        with self.engine.lock:
            return self.replace(self.text + fragment)

    @torch.no_grad()
    def replace(self, text):
        e = self.engine
        with e.lock:
            ids = encode(e.tok, text)
            n = len(ids)
            if n > LIMIT or not text.strip() or "<|" in text:
                raise ValueError("Unsupported or empty command")
            early = self.mode in ("stream", "exit")
            start = blocks = 0
            if self.mode == "eager":
                probs, d = e.eager(ids)
            elif self.mode in ("graph", "exit"):
                probs, d = e.runner(64 * ((n + 63) // 64), False).run(ids, 0, early)
            else:
                start = matching(ids, self.history)
                if not start:
                    raise ValueError("Template prefix changed")
                # If an edit cuts into the readout window, roll back a block.
                while n - start <= e.tail + 6 and start > PREFIX_TOKENS:
                    start -= BLOCK
                self.history = {k: v for k, v in self.history.items() if k <= start}
                e.cache.restore(self.history[start][1])
                offset = start
                while n - offset > TAIL:
                    e.runner(BLOCK, True).run(
                        ids[offset : offset + BLOCK], offset, False, commit=True
                    )
                    offset += BLOCK
                    blocks += 1
                    self.history[offset] = (ids[:offset], e.cache.snapshot())
                probs, d = e.runner(TAIL, True).run(ids[offset:], offset, early)
            self.text = text
            return Result(probs, d, n, start, blocks)
