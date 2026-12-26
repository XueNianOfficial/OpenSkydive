"""A policy receives a full RGB frame, user messages and previous visual memory only."""

from dataclasses import dataclass
from time import perf_counter as now

import numpy as np
import torch
from torch.nn import functional as F

from . import CODES, HEIGHT, MEMORIZE, NAMES, RECALL, WIDTH
from .model import Archive, Pointer, Update
from .semantic import parse
from .train import NULL


class Unresolved(Exception):
    pass


OFFSETS = ((0, 0), (-16, -16), (0, -16), (-16, 0))


class Eye:
    def encode(self):
        # Shift the sampling grid, never use absolute UI regions.
        padded = F.pad(
            self.buffer.permute(0, 3, 1, 2), (0, 16, 0, 16), mode="replicate"
        ).permute(0, 2, 3, 1)
        return self.model.tokens(
            torch.cat(
                [padded[:, -dy : HEIGHT - dy, -dx : WIDTH - dx] for dx, dy in OFFSETS]
            )
        )

    @torch.inference_mode()
    def __init__(self, checkpoint="pointer.pt"):
        self.model = Pointer.load(checkpoint=checkpoint).to(
            memory_format=torch.channels_last
        )
        self.queries = self.model.queries().cpu()
        self.null_score = float(self.model.null_score)
        self.host = torch.empty((HEIGHT, WIDTH, 3), dtype=torch.uint8, pin_memory=True)
        self.buffer = torch.zeros(
            (1, HEIGHT, WIDTH, 3), dtype=torch.uint8, device="cuda"
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self.encode()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.result = self.encode()

    def see(self, frame):
        if frame.shape != (HEIGHT, WIDTH, 3):
            raise ValueError(frame.shape)
        np.copyto(self.host.numpy(), frame)
        self.buffer[0].copy_(self.host, non_blocking=True)
        self.graph.replay()
        return self.result.cpu()


@dataclass
class Proposal:
    epoch: int
    token: str
    navigate: bool
    xy: list
    visual: torch.Tensor
    trace: dict


class Agent:
    def __init__(self, eye, mode="learned"):
        self.eye = eye
        self.gate = Update.load()
        self.memory = Archive(mode)
        self.last = None
        self.epoch = 0
        self.pending = ""
        self.turns = 0

    def interrupt(self):
        self.epoch += 1
        self.pending = ""
        self.turns = 0
        return self.epoch

    def install(self, epoch, raw, alias="常用"):
        if self.epoch != epoch:
            return False
        self.pending = parse(raw)
        self.alias = alias
        return True

    @torch.inference_mode()
    def update(self, embedding, alias="常用"):
        if self.last is None:
            raise Unresolved("nothing observed")
        prob = float(self.gate(embedding).sigmoid())
        self.memory.write(alias, self.last, prob)
        return prob

    @torch.inference_mode()
    def propose(self, frame, teacher=None):
        start = now()
        epoch, pending = self.epoch, self.pending
        if not pending:
            raise Unresolved("no target")
        token = pending[0]
        queries = self.eye.queries
        if token == RECALL:
            stored = self.memory.read(self.alias)
            matching = 28 * queries[:-1] @ stored
            q = F.normalize(matching.softmax(-1) @ queries[:-1], dim=0)
        else:
            q = queries[CODES.index(token)]
        selected = now()
        if teacher is None:
            keys = self.eye.see(frame)
        else:
            z = teacher.images([frame.copy()])
            keys = self.eye.model.frozen_tokens(z).cpu()[0, None]
        seen = now()
        heat = 28 * (keys @ q)

        def evidence(scores):
            return float(scores.amax(-1).mean())

        null = float(getattr(self.eye, "null_score", NULL))
        confidence = evidence(heat)
        peak = keys.flatten(0, 1)[heat.argmax()]
        # A strong response to a different icon at the same patch is not
        # positive evidence. Look on the other page before committing.
        rival = 28 * (queries @ peak)
        travel = confidence < null or float(rival.max()) > float(heat.max()) + 0.1
        scores = 28 * (keys @ queries[-1]) if travel else heat
        if evidence(scores) < null or (
            travel and self.turns >= (2 if teacher is not None else 1)
        ):
            raise Unresolved("target not found after page search")
        view, top = divmod(int(scores.argmax()), scores.shape[-1])
        row, col = divmod(top, WIDTH // 32)
        dx, dy = OFFSETS[view]
        xy = [32 * col + 16 - dx, 32 * row + 16 - dy]
        if not 0 <= xy[0] < WIDTH or not 0 <= xy[1] < HEIGHT:
            raise Unresolved("invalid point")
        visual = keys[view, top].clone()
        trace = {
            "target": token,
            "next_page": travel,
            "point": xy,
            "attention": heat.tolist(),
            "view": view,
            "confidence": confidence,
            "nav_logits": scores.tolist() if travel else None,
            "visual_logits": (28 * (queries @ visual)).tolist(),
            "memory_logits": matching.tolist() if token == RECALL else None,
            "remaining": pending,
        }
        end = now()
        trace.update(
            ms=1000 * (end - start),
            stages={
                "query": 1000 * (selected - start),
                "vision": 1000 * (seen - selected),
                "attention": 1000 * (end - seen),
            },
        )
        return Proposal(epoch, token, travel, xy, visual, trace)

    def valid(self, proposal):
        return self.epoch == proposal.epoch and self.pending.startswith(proposal.token)

    def commit(self, proposal):
        if not self.valid(proposal):
            raise Unresolved("stale action")
        if proposal.navigate:
            self.turns += 1
        else:
            self.last = proposal.visual
            self.turns = 0
            self.pending = self.pending[1:]
        self.epoch += 1


def describe(code):
    def label(c):
        if c == RECALL:
            return "常用"
        if c == MEMORIZE:
            return "记住"
        return NAMES[CODES.index(c)]

    return " → ".join(label(c) for c in code)
