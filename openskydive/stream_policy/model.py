"""Causal dual-rate policy. This module never imports the environment or a teacher."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


VARIANTS = ("hybrid", "gru", "transformer", "no_clock", "no_event_memory")
WIDTH, WORD, VISION = 96, 48, 32
HEADS, READS, WINDOW = 4, 4, 48
LENGTH = 48


@lru_cache(maxsize=2048)
def _encode(text: str):
    if len(text) > LENGTH:
        raise ValueError("utterance exceeds model limit")
    return [ord(c) + 1 for c in text] + [0] * (LENGTH - len(text))


def encode_text(batch, device="cpu"):
    """Encode received utterances by Unicode code point, without a command dictionary."""
    return torch.as_tensor(np.asarray([[_encode(t) for t in row] for row in batch],
                                      dtype=np.int32), device=device)


@dataclass
class State:
    command: Tensor                    # learned event state, unchanged on empty packets
    fast: Tensor | None                # frame recurrence
    stamp: Tensor                      # cumulative clock and event count
    cache: tuple[tuple, ...]           # attention K/V, stamps


class EventMemory(nn.Module):
    """Character embeddings followed by order-sensitive pooling and conditional writes."""
    def __init__(self):
        super().__init__()
        self.lo = nn.Embedding(256, 24)
        self.hi = nn.Embedding(4353, 24)
        self.merge = nn.Linear(96, WORD)
        self.pool = nn.Linear(WORD, 3)
        self.write = nn.Sequential(nn.Linear(3 * WORD, 2 * WORD), nn.LayerNorm(2 * WORD))

    def forward(self, text, old, overwrite=False):
        active = text.ne(0)
        update = active.any(-1)
        shape = text.shape[:2]
        x = torch.cat([self.lo(text % 256), self.hi(text // 256)], -1)
        x = x * active[..., None]
        bigrams = torch.cat([x, F.pad(x[:, :, :-1], (0, 0, 1, 0))], dim=-1)
        x = F.silu(self.merge(bigrams))
        att = self.pool(x).float().masked_fill(~active[..., None], -1e4).softmax(-2)
        content = (att.transpose(-1, -2) @ x).reshape(*shape, -1)
        write, gate = self.write(content).float().chunk(2, -1)
        # Values are updated only at actual instruction arrivals. Forget weights for
        # each past write are products of later gates, never of future-frame gates.
        log_retain = F.logsigmoid(gate) if not overwrite else gate.new_full(gate.shape, -80.)
        log_retain = log_retain * update.unsqueeze(-1)
        add = (1 - log_retain.exp()) * write
        if shape[1] == 1:
            return old[:, None] * log_retain.exp() + add, update
        prefix = log_retain.cumsum(1)
        log_weights = (prefix.unsqueeze(2) - prefix.unsqueeze(1)).clamp_max(0)
        tri = torch.ones((shape[1], shape[1]), device=text.device, dtype=torch.bool).tril()
        weights = log_weights.exp() * tri[None, :, :, None]
        state = (weights * add.unsqueeze(1)).sum(2) + prefix.exp() * old[:, None]
        return state, update


class VisualRead(nn.Module):
    """Learn spatial distributions and their overlaps from all RGB cells."""
    def __init__(self):
        super().__init__()
        self.patch = nn.Sequential(nn.Linear(192, 48), nn.LayerNorm(48), nn.SiLU(),
                                   nn.Linear(48, VISION), nn.LayerNorm(VISION), nn.SiLU())
        self.keys = nn.Linear(VISION, VISION)
        self.query = nn.Linear(WORD, READS * VISION)
        self.salience = nn.Linear(VISION, READS)
        self.missing = nn.Linear(VISION + WORD, READS)
        self.fuse = nn.Sequential(nn.Linear((READS + 1) * VISION + READS * (READS+1), WIDTH),
                                  nn.LayerNorm(WIDTH), nn.SiLU())

    def forward(self, rgb, command):
        b, t = rgb.shape[:2]
        tiles = rgb.reshape(b*t, 8, 8, 12, 8, 3).transpose(2, 3).reshape(b*t, 96, 192)
        cells = self.patch(tiles.float().mul_(1/127.5).sub_(1))
        summary = cells.amax(1)
        cmd = command.flatten(0, 1)
        q = self.query(cmd).reshape(b*t, READS, VISION)
        logits = q @ self.keys(cells).transpose(1, 2) / (VISION ** .5)
        logits = logits + self.salience(cells).transpose(1, 2)
        absent = self.missing(torch.cat([summary, cmd], -1))
        scores = torch.cat([logits, absent.unsqueeze(-1)], -1).float()
        p = scores.softmax(-1)
        maps = p[:, :, :-1]
        overlap = maps @ maps.transpose(1, 2)
        latent = torch.cat([summary, (maps @ cells).flatten(1), overlap.flatten(1), p[:, :, -1]], -1)
        return self.fuse(latent).reshape(b, t, WIDTH), scores.reshape(b, t, READS, 97)


class CausalRead(nn.Module):
    """Attention over cached frame features with learned age and revision penalties."""
    def __init__(self, expansion: int):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 3 * WIDTH))
        self.decay = nn.Parameter(torch.tensor([[-2., -2.], [-1., 1.], [1., -2.], [-3., 2.]]))
        self.readout = nn.Linear(WIDTH + HEADS, WIDTH)
        self.mlp = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, expansion),
                                 nn.SiLU(), nn.Linear(expansion, WIDTH))

    def forward(self, x, stamp, cache=None):
        b, t, _ = x.shape
        qkv = self.proj(x).reshape(b, t, 3, HEADS, WIDTH // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        key_stamp = stamp
        if cache:
            k = torch.cat([cache[0], k], 2)
            v = torch.cat([cache[1], v], 2)
            key_stamp = torch.cat([cache[2], stamp], 1)
        n = k.shape[2]
        gap = (stamp[:, :, None] - key_stamp[:, None, :]).clamp_min(0)
        elapsed = gap[..., 0] / 128.
        epochs = gap[..., 1]
        decay = F.softplus(self.decay)
        penalty = (elapsed[:, None] * decay[None, :, None, None, 0]
                   + epochs[:, None] * decay[None, :, None, None, 1])
        logits = (q @ k.transpose(-1, -2)).float() * ((WIDTH // HEADS) ** -.5) - penalty
        offset = (torch.arange(t, device=x.device)[:, None] + n - t
                  - torch.arange(n, device=x.device)[None, :])
        logits = logits.masked_fill((offset < 0) | (offset >= WINDOW), -torch.inf)
        w = logits.softmax(-1)
        values = (w @ v).transpose(1, 2).reshape(b, t, WIDTH)
        # Each head reads the measured age of the same evidence that it attends to.
        ages = (w * elapsed[:, None]).sum(-1).transpose(1, 2)
        y = x + self.readout(torch.cat([values, ages], -1))
        cached = (k[:, :, -WINDOW:].contiguous(), v[:, :, -WINDOW:].contiguous(),
                  key_stamp[:, -WINDOW:].contiguous())
        return y + self.mlp(y), cached


class Policy(nn.Module):
    """Shared spatial and event encoders, matched frame-level temporal mixers."""
    def __init__(self, variant="hybrid"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.language = EventMemory()
        self.vision = VisualRead()
        self.feedback = nn.Embedding(5, 16)
        self.frame = nn.Sequential(nn.Linear(WIDTH + WORD + 16 + 2, WIDTH), nn.LayerNorm(WIDTH))
        self.action = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 64), nn.SiLU(), nn.Linear(64, 5))
        self.route = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, READS))
        self.held = nn.Linear(WIDTH, 2)
        self.goal = nn.Linear(WORD, 4)
        self.fast = None
        self.refine = None
        if variant != "transformer":
            self.fast = nn.GRU(WIDTH, WIDTH, num_layers=2 if variant == "gru" else 1,
                               batch_first=True)
        if variant == "gru":
            self.refine = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.SiLU(),
                                        nn.Linear(WIDTH, WIDTH))
            self.blocks = nn.ModuleList()
        elif variant == "transformer":
            self.blocks = nn.ModuleList([CausalRead(144), CausalRead(144)])
        else:
            self.blocks = nn.ModuleList([CausalRead(192)])

    def forward(self, rgb, text_ids, dt_ms, prev_action, state=None):
        """Returns logits [B,T,...] and a functional recurrent state. Frames are uint8 NHWC."""
        if rgb.dtype != torch.uint8 or tuple(rgb.shape[2:]) != (64, 96, 3):
            raise ValueError("expect uint8 [batch,time,64,96,3]")
        b, t = rgb.shape[:2]
        if text_ids.shape[:2] != (b,t) or dt_ms.shape != (b,t) or prev_action.shape != (b,t):
            raise ValueError("stream dimensions disagree")
        if state is None:
            state = State(torch.zeros(b, WORD, device=rgb.device), None,
                          torch.zeros(b, 2, device=rgb.device), ())
        command, updated = self.language(text_ids, state.command, self.variant == "no_event_memory")
        interval = dt_ms.float() if self.variant != "no_clock" else dt_ms.new_full((b,t), 32.).float()
        stamp = torch.stack((interval, updated.float()), -1).cumsum(1) + state.stamp[:, None]
        image, scores = self.vision(rgb, command)
        x = self.frame(torch.cat([image, command, self.feedback(prev_action.long()),
                                  (interval / 32.)[..., None], updated[..., None]], dim=-1))
        fast = None
        if self.fast is not None:
            z, fast = self.fast(x.float(), state.fast)
            x = x + z
        if self.refine is not None:
            x = x + self.refine(x)
        memory = []
        for i, block in enumerate(self.blocks):
            x, cache = block(x, stamp, state.cache[i] if state.cache else None)
            memory.append(cache)
        route = F.log_softmax(self.route(x).float(), dim=-1)
        points = F.log_softmax(scores[..., :-1], -1)
        target = torch.logsumexp(points + route[..., None], dim=-2)
        output = {"action": self.action(x).float(), "target": target, "maps": scores,
                  "held": self.held(x).float(), "goal": self.goal(command).float()}
        return output, State(command[:, -1], fast, stamp[:, -1], tuple(memory))

    def step(self, rgb, text, dt_ms, prev_action, state=None):
        """One online decision. No world objects, clocks of future events or expert labels."""
        if len(text) != len(rgb) or not all(isinstance(s, str) for s in text):
            raise ValueError("one message (possibly empty) per frame")
        ids = encode_text([[s] for s in text], rgb.device)
        outputs, state = self(rgb[:, None], ids, dt_ms[:, None], prev_action[:, None], state)
        return {k: v[:, 0] for k, v in outputs.items()}, state


def load_policy(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["schema"] != 1:
        raise ValueError("unknown checkpoint format")
    net = Policy(payload["variant"])
    net.load_state_dict(payload["model"], strict=True)
    return net.eval().to(device)
