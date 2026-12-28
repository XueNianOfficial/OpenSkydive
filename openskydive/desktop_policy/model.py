"""Causal, pixel-based desktop action and change forecasting.

No trajectory identifiers, future frame, current action or target fields are part
of forward(). All learned branches are shared by the three parameter budgets.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from openskydive.desktop_data.actions import CLASSES, COORDINATE, HISTORY

HEIGHT, WIDTH = 224, 384
ROWS, COLS = 28, 48
LENGTH = 256
UNKNOWN = len(CLASSES) + 1
SIZES = {
    "small": (16, 48, 64, (1, 2, 2)),
    "medium": (32, 96, 128, (2, 4, 4)),
    "large": (72, 192, 256, (2, 4, 4)),
}


def bytes_array(messages):
    """UTF-8 without partial final code points. 0 is reserved for padding."""
    data = np.zeros((len(messages), LENGTH), dtype=np.int64)
    for i, text in enumerate(messages):
        if not isinstance(text, str):
            raise TypeError("expected text")
        buf = text.encode("utf8")[:LENGTH].decode("utf8", "ignore").encode("utf8")
        data[i, :len(buf)] = np.frombuffer(buf, dtype=np.uint8).astype(np.int64) + 1
    return data


def history_array(batch):
    """Eight strictly earlier actions, oldest first, zero padded on the left."""
    data = np.zeros((len(batch), HISTORY, 4), dtype=np.float32)
    for i, seq in enumerate(batch):
        prior = seq[-HISTORY:]
        for j, event in enumerate(prior, HISTORY-len(prior)):
            action = event["action"]
            if action not in CLASSES and action != "unknown":
                raise ValueError("unsupported history class")
            if action == "unknown":
                continue
            code = CLASSES.index(action)+1
            data[i, j, 0] = code
            if action in COORDINATE and event["xy_valid"]:
                x, y = event["xy"]
                if not (0 <= x <= 1 and 0 <= y <= 1):
                    raise ValueError("history coordinates outside canvas")
                data[i, j, 1:] = (x, y, 1.)
    return data


def encode_text(messages, device="cpu"):
    return torch.as_tensor(bytes_array(messages), device=device)


def encode_history(batch, device="cpu"):
    return torch.as_tensor(history_array(batch), device=device)


def norm(n):
    return nn.GroupNorm(math.gcd(n, 8), n)


def layer(a, b, k=3, s=1, p=1):
    return nn.Sequential(nn.Conv2d(a, b, k, s, p, bias=False), norm(b), nn.SiLU())


class Residual(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.ops = nn.Sequential(layer(n, n), nn.Conv2d(n, n, 3, padding=1, bias=False), norm(n))

    def forward(self, x):
        return F.silu(self.ops(x) + x)


class Pyramid(nn.Module):
    """384x224 RGB to stride-eight spatial features with stride-16/32 context."""
    def __init__(self, width, neck, blocks):
        super().__init__()
        self.stem = layer(3, width, 4, 4, 0)

        def stage(a, b, count):
            return nn.Sequential(layer(a, b, s=2), *(Residual(b) for _ in range(count)))

        self.fine = stage(width, width*2, blocks[0])
        self.mid = stage(width*2, width*4, blocks[1])
        self.deep = stage(width*4, width*6, blocks[2])
        self.lateral = nn.ModuleList([nn.Conv2d(width*k, neck, 1) for k in (2, 4, 6)])
        self.mix = layer(neck, neck, 1, 1, 0)

    def forward(self, rgb):
        if rgb.dtype != torch.uint8 or rgb.shape[1:] != (HEIGHT, WIDTH, 3):
            raise ValueError("expected uint8 [B,224,384,3] RGB")
        x = rgb.permute(0, 3, 1, 2).float().mul_(1/127.5).sub_(1.)
        a = self.fine(self.stem(x))
        b = self.mid(a)
        c = self.deep(b)
        mid = self.lateral[1](b) + F.interpolate(self.lateral[2](c), scale_factor=2)
        return self.mix(self.lateral[0](a) + F.interpolate(mid, scale_factor=2))


class Text(nn.Module):
    """A small order-sensitive UTF-8 encoder with attention pooling."""
    def __init__(self, dim):
        super().__init__()
        self.embedding = nn.Embedding(257, dim//2, padding_idx=0)
        self.features = nn.Sequential(nn.Conv1d(dim//2, dim, 5, padding=2), nn.SiLU(),
                                      nn.Conv1d(dim, dim, 3, padding=1), nn.SiLU())
        self.weights = nn.Linear(dim, 2)
        self.out = nn.Sequential(nn.Linear(2*dim, dim), nn.LayerNorm(dim))

    def forward(self, ids):
        valid = ids.ne(0)
        f = self.features(self.embedding(ids).transpose(1, 2)).transpose(1, 2)
        weight = self.weights(f).float().masked_fill(~valid[..., None], -1e4)
        pooled = weight.softmax(1).transpose(1, 2) @ f
        return self.out(pooled.flatten(1)).float() * valid.any(1, keepdim=True)


def canvas():
    yy, xx = torch.meshgrid((torch.arange(ROWS)+.5)/ROWS, (torch.arange(COLS)+.5)/COLS,
                            indexing="ij")
    return torch.stack((xx, yy), 0)[None]


class Memory(nn.Module):
    """Causal GRU over actual past actions. The newest visual token queries that memory."""
    def __init__(self, neck, dim):
        super().__init__()
        self.action = nn.Embedding(UNKNOWN, dim//2, padding_idx=0)
        self.event = nn.Linear(dim//2 + 3, dim)
        self.query = nn.Sequential(nn.Linear(dim + neck*3 + 2, dim), nn.LayerNorm(dim))
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim*3)
        self.proj = nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2*dim),
                                nn.SiLU(), nn.Linear(2*dim, dim))
        self.register_buffer("grid", canvas(), persistent=False)

    def forward(self, current, previous, valid, dt_ms, text, history):
        cls = history[..., 0].long()
        active = cls.gt(0) & cls.lt(UNKNOWN)
        cls = torch.where(active, cls, 0)
        known = history[..., 3].bool() & active
        points = torch.where(known[..., None], history[..., 1:3], 0.)
        event = self.event(torch.cat((self.action(cls), points, known[..., None]), -1))
        # The availability flag is not a time measurement. Missing visual pairs
        # have zero delta, zero elapsed time and no dependence on placeholder RGB.
        mask = valid[:, None, None, None]
        delta = torch.where(mask, current - previous, 0.)
        age = torch.log1p(torch.where(valid, dt_ms.float(), 0.) / 1000.)
        query = self.query(torch.cat((text, current.mean((2, 3)), current.amax((2, 3)),
                                      delta.abs().mean((2, 3)), valid[:, None], age[:, None]), -1))
        features = torch.cat((event * active[..., None], query[:, None]), dim=1).float()
        hidden, _ = self.gru(features)
        b, n, d = hidden.shape
        mixed = self.norm(hidden + features)
        qkv = self.qkv(mixed).reshape(b, n, 3, 4, d//4)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # Only the last token is read. There are no future keys.
        keep = F.pad(active, (0, 1), value=True)
        readout = F.scaled_dot_product_attention(q[:, :, -1:], k, v,
                                                  attn_mask=keep[:, None, None])
        context = mixed[:, -1] + self.proj(readout.reshape(b, d))
        context = context + self.ff(context)

        # Soft prior-location channels never impose a spatial output mask.
        displacement = self.grid[:, None] - points[..., None, None]
        distance = displacement.square().sum(2)
        previous_map = torch.exp(-distance * 320.) * known[..., None, None]
        spatial = torch.cat((self.grid.expand(b, -1, -1, -1), previous_map), 1)
        return context, delta, spatial


class Heads(nn.Module):
    def __init__(self, neck, dim):
        super().__init__()
        self.motion = layer(2*neck, neck, 1, 1, 0)
        self.position = nn.Sequential(nn.Conv2d(HISTORY+2, neck, 1), nn.SiLU(),
                                      nn.Conv2d(neck, neck, 1))
        self.film = nn.Linear(dim, 2*neck)
        self.spatial = nn.Sequential(layer(neck, neck), nn.Conv2d(neck, 3, 1))
        self.change = nn.Sequential(nn.AvgPool2d(2), layer(neck, neck), nn.Conv2d(neck, 1, 1))
        nn.init.constant_(self.change[-1].bias, -4.)
        self.action = nn.Sequential(nn.Linear(dim+neck, dim), nn.LayerNorm(dim), nn.SiLU(),
                                    nn.Linear(dim, len(CLASSES)))
        self.register_buffer("grid", canvas().flatten(2).transpose(1, 2), persistent=False)
        self.register_buffer("scale", torch.tensor([COLS, ROWS]), persistent=False)

    def forward(self, current, context, delta, spatial):
        gain, bias = self.film(context).chunk(2, -1)
        f = current + self.motion(torch.cat((delta, delta.abs()), 1)) + self.position(spatial)
        f = f * (1.+gain[:,:,None,None].tanh()) + bias[:,:,None,None]
        maps = self.spatial(f).float()
        logits = maps[:, 0]
        offsets = .5 * maps[:, 1:].tanh()
        probs = logits.flatten(1).softmax(1)
        focus = (probs[:, None] @ current.flatten(2).transpose(1, 2)).squeeze(1)
        action = self.action(torch.cat((focus, context), -1)).float()
        idx = probs.argmax(dim=1)[:, None, None].expand(-1, 1, 2)
        positions = self.grid + offsets.flatten(2).transpose(1, 2) / self.scale
        xy = positions.gather(1, idx).squeeze(1)
        log_change = self.change(f).float().squeeze(1)
        return dict(action=action, heatmap=logits, offsets=offsets, xy=xy,
                    change=log_change.sigmoid(), change_logits=log_change)


@dataclass
class StreamState:
    visual: Tensor
    message: Tensor
    history: Tensor


class Policy(nn.Module):
    """Direct batch interface plus a feature-caching single-event interface."""
    def __init__(self, size="small"):
        super().__init__()
        if size not in SIZES:
            raise ValueError("unknown model size")
        self.size = size
        width, neck, dim, blocks = SIZES[size]
        self.visual = Pyramid(width, neck, blocks)
        self.language = Text(dim)
        self.memory = Memory(neck, dim)
        self.heads = Heads(neck, dim)

    def forward(self, rgb, tokens, history, prev_rgb, prev_valid, dt_ms):
        b = len(rgb)
        if (tokens.shape != (b, LENGTH) or history.shape != (b, HISTORY, 4)
                or prev_rgb.shape != rgb.shape or prev_valid.shape != (b,) or dt_ms.shape != (b,)):
            raise ValueError("bad observation dimensions")
        both = self.visual(torch.cat((rgb, prev_rgb), 0))
        current, previous = both.chunk(2, 0)
        message = self.language(tokens)
        features = self.memory(current, previous, prev_valid.bool(), dt_ms, message, history)
        return self.heads(current, *features)

    def step(self, rgb, tokens=None, previous_action=None, dt_ms=None, state=None, *,
             history=None, prev_valid=None):
        """Online inference. New tokens replace the active instruction; None preserves it.

        Pass history [B,8,4] for a complete strict prefix or previous_action [B,4]
        for an incremental update. A new session starts with state=None. A gap
        can invalidate the visual cache while retaining known prior actions.
        """
        b = len(rgb)
        if tokens is None and state is None:
            tokens = torch.zeros((b, LENGTH), device=rgb.device, dtype=torch.long)
        message = self.language(tokens) if tokens is not None else state.message
        current = self.visual(rgb)
        if state is None:
            previous = torch.zeros_like(current)
            prev_valid = torch.zeros(b, device=rgb.device, dtype=torch.bool)
        else:
            previous = state.visual
            if prev_valid is None:
                prev_valid = torch.ones(b, device=rgb.device, dtype=torch.bool)
        if dt_ms is None:
            dt_ms = torch.zeros(b, device=rgb.device)
        if history is None:
            history = (state.history if state is not None else
                       torch.zeros(b, HISTORY, 4, device=rgb.device))
            if previous_action is not None:
                history = torch.cat((history[:, 1:], previous_action[:, None]), 1)
        elif previous_action is not None:
            raise ValueError("pass a complete history or one prior action")
        features = self.memory(current, previous, prev_valid.bool(), dt_ms, message, history)
        return self.heads(current, *features), StreamState(current, message, history)


def load_policy(path, device="cpu"):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record.get("schema") != "desktop_policy_v1" or tuple(record["classes"]) != CLASSES:
        raise ValueError("incompatible desktop policy")
    net = Policy(record["size"])
    net.load_state_dict(record["model"], strict=True)
    return net.to(device).eval()
