"""Causal recurrent policy for the isolated editor. No simulator or judge imported here."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


FORMAT = "revision.memory.control.v1"
VARIANTS = ("full", "no_queue", "no_recurrence")
WAIT, LEFT, RIGHT, UP, ESC = range(5)
FIRST, SECOND, HOLD, CANCEL = range(4)
HIDDEN = 40
VIEW = 48
FEATURES = 10 * 8 * 16
COMMANDS = 19
MEASUREMENTS = 13


class Reader(Protocol):
    def read(self, frames: np.ndarray, times_ms: np.ndarray, current: np.ndarray) -> np.ndarray: ...


def visual_features(rgb: torch.Tensor) -> torch.Tensor:
    """Uniform full-screen basis, supplied both to training and deployment."""
    if rgb.ndim != 4 or rgb.shape[1:] != (3, 48, 80) or rgb.dtype != torch.uint8:
        raise ValueError("Expected uint8 RGB [B, 3, 48, 80]")
    x = rgb.float() / 255.0
    delta = x - x.roll(1, dims=1)
    channels = torch.cat([x, delta.relu(), (-delta).relu(), x.amin(1, keepdim=True)], dim=1)
    pool = (6, 5)
    features = F.max_pool2d(channels, pool) + F.avg_pool2d(channels, pool)
    return features.flatten(1)


@dataclass
class Issued:
    """Acknowledged sends, not actuator state. No observed or inferred transport lag is required."""
    offset: np.ndarray
    committed: np.ndarray
    last_ms: np.ndarray

    @classmethod
    def empty(cls, n: int) -> Issued:
        return cls(np.zeros(n, np.int64), np.zeros(n, bool), np.zeros(n, np.int64))

    def observe(self, previous: np.ndarray, now: np.ndarray) -> np.ndarray:
        if (previous < 0).any() or (previous > ESC).any() or (now < self.last_ms).any():
            raise ValueError("Unknown previous action or time reversal")
        self.offset = np.clip(self.offset + (previous == RIGHT) - (previous == LEFT), -5, 5)
        self.committed |= (previous == UP) | (previous == ESC)
        out = np.zeros((len(previous), COMMANDS), np.float32)
        idx = np.arange(len(previous))
        out[idx, previous] = 1.0
        out[idx, 5 + self.offset + 5] = 1.0
        out[:, 16] = self.offset / 5.0
        out[:, 17] = self.committed
        out[:, 18] = np.minimum(now - self.last_ms, 1000) / 50.0
        self.last_ms = now.copy()
        return out


class ControlNet(nn.Module):
    """Two physical intent heads indexed by the card's original side, plus hold and abort."""
    def __init__(self, variant: str = "full"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError("Unknown controller variant")
        self.variant = variant
        self.encode = nn.Sequential(nn.Linear(FEATURES, VIEW), nn.LayerNorm(VIEW), nn.SiLU())
        self.measure = nn.Sequential(nn.Linear(3 * VIEW, 80), nn.SiLU(), nn.Linear(80, MEASUREMENTS))
        self.gru = nn.GRU(MEASUREMENTS + COMMANDS, HIDDEN, batch_first=True)
        self.policy = nn.Sequential(nn.Linear(HIDDEN + MEASUREMENTS + COMMANDS, 80),
                                    nn.SiLU(), nn.Linear(80, 4 * 5))

    def forward(self, features, commands, reference=None, state=None):
        """Causal B×T scan. Reference and hidden state are reused across successive calls."""
        z = self.encode(features)
        if reference is None:
            reference = z[:, :1].clone()
        initial = reference.expand_as(z)
        sensors = self.measure(torch.cat((z, initial, (z - initial).abs()), dim=-1))
        if self.variant == "no_queue":
            # Preserve only the indication that a terminal command was sent and the time delta.
            commands = torch.cat((torch.zeros_like(commands[..., :17]), commands[..., 17:]), dim=-1)
        inputs = torch.cat((sensors[..., :2].sigmoid(), sensors[..., 2:].softmax(-1), commands), dim=-1)
        if self.variant == "no_recurrence":
            h, _ = self.gru(inputs.reshape(-1, 1, inputs.size(-1)))
            h, state = h.reshape(*inputs.shape[:2], HIDDEN), None
        else:
            h, state = self.gru(inputs, state)
        logits = self.policy(torch.cat((inputs, h), dim=-1)).unflatten(-1, (4, 5))
        return logits, sensors, reference, state


def _requests(x, n):
    result = np.asarray(x)
    if result.shape != (n,) or result.dtype.kind not in "iu" or not ((result >= 0) & (result < 4)).all():
        raise ValueError("Expected one delivered request per controller")
    return result.astype(np.int64, copy=True)


def _logits(x, n):
    result = np.asarray(x, dtype=np.float32)
    if result.shape != (n, 2, 2) or not np.isfinite(result).all():
        raise ValueError("Expected finite directional logits [B,2,2]")
    return result.copy()


def guard(proposal, request, committed):
    """Protocol interlocks only. The placement direction and release time remain learned."""
    action = proposal.copy()
    action[(request < HOLD) & (proposal == ESC)] = WAIT
    action[request == HOLD] = WAIT
    action[request == CANCEL] = ESC
    action[committed] = WAIT
    return action


class BatchController:
    def __init__(self, factory, logits, requests):
        self.factory = factory
        self.n = len(requests)
        self.logits = _logits(logits, self.n)
        self.request = _requests(requests, self.n)
        self.issued = Issued.empty(self.n)
        self.reference = self.state = None
        self.last_proposal = np.zeros(self.n, np.int64)
        self.last_action = self.last_proposal.copy()
        self.last_guard = np.zeros(self.n, bool)

    def revise(self, requests):
        self.request = _requests(requests, self.n)

    @torch.inference_mode()
    def __call__(self, rgb, times_ms, prev_action):
        raw, times, prev = np.asarray(rgb), np.asarray(times_ms), np.asarray(prev_action)
        if raw.shape != (self.n, 3, 48, 80) or raw.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB [B,3,48,80]")
        if times.shape != (self.n,) or prev.shape != (self.n,) or times.dtype.kind not in "iu" or prev.dtype.kind not in "iu":
            raise ValueError("Expected integer vectors for timestamps and acknowledged sends")
        cmd = self.issued.observe(prev.astype(np.int64), times.astype(np.int64))
        # Read-only observations are valid. Do not alias host-owned buffers in recurrent state.
        screen = torch.as_tensor(raw if raw.flags.writeable and raw.flags.c_contiguous else raw.copy(),
                                 device=self.factory.device)
        encoded = visual_features(screen)[:, None]
        scores, sensors, self.reference, self.state = self.factory.model(
            encoded, torch.as_tensor(cmd, device=self.factory.device)[:, None], self.reference, self.state
        )
        self.last_scores = scores[:, 0].cpu().numpy()
        self.last_sensors = sensors[:, 0].cpu().numpy()
        idx = np.arange(self.n)
        desired = self.logits[idx, np.minimum(SECOND, self.request)].argmax(-1)
        head = np.where(self.request < HOLD, desired, self.request)
        self.last_proposal = self.last_scores[idx, head].argmax(-1)
        self.last_action = (guard(self.last_proposal, self.request, self.issued.committed)
                            if self.factory.mode == "neural" else self.last_proposal.copy())
        self.last_guard = self.last_action != self.last_proposal
        return self.last_action.copy()


class Controller:
    """One live branch. Only revise() mutates the received intent. No history rewind."""
    def __init__(self, factory, request, *, cached=None, logits=None):
        self.factory = factory
        self.request = int(_requests([request], 1)[0])
        self.cached = cached
        self.batch = None if logits is None else factory.batch_from_logits(np.asarray(logits)[None], [request])
        self.last_proposal = self.last_action = WAIT
        self.last_guard = False

    def revise(self, request):
        self.request = int(_requests([request], 1)[0])
        if self.batch is not None:
            self.batch.revise([self.request])

    def __call__(self, rgb, t_ms, prev_action):
        if self.batch is None:
            if self.factory.memory is None:
                raise ValueError("Provide a memory reader or use from_logits for an explicit control diagnostic")
            scores = self.factory.memory.read(*self.cached, rgb)
            self.batch = self.factory.batch_from_logits(np.asarray(scores)[None], [self.request])
            self.cached = None
        action = self.batch(np.asarray(rgb)[None], [t_ms], [prev_action])
        self.last_proposal = int(self.batch.last_proposal[0])
        self.last_action = int(action[0])
        self.last_guard = bool(self.batch.last_guard[0])
        return self.last_action


class ControlFactory:
    def __init__(self, model: ControlNet, memory: Reader | None, mode: str, device: str):
        if mode not in ("neural", "raw"):
            raise ValueError("mode must be neural (guarded) or raw")
        self.model = model.to(device).eval()
        self.memory, self.mode, self.device = memory, mode, device

    def __call__(self, memory_rgb, memory_times_ms, request):
        frames, times = np.asarray(memory_rgb), np.asarray(memory_times_ms)
        if frames.shape != (2, 3, 48, 80) or frames.dtype != np.uint8 or times.shape != (2,):
            raise ValueError("Expected two cached RGB frames and times")
        if times.dtype.kind not in "iu" or times[0] >= times[1] or times[1] >= 0:
            raise ValueError("Cache must precede the fork, in timestamp order")
        return Controller(self, request, cached=(frames, times))

    def from_logits(self, logits, request):
        return Controller(self, request, logits=logits)

    def batch_from_logits(self, logits, requests):
        return BatchController(self, logits, requests)


def load_controller(path: Path | str, memory: Reader | None = None, *, mode="neural", device="cpu"):
    """Load tensors and metadata only. The caller supplies the separate history reader."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != FORMAT:
        raise ValueError("Unsupported controller checkpoint")
    model = ControlNet(data["variant"])
    model.load_state_dict(data["state_dict"], strict=True)
    return ControlFactory(model, memory, mode, device)
