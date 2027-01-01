"""Binary vetoes over frozen, current-message representations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from ..revision_memory.time_worker import LABELS
from ..tempo.intent import _qwen
from .backbone import SHAPE
from .train_data import fixed_hash


SEEDS = (740511, 740513, 740517)
HEADS = ("final", "multi")
EPOCHS = 8
BATCH = 128
VERSION = "speech-probe-1"


def flatten(features: torch.Tensor, head: str) -> torch.Tensor:
    if head not in HEADS or features.ndim != 4 or features.shape[1] != 3 or features.shape[2] != 2:
        raise ValueError("Expected [batch, 3 layers, 2 positions, hidden size]")
    data = features[:, -1:] if head == "final" else features
    return data.flatten(1).float()


def normalize(x, mean, std):
    return ((x-mean)/std).clamp(-5., 5.)


def train_head(features: torch.Tensor, labels: torch.Tensor, head: str, seed: int) -> dict:
    if features.device.type != "cpu" or labels.shape != (len(features),):
        raise ValueError("Expected CPU features and one binary label per row")
    if not ((labels == 0) | (labels == 1)).all() or not torch.isfinite(features).all():
        raise ValueError("Invalid features or labels")
    x = flatten(features, head)
    std, mean = torch.std_mean(x, dim=0, correction=0)
    std = std.clamp_min(0.0001)
    x = normalize(x, mean, std)
    y = labels.float()
    weight = torch.zeros(x.shape[1], dtype=torch.float32, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.AdamW((weight, bias), lr=.001, weight_decay=.01)
    generator = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(EPOCHS):
        error = 0.
        for indices in torch.randperm(len(x), generator=generator).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            logits = x.index_select(0, indices).mv(weight) + bias
            loss = F.binary_cross_entropy_with_logits(logits, y.index_select(0, indices))
            loss.backward()
            optimizer.step()
            error += loss.item()*len(indices)
        if not math.isfinite(error):
            raise ArithmeticError("Nonfinite optimization")
        losses.append(error/len(x))
    return dict(head=head, seed=seed, mean=mean, std=std, weight=weight.detach(),
                bias=bias.detach(), losses=losses)


def scores(state: dict, features: torch.Tensor) -> torch.Tensor:
    x = flatten(features, state["head"])
    v = normalize(x, state["mean"], state["std"])
    p = (v.mv(state["weight"]) + state["bias"]).sigmoid()
    if not torch.isfinite(p).all():
        raise ArithmeticError("Invalid permission score")
    return p


def threshold(values: torch.Tensor, clear_correct: torch.Tensor) -> float:
    if values.shape != clear_correct.shape or clear_correct.dtype is not torch.bool:
        raise ValueError("Expected aligned prediction and permission vectors")
    known = values[clear_correct].double()
    if not len(known):
        raise ValueError("No correctly classified explicit calibration utterances")
    if not ((known >= 0) & (known <= 1)).all():
        raise ValueError("Invalid permission scores")
    # Strictly fewer than the threshold are rejected. Ties stay authorized.
    boundary = float(known.sort().values[len(known)//100])
    return max(i/1000 for i in range(1001) if i/1000 <= boundary)


def veto(raw: str, score: float, cutoff: float) -> str:
    if raw not in LABELS or not 0 <= score <= 1 or not 0 <= cutoff <= 1:
        raise ValueError("Invalid decision inputs")
    return raw if score >= cutoff else "unsure"


def choose(raw_logits, values, cutoffs):
    raw, probabilities = _qwen(raw_logits)
    decisions = dict(raw=raw, conf90=veto(raw, max(probabilities), .90))
    for name in HEADS:
        decisions[name] = veto(raw, values[name], cutoffs[name])
    return decisions, max(probabilities)


@dataclass
class Probes:
    states: dict[int, dict]

    def predict(self, features: torch.Tensor, seed=SEEDS[0]):
        if tuple(features.shape) != SHAPE:
            raise ValueError("Unexpected hidden-state layout")
        states = self.states[seed]
        values = {head: scores(states[head], features[None]).item() for head in HEADS}
        cutoffs = {head: states[head]["threshold"] for head in HEADS}
        return values, cutoffs

    @classmethod
    def from_path(cls, path: Path, expected_sha: str) -> "Probes":
        if fixed_hash(path) != expected_sha:
            raise ValueError("Probe weight hash mismatch")
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["version"] != VERSION or set(data["states"]) != set(SEEDS):
            raise ValueError("Mismatched checkpoint version or seeds")
        for seed, heads in data["states"].items():
            if set(heads) != set(HEADS):
                raise ValueError("Incorrect collection of probes")
            for name, state in heads.items():
                width = SHAPE[-1] * (2 if name == "final" else 6)
                if state["seed"] != seed or state["head"] != name or not 0 <= state["threshold"] <= 1:
                    raise ValueError("Incorrect calibration metadata")
                for key, dim in (("mean", width), ("std", width), ("weight", width), ("bias", 1)):
                    x = state[key]
                    if x.shape != (dim,) or not torch.isfinite(x).all() or (key == "std" and (x <= 0).any()):
                        raise ValueError("Invalid readout parameters")
        return cls(data["states"])
