"""Infer motion by comparing possible next screens, not the issued click."""

from collections import Counter

import numpy as np
import torch

from ..pixels.agent import DELTAS
from ..recurrent.agent import Agent as Recurrent
from .model import STAY, features

MOVES = (*DELTAS, (0, 0))


def load_models():
    from safetensors.torch import load_file

    from ..recurrent.agent import load_models as base
    from .model import OUT

    models = base()
    models[0].load_state_dict(load_file(OUT / "adapted.safetensors"))
    return models


def match(expected, actual, visible):
    # Use a trimmed mean because the moving player overlay obscures up to
    # two tiles. No hard-coded correspondence between screen coordinates.
    error = (expected - actual).abs()
    visual = error[:, :, 9:].mean(-1)
    semantic = error[:, :, :9].mean(-1)
    residual = (visual + semantic).masked_fill(~visible, 0)
    trimmed = residual.sum(-1) - residual.topk(2, -1).values.sum(-1)
    score = trimmed / (visible.sum(-1) - 2).clamp_min(1)
    best, order = score.sort()
    if not torch.isfinite(best).all() or best[0] > 0.045 or best[1] - best[0] < 0.012:
        raise ValueError("Screen discontinuity or ambiguous prediction")
    return int(order[0])


class Agent(Recurrent):
    def __init__(self, *args, transition, correct=True, sparse=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.transition = transition
        self.correct = correct
        self.sparse = sparse
        self.past_logits = self.next_logits = None
        if sparse:
            with torch.no_grad():
                self.sources = (
                    transition.transport(torch.eye(5)).view(5, 25, 26).argmax(-1)
                )
        self.forecast = self.expected = self.verified = None
        self.pending = None
        self.events = Counter()
        self.last_motion = None

    def interrupt(self):
        with self.lock:
            self.verified = None
            return super().interrupt()

    def perceive(self, view):
        if not self.sparse:
            return super().perceive(view)
        self.events["possible_tiles"] += 25
        if self.past_logits is None:
            self.next_logits = super().perceive(view)
            return self.next_logits
        d = self.expected[0] if self.expected is not None else STAY
        source = self.sources[d]
        old = source.clamp_max(24)
        # A prediction is only a lookup hint. Compare every byte to ensure
        # a wrong prediction can cost compute but cannot hide changed pixels.
        pixels = view.reshape(25, -1)
        equal = np.all(self.previous.reshape(25, -1)[old.numpy()] == pixels, axis=1)
        missing = ~(torch.from_numpy(equal) & (source < 25))
        count = int(missing.sum())
        if count >= 22:
            self.next_logits = super().perceive(view)
        else:
            self.events["reused_tiles"] += 25 - count
            self.next_logits = tuple(t[old] for t in self.past_logits)
            if count:
                changed = torch.from_numpy(
                    pixels[missing.numpy()].reshape(-1, 48, 48, 3)
                )
                for dst, updated in zip(
                    self.next_logits, self.vision.perceive(changed), strict=True
                ):
                    dst[missing] = updated
        return self.next_logits

    @torch.no_grad()
    def displacement(self, view, role, inventory, ports):
        actual = features(torch.from_numpy(view.reshape(-1, 48, 48, 3)), role, ports)
        move = STAY
        reuse = None
        changes = Counter()
        if self.forecast is not None:
            visual, loads, visible = self.forecast
            expected = self.expected
            move = (
                match(visual, actual, visible)
                if self.correct
                else (expected[0] if expected is not None else STAY)
            )
            if expected is not None:
                key, version, goal = expected
                changes["observed"] += 1
                accurate = (
                    move == key
                    and loads[key].argmax() == inventory.argmax()
                    and visual[key, 12, :5].argmax() == role[12].argmax()
                )
                if not accurate:
                    changes["prediction_miss"] += 1
                    if move == STAY:
                        changes["no_effect"] += 1
                    else:
                        changes["unexpected_move"] += 1
                elif (
                    version == self.input_id
                    and loads[key].max() > 0.9
                    and visual[key, 12, :5].max() > 0.9
                    and inventory.max() > 0.9
                    and role[12].max() > 0.9
                ):
                    reuse = (version, goal)
            # Compare only jointly observed links. A new obstacle overrides
            # the cached route, even when the agent has not moved.
            different = ((visual[move, :, 5:9] > 0.5) != (actual[:, 5:9] > 0.5)).any(-1)
            if (different & visible[move]).any():
                changes["road_change"] += 1
                self.plan = None
                reuse = None
        predictions, logits, unseen = self.transition(
            actual.expand(5, -1, -1), inventory.expand(5, -1), torch.arange(5)
        )
        self.pending = (
            (predictions, logits.softmax(-1), unseen < 0),
            move,
            changes,
            reuse,
        )
        return MOVES[move]

    def see(self, rgb):
        with self.lock:
            self.pending = None
            ok = super().see(rgb)
            if ok and self.pending is not None:
                self.past_logits = self.next_logits
                self.forecast, self.last_motion, delta, self.verified = self.pending
                self.events.update(delta)
                self.expected = None
            self.pending = None
            return ok

    @torch.no_grad()
    def commit(self, action):
        with self.lock:
            xy = super().commit(action)
            if xy is None:
                return None
            d = MOVES.index(((xy[0] - 120) // 48, (xy[1] - 120) // 48))
            visual, loads, _ = self.forecast
            # Speculate the next task transition, but publish only after RGB
            # confirmation. The language GRU and screen forecast meet here.
            state = torch.cat((self.intent[0, 0], visual[d, 12, :5], loads[d]))
            goal = int(self.memory.task(state).argmax())
            self.expected = (d, self.input_id, goal)
            self.verified = None
            return xy

    def goal(self):
        if self.verified is not None and self.verified[0] == self.input_id:
            self.events["verified_goal"] += 1
            return self.verified[1]
        return super().goal()
