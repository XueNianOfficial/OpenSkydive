"""Pixel + text policy. Spatial slots move with the camera, never world coordinates."""

from dataclasses import dataclass
from threading import RLock

import numpy as np
import torch
from safetensors.torch import load_file

from ..pixels.agent import DELTAS, Click, register
from ..pixels.agent import load_models as frozen
from .model import OUT, Memory, RecurrentTransformer, gather_index

SIDE = 21
MID = SIDE // 2
CENTER = SIDE * MID + MID
NEIGHBORS = torch.arange(SIDE**2)[:, None] + torch.tensor([-SIDE, 1, SIDE, -1])
BORDER = torch.ones(SIDE, SIDE, dtype=torch.bool)
BORDER[1:-1, 1:-1] = False


def align(x, motion):
    dx, dy = motion
    if not (dx or dy):
        return x
    shape = x.shape
    moved = torch.roll(x.reshape(SIDE, SIDE, -1), (-dy, -dx), (0, 1))
    if dx:
        moved[:, -1 if dx > 0 else 0] = 0
    if dy:
        moved[-1 if dy > 0 else 0, :] = 0
    return moved.reshape(shape)


@dataclass(frozen=True)
class Plan:
    slots: torch.Tensor
    indices: torch.Tensor
    allowed: torch.Tensor
    seeds: torch.Tensor
    center: torch.Tensor
    field: torch.Tensor
    depth: int


def attention_layout(labels, ports, previous):
    # Temporary attention mask from the GRU readout. Unobserved slots can be
    # exploration targets but cannot relay attention. No ground truth edges.
    real = labels > 0
    if real[BORDER.flatten()].any() or not real[CENTER]:
        return None
    visible = real.nonzero().flatten()
    other = NEIGHBORS[visible]
    open_ = ports[visible] & (~real[other] | ports[other, [2, 3, 0, 1]])
    active = real.clone()
    active[other[open_]] = True
    slots = active.nonzero().flatten()
    local = torch.full_like(labels, -1)
    local[slots] = torch.arange(len(slots))
    links = torch.full((len(slots), 4), -1, dtype=torch.long)
    links[local[visible]] = torch.where(open_, local[other], -1)
    seeds = labels[slots][None] == torch.tensor([2, 3, 4, 0])[:, None]
    field, depth = seeds.float(), 0
    if previous is not None:
        old, depth = previous
        field = old[slots].T.contiguous()
    return Plan(
        slots,
        gather_index(links.expand(4, -1, -1)),
        links[None] >= 0,
        seeds,
        links[local[CENTER]],
        field,
        depth,
    )


class Agent:
    def __init__(
        self,
        vision,
        text,
        memory,
        transformer,
        *,
        spatial=True,
        reuse=True,
        rounds=32,
        last_only=False,
    ):
        self.vision, self.text, self.memory, self.transformer = (
            vision,
            text,
            memory,
            transformer,
        )
        self.spatial, self.reuse, self.budget = spatial, reuse, rounds
        self.last_only = last_only
        self.lock = RLock()
        self.epoch = self.input_id = self.rounds = 0
        self.previous = self.hidden = self.intent = None
        self.focus = self.plan = self.held = None
        self.done = self.ready = self.listened = False

    def invalidate(self):
        self.epoch += 1
        self.held = None

    def interrupt(self):
        with self.lock:
            self.invalidate()
            self.listened = False
            self.input_id += 1
            return self.input_id

    @torch.no_grad()
    def instruct(self, embedding, token=None):
        with self.lock:
            if token is not None and token != self.input_id:
                return False
            return self.bind(self.text(embedding).softmax(-1)[3:], token)

    @torch.no_grad()
    def bind(self, probabilities, token=None):
        """Publish two station probabilities, preserving mass for abstention."""
        with self.lock:
            if token is not None and token != self.input_id:
                return False
            self.interrupt()
            p = probabilities
            if (
                p.shape != (2,)
                or not torch.isfinite(p).all()
                or p.min() < 0
                or p.sum() > 1.00001
                or p.max() < 0.6
            ):
                return False
            _, self.intent = self.memory.intent(
                p.reshape(1, 1, 2), None if self.last_only else self.intent
            )
            self.listened, self.done = True, False
            return True

    def decode(self, hidden):
        y = self.memory.read(hidden)
        labels = y[:, :5].argmax(-1)
        return labels, (y[:, 5:] > 0) & (labels[:, None] != 0)

    def displacement(self, view, role, inventory, ports):
        return register(self.previous, view)

    def perceive(self, view):
        return self.vision.perceive(torch.from_numpy(view.reshape(-1, 48, 48, 3)))

    def goal(self):
        return int(
            self.memory.task(torch.cat((self.intent[0, 0], self.focus))).argmax()
        )

    @torch.no_grad()
    def see(self, rgb):
        with self.lock:
            if (
                not isinstance(rgb, np.ndarray)
                or rgb.shape != (240, 240, 3)
                or rgb.dtype != np.uint8
            ):
                self.invalidate()
                self.ready = False
                return False
            view = rgb.reshape(5, 48, 5, 48, 3).transpose(0, 2, 1, 3, 4).copy()
            if self.ready and np.array_equal(view, self.previous):
                return True
            self.invalidate()
            self.ready = False
            role, inventory, gates = self.perceive(view)
            if (
                inventory.argmax(-1).nonzero().flatten().tolist() != [12]
                or inventory[12].softmax(0).max() < 0.8
                or role[12].argmax() == 0
            ):
                return False
            role = role.softmax(-1)
            ports = gates.sigmoid()
            try:
                motion = self.displacement(view, role, inventory[12].softmax(0), ports)
            except ValueError:
                return False
            obs = torch.zeros(SIDE, SIDE, 10)
            patch = torch.cat((role, ports, torch.ones(25, 1)), -1)
            patch[role.argmax(-1) == 0] = 0
            obs[MID - 2 : MID + 3, MID - 2 : MID + 3] = patch.view(5, 5, 10)
            prior = (
                align(self.hidden, motion)
                if self.spatial and self.hidden is not None
                else None
            )
            _, new = self.memory.write(
                obs.view(1, -1, 10), None if prior is None else prior[None]
            )
            labels, ports = self.decode(new[0])
            carry = None
            if prior is not None and self.reuse and self.plan is not None:
                before, exits = self.decode(prior)
                if torch.equal(labels, before) and torch.equal(ports, exits):
                    dense = torch.zeros(SIDE**2, 4)
                    dense[self.plan.slots] = self.plan.field.T
                    carry = align(dense, motion), self.plan.depth
            plan = attention_layout(labels, ports, carry)
            if plan is None:
                return False
            self.focus = torch.cat((role[12], inventory[12].softmax(0)))
            self.previous, self.hidden, self.plan = view, new[0], plan
            self.ready = True
            return True

    @torch.no_grad()
    def advance(self, before_publish=None, *, until_ready=False):
        with self.lock:
            if not self.ready or not self.listened or self.done:
                return False
            p, epoch = self.plan, self.epoch
            if p.depth >= self.budget:
                return False
            if until_ready:
                # Stop speculative work once both station commands have a
                # first action. Missing stations use the exploration branch.
                reachable = (
                    p.field[:, p.center.clamp_min(0)]
                    .masked_fill(p.center < 0, 0)
                    .amax(1)
                    > 1e-6
                )
                at_goal = p.seeds[:, p.slots == CENTER].any(1)
                available = torch.where(
                    p.seeds[:2].any(1), (at_goal | reachable)[:2], reachable[3]
                )
                if available.all():
                    return False
        field = self.transformer(p.field, p.indices, p.allowed, p.seeds)
        if before_publish:
            before_publish()
        with self.lock:
            if self.epoch != epoch or self.plan is not p:
                return False
            self.plan = Plan(
                p.slots, p.indices, p.allowed, p.seeds, p.center, field, p.depth + 1
            )
            self.rounds += 1
            return True

    @torch.no_grad()
    def propose(self):
        with self.lock:
            if not self.ready or not self.listened:
                return None
            epoch = self.epoch
            goal = self.goal()
            self.done = goal == 4
            if self.done:
                return None
            if goal == 3:
                return Click(epoch, (120, 120), "interact")
            p = self.plan
            if not self.reuse:
                self.plan = Plan(
                    p.slots, p.indices, p.allowed, p.seeds, p.center, p.seeds.float(), 0
                )
            branch = goal if p.seeds[goal].any() else 3
        while True:
            with self.lock:
                if self.epoch != epoch:
                    return None
                p = self.plan
                scores = p.field[branch, p.center.clamp_min(0)].masked_fill(
                    p.center < 0, -1
                )
                if scores.max() > 1e-6:
                    dx, dy = DELTAS[int(scores.argmax())]
                    return Click(
                        epoch,
                        (120 + dx * 48, 120 + dy * 48),
                        "explore" if branch == 3 else "navigate",
                    )
                if p.depth >= self.budget:
                    if branch != 3:
                        branch = 3
                        continue
                    return None
            if not self.advance():
                with self.lock:
                    if self.epoch != epoch or self.plan is p:
                        return None

    def begin(self, action):
        with self.lock:
            if action is None or action.epoch != self.epoch or self.held is not None:
                return False
            self.held = action
            return True

    def commit(self, action):
        with self.lock:
            if action is None or action is not self.held or action.epoch != self.epoch:
                return None
            self.invalidate()
            self.ready = False
            return action.xy


def load_models():
    vision, planner = frozen()
    mem, net = Memory().eval(), RecurrentTransformer().eval()
    mem.load_state_dict(load_file(OUT / "memory.safetensors"))
    net.load_state_dict(load_file(OUT / "transformer.safetensors"))
    return vision, planner.input_head, mem, net
