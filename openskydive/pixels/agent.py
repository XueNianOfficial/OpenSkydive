"""No panel import, no node names, map file, click acknowledgement or simulator handle."""

from dataclasses import dataclass
from threading import RLock

import numpy as np
import torch
from safetensors.torch import load_file

from ..routes.model import Planner
from .net import OUT, ROOT, PixelModel

# Known camera format and control directions, not an environment map.
DELTAS = ((0, -1), (1, 0), (0, 1), (-1, 0))


def shift(xy, d):
    return xy[0] + d[0], xy[1] + d[1]


def register(before, after):
    """Estimate one-step camera translation from overlapping RGB patches alone."""
    if before is None or np.array_equal(before, after):
        return (0, 0)
    # Exclude player overlays in both views. Compare the inner samples of the
    # remaining patches for each possible displacement, including no motion.
    size = before.shape[0]
    y, x = np.mgrid[:size, :size]
    errors = []
    for dx, dy in ((0, 0), *DELTAS):
        px, py = x + dx, y + dy
        keep = (px >= 0) & (px < size) & (py >= 0) & (py < size)
        keep &= ((x != size // 2) | (y != size // 2)) & (
            (px != size // 2) | (py != size // 2)
        )
        a = before[py[keep], px[keep], ::3, ::3].astype(np.float32)
        b = after[y[keep], x[keep], ::3, ::3]
        errors.append((float(np.abs(a - b).mean()), (dx, dy)))
    errors.sort()
    if errors[0][0] > 12 or errors[1][0] - errors[0][0] < 0.2:
        raise ValueError("Ambiguous camera motion")
    return errors[0][1]


@dataclass(frozen=True)
class Click:
    epoch: int
    xy: tuple
    purpose: str


class Agent:
    def __init__(self, vision, planner, *, memory=True):
        self.vision, self.planner = vision, planner
        self.keep = memory
        self.lock = RLock()
        self.epoch = self.moves = self.rebuilds = self.rounds = 0
        self.input_id = 0
        self.desired = self.previous = self.cache = self.held = None
        self.cells = {}
        self.pos = (0, 0)
        self.ready = self.done = False
        self.cargo = 0

    def invalidate(self):
        self.epoch += 1
        self.held = None
        return self.epoch

    def interrupt(self):
        with self.lock:
            self.desired = None
            self.invalidate()
            self.input_id += 1
            return self.input_id

    @torch.no_grad()
    def instruct(self, embedding, token=None):
        with self.lock:
            if token is not None and token != self.input_id:
                return False
            self.input_id += 1
            self.invalidate()
            self.desired = None
            scores = self.planner.input_head(embedding).softmax(-1)
            kind = int(scores.argmax())
            if kind not in (3, 4) or float(scores[kind]) < 0.6:
                return False
            self.desired = kind - 3
            self.done = False
            return True

    @torch.no_grad()
    def see(self, rgb):
        with self.lock:
            if (
                not isinstance(rgb, np.ndarray)
                or rgb.dtype != np.uint8
                or rgb.shape != (240, 240, 3)
            ):
                self.ready = False
                self.invalidate()
                return False
            view = rgb.reshape(5, 48, 5, 48, 3).transpose(0, 2, 1, 3, 4).copy()
            # Periodic video frames shouldn't starve a pending action.
            if self.ready and np.array_equal(view, self.previous):
                return True
            self.ready = False
            self.invalidate()
            try:
                motion = register(self.previous, view)
            except ValueError:
                return False
            tiles = torch.from_numpy(view.reshape(-1, 48, 48, 3))
            kind, load, ports = self.vision.perceive(tiles)
            if (
                load.argmax(1).nonzero().flatten().tolist() != [12]
                or kind[12].argmax().item() == 0
                or load[12].softmax(0).max() < 0.8
            ):
                return False
            self.pos = shift(self.pos, motion)
            self.moves += int(motion != (0, 0))
            self.previous = view
            self.cargo = int(load[12].argmax())
            updated = self.cells.copy() if self.keep else {}
            for i, (role, edges) in enumerate(
                zip(kind.argmax(1).tolist(), (ports > 0).tolist())
            ):
                p = shift(self.pos, (i % 5 - 2, i // 5 - 2))
                if role:
                    updated[p] = (role, tuple(edges))
            if updated != self.cells:
                self.cache = None
                self.rebuilds += 1
            self.cells = updated
            self.ready = True
            return True

    def _build(self):
        # Unseen neighbors are hypotheses, never expanded until actually seen.
        frontier = {
            shift(p, d)
            for p, (_, ports) in self.cells.items()
            for d, yes in zip(DELTAS, ports)
            if yes and shift(p, d) not in self.cells
        }
        points = sorted(set(self.cells) | frontier)
        index = {p: i for i, p in enumerate(points)}
        links = torch.full((len(points), 4), -1, dtype=torch.long)
        goals = torch.zeros(4, len(points), 1, dtype=torch.bool)
        for p, (kind, ports) in self.cells.items():
            i = index[p]
            if kind >= 2:
                goals[kind - 2, i, 0] = True
            for k, d in enumerate(DELTAS):
                q = shift(p, d)
                if ports[k] and (q in frontier or self.cells[q][1][(k + 2) % 4]):
                    links[i, k] = index[q]
        for p in frontier:
            goals[3, index[p], 0] = True
        self.cache = [
            index,
            links.expand(4, -1, -1),
            goals,
            goals * self.planner.source,
            0,
        ]

    @torch.no_grad()
    def advance(self, before_publish=None):
        """Speculate one more hop on all known goals during a pending gesture."""
        with self.lock:
            if not self.ready or self.desired is None:
                return False
            if self.cache is None:
                self._build()
            epoch, field = self.epoch, self.cache
            index, edges, masks, h, depth = field
            if depth >= len(index):
                return False
        update = self.planner.step(edges, masks, h)
        if before_publish:
            before_publish()
        with self.lock:
            if epoch != self.epoch or field is not self.cache or field[3] is not h:
                return False
            self.rounds += 1
            field[3:] = update, depth + 1
            return True

    @torch.no_grad()
    def propose(self):
        with self.lock:
            if self.desired is None or not self.ready:
                return None
            place = self.cells[self.pos][0]
            decision = self.vision.subgoal(
                *map(torch.tensor, (self.desired, place, self.cargo))
            )
            goal = int(decision.argmax())
            self.done = goal == 4
            if self.done:
                return None
            if goal == 3:
                return Click(self.epoch, (120, 120), "interact")
            if self.cache is None:
                self._build()
            current, epoch, field = self.pos, self.epoch, self.cache
        index, edges, masks, h, depth = field
        here = index[current]
        # Continue the previous wave until a route is available, or until
        # propagation covers the whole observed component. No shortest-path call.
        branch = goal if masks[goal].any() else 3
        while True:
            score = self.planner.scores(edges, h)[branch, here]
            if float(score.max()) > 1e-6:
                break
            if depth >= len(index):
                if branch == 3:
                    return None
                branch = 3
                continue
            previous = h
            h = self.planner.step(edges, masks, h)
            depth += 1
            with self.lock:
                if (
                    epoch != self.epoch
                    or field is not self.cache
                    or field[3] is not previous
                ):
                    return None
                self.rounds += 1
                field[3:] = h, depth
        dx, dy = DELTAS[int(score.argmax())]
        return Click(
            epoch,
            (120 + dx * 48, 120 + dy * 48),
            "explore" if branch == 3 else "navigate",
        )

    def begin(self, action):
        with self.lock:
            if action is None or action.epoch != self.epoch or self.held is not None:
                return False
            self.held = action
            return True

    def commit(self, action):
        """Linearization point. Consumer applies the returned click immediately."""
        with self.lock:
            if action is None or self.held is not action or action.epoch != self.epoch:
                return None
            self.invalidate()
            self.ready = False  # must see actual pixels again, even if the click failed
            return action.xy


def load_models():
    vision = PixelModel().eval()
    vision.load_state_dict(load_file(OUT / "pixel.safetensors"))
    planner = Planner().eval()
    planner.load_state_dict(load_file(ROOT / "artifacts/routes/planner.safetensors"))
    return vision, planner
