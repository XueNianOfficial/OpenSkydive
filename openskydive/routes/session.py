"""Interruptible planner and two-phase, simulated pointer actuator. No OS input."""
from dataclasses import dataclass
from threading import RLock
import torch
from .model import Memory
from ..scene import LAYOUTS, NO_POINTER


@dataclass(frozen=True)
class Move:
    version: int
    frame: int
    origin: int
    layout: int
    slot: int


class Session:
    """A single consumer updates state. Other threads can submit events at any time."""
    def __init__(self, model, slots, edges, start, trace=False, parallel_goals=True):
        self.model, self.slots = model, slots
        self.lock = RLock()
        self.memory = Memory()
        self.parallel_goals = parallel_goals
        self.input_id = 0
        self.paused = False
        self.goals = ()
        self.pos, self.pointer = start, NO_POINTER
        self.frame = self.version = self.depth = self.ticks = 0
        self.held = self.state = self.choices = None
        self.edges = torch.tensor([edges], dtype=torch.long)
        self.rejected = self.stale_updates = 0
        self.log = [] if trace else None

    def note(self, event, **fields):
        if self.log is not None:
            self.log.append(dict(event=event, version=self.version, frame=self.frame,
                                 node=self.pos, goal=self.memory.goal, depth=self.depth, **fields))

    def _invalidate(self, reset=False):
        self.version += 1
        self.held = None
        # Advance all already-bound alternatives in one batch. A language
        # correction can select a different readout without erasing previous
        # propagation. A changed map, however, invalidates all route estimates.
        goals = ()
        if self.memory.goal is not None:
            goals = (tuple(g for g in self.memory.selected if g is not None)
                     if self.parallel_goals else (self.memory.goal,))
        if not reset and goals == self.goals and self.state is not None:
            self.note("reuse", branches=len(goals))
            return
        self.goals = goals
        self.state = self.choices = None
        self.depth = 0
        if goals:
            self.mask, self.state = self.model.seed(self.edges, torch.tensor(goals))

    def interrupt(self):
        """Freeze immediately on raw input; don't wait for the encoder."""
        with self.lock:
            self.version += 1
            self.input_id += 1
            self.held = None
            self.paused = True
            self.note("interrupt")
            return self.input_id

    @torch.no_grad()
    def instruct(self, text, node=None, forget=False, token=None):
        with self.lock:
            if token is not None and token != self.input_id:
                self.note("drop_input", old_version=token)
                return False
            # The lock excludes commits until the input adapter has consumed
            # the correction. Fail closed on an invalid event.
            self.input_id += 1
            self.paused = True
            self.held = None
            event = int(self.model.input_head(text).argmax())
            current = Memory() if forget else self.memory
            self.memory = current.event(event, node)
            self._invalidate()
            self.paused = False
            self.note("instruction", kind=event, selection=node)
            return True

    @torch.no_grad()
    def pickup(self):
        with self.lock:
            self.memory = self.memory.receipt(self.pos)
            self._invalidate()
            self.note("pickup")

    @torch.no_grad()
    def observe_map(self, edges):
        with self.lock:
            self.edges = torch.tensor([edges], dtype=torch.long)
            self._invalidate(reset=True)
            self.note("map_changed")

    @torch.no_grad()
    def advance(self, before_publish=None):
        # Do not hold the lock during neural computation. An intervening
        # correction invalidates the result, even if the GPU/CPU work finished.
        with self.lock:
            if self.paused or self.state is None:
                return False
            version, h, mask = self.version, self.state, self.mask
            edges = self.edges.expand(len(self.goals), -1, -1)
        next_h = self.model.step(edges, mask, h)
        scores = self.model.scores(edges, next_h)
        if before_publish:
            before_publish()
        with self.lock:
            if self.paused or self.version != version or self.state is not h:
                self.stale_updates += 1
                self.note("drop_state", old_version=version)
                return False
            self.state, self.choices = next_h, scores
            self.depth += 1
            self.ticks += 1
            self.note("think")
            return True

    def propose(self, layout, limit=None):
        limit = len(self.edges[0]) if limit is None else limit
        for _ in range(limit+1):
            with self.lock:
                if self.paused or self.memory.goal == self.pos or self.state is None:
                    return None
                if self.choices is not None:
                    branch = self.goals.index(self.memory.goal)
                    score, color = self.choices[branch, self.pos].max(0)
                    if score.item() > 1e-6:
                        key = self.version, self.frame, self.pos
                        pointer = self.pointer
                        break
                if self.depth >= limit:
                    return None
            if not self.advance():
                return None
        else:
            return None
        # Live vision can take tens of milliseconds. Do not block new input.
        slot = int(self.slots[layout, pointer, color])
        if slot < 0:
            return None
        return Move(*key, layout, slot)

    def begin(self, move):
        with self.lock:
            if (self.paused or self.held is not None or move.version != self.version or
                    move.frame != self.frame or move.origin != self.pos):
                return False
            self.held = move
            self.pointer = move.slot
            self.note("pointer_down", slot=move.slot, layout=move.layout)
            return True

    def finish(self, move, screen_layout, actual_edges):
        with self.lock:
            # Only the selected on-screen button determines the actual outcome.
            if (move is not self.held or move.version != self.version or
                    move.frame != self.frame or move.origin != self.pos or
                    move.layout != screen_layout):
                if move is self.held:
                    self.held = None
                self.rejected += 1
                self.note("drop_move", old_version=move.version)
                return False
            self.held = None
            color = LAYOUTS[screen_layout][move.slot]
            nxt = actual_edges[self.pos][color]
            if nxt < 0:
                self.note("blocked")
                return False
            self.pos = nxt
            self.frame += 1
            self.note("commit", source=move.origin, slot=move.slot, color=color)
            return True
