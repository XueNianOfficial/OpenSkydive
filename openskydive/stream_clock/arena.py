"""Synthetic V2 arena. All schedules and training labels are private to the simulator.

V1 layout hashing, visual tiles and bounded pointer dynamics are reused unchanged.
Task changes are triggered by a successful pick and may coexist with a duration.
"""
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from openskydive.stream_policy import arena as base
from openskydive.stream_policy.arena import (
    ACTIONS, CANCEL, CELLS, COLORS, COLS, DOWN, HEIGHT, IGNORE, MOVE, ROWS, STRIDE,
    TILE, UP, WAIT, WIDTH, layout_fold, move_toward,
)

TASKS = ("stable", "swap", "revise", "invalid", "stop", "resume", "occlude")
STABLE, SWAP, REVISE, INVALID, STOP, RESUME, OCCLUDE = range(len(TASKS))
TRAIN_MS, DEV_MS = (80, 120, 160, 200), (90, 150, 190)
TRAIN_DT, DEV_DT = (16, 24, 32, 48), (14, 26, 38, 46)
T = 96
_TILES = base._TILES.copy()
_HOLD = {
    "train": ("按住至少{ms}毫秒再松开。", "至少按住{ms}毫秒。", "按住满{ms}毫秒再放。"),
    "dev": ("按住至少{ms}毫秒。", "至少等{ms}毫秒再松开。"),
}


@dataclass(frozen=True)
class Schedule(base.Schedule):
    hold_ms: np.ndarray  # [B], zero means no duration constraint

    def subset(self, indices):
        idx = np.atleast_1d(indices)
        return replace(self, **{k: getattr(self, k)[idx].copy()
                                for k in self.__dataclass_fields__ if k != "split"})

    @property
    def horizon(self):
        return self.dt_ms.shape[1]


def make_schedule(b: int, rng: np.random.Generator, *, split="train",
                  tasks: Sequence[str] | None = None, hold_ms=None, dt_choices=None,
                  near_fraction=.8, horizon=T):
    """Create fresh simulator schedules. Tests can override the clock and wording."""
    if b <= 0 or horizon <= 0 or split not in ("train", "dev", "test"):
        raise ValueError("bad schedule dimensions or split")
    if not 0 <= near_fraction <= 1:
        raise ValueError("invalid near fraction")
    if tasks is None:
        task = rng.choice(len(TASKS), b, p=[.30, .12, .15, .10, .09, .12, .12])
    elif len(tasks):
        task = np.array([TASKS.index(tasks[i % len(tasks)]) for i in range(b)], dtype=np.int64)
    else:
        raise ValueError("empty task list")
    if hold_ms is None:
        spans = TRAIN_MS if split == "train" else DEV_MS
        hold_ms = np.where(rng.random(b) < .70, rng.choice(spans, size=b), 0)
    hold = np.broadcast_to(np.asarray(hold_ms, dtype=np.int64), (b,)).copy()
    if np.any(hold < 0):
        raise ValueError("negative hold")
    delays = dt_choices if dt_choices is not None else (TRAIN_DT if split == "train" else DEV_DT)
    delays = np.asarray(delays, dtype=np.int64).reshape(-1)
    if len(delays) == 0 or np.any(delays <= 0):
        raise ValueError("positive intervals required")
    cells = base._layouts(rng, b, split)
    source, targets = cells[:, 0], cells[:, 1:5]
    near = base._distance(source[:, None], targets) <= 4
    nearby = np.where(near, rng.random(near.shape), -1).argmax(1)
    first = np.where((hold > 0) & (rng.random(b) < near_fraction), nearby,
                     rng.integers(4, size=b))
    second = (first + rng.integers(1, 4, size=b)) % 4
    span = base._distance(source, targets[np.arange(b), first])
    moves = (span + STRIDE - 1) // STRIDE
    lag = rng.integers(2, np.minimum(moves + 2, 5))
    pause = rng.integers(2, 7, size=b)
    dt = rng.choice(delays, (b, horizon))
    dt[:, 0] = 0
    wording = rng.integers(0, 12, size=(b, 4))
    return Schedule(split, cells[:, :5].copy(), cells[:, 5].copy(), first, second,
                    task, lag, pause, dt, wording, hold)


def _commands(plan):
    # External evaluators supply their own unseen text via Arena(commands=...).
    split = "train" if plan.split == "train" else "dev"
    words = base._PHRASES[split]
    start, event, resume = [], [], []
    for i, task in enumerate(plan.task):
        def pick(seq, n):
            return seq[plan.wording[i, n] % len(seq)]
        msg = pick(words["start"], 0).format(color=COLORS[plan.first[i]])
        if plan.hold_ms[i] > 0:
            msg += pick(_HOLD[split], 1).format(ms=plan.hold_ms[i])
        nxt = ""
        if task == REVISE:
            nxt = pick(words["revise"], 2).format(color=COLORS[plan.second[i]])
        elif task == STOP:
            nxt = pick(words["stop"], 2)
        elif task == RESUME:
            nxt = pick(words["pause"], 2)
        start.append(msg)
        event.append(nxt)
        resume.append(pick(words["resume"], 3) if task == RESUME else "")
    return tuple(np.array(x, dtype=object) for x in (start, event, resume))


def render_codes(codes, tiles=None):
    bank = _TILES if tiles is None else tiles
    pixels = bank[codes].reshape(-1, ROWS, COLS, TILE, TILE, 3)
    return pixels.transpose(0, 1, 3, 2, 4, 5).reshape(*codes.shape[:-1], HEIGHT, WIDTH, 3)


class Arena(base.Arena):
    """The application accepts any live target, including mistimed and incorrect drops."""

    def __init__(self, plan, *, commands=None, tiles=None):
        self.plan = p = plan
        self.tiles = tiles
        n = len(p)
        self.rows = np.arange(n)
        self.t = 0
        self.clock = p.dt_ms.cumsum(axis=1)
        self.cursor = p.cursor0.copy()
        self.source = p.objects[:, 0].copy()
        self.destinations = p.objects[:, 1:].copy()
        self.prev = np.full(n, WAIT, dtype=np.int64)
        self.live = np.ones(n, dtype=bool)
        for key in ("held", "canceled", "released"):
            setattr(self, key, np.zeros(n, dtype=bool))
        for key in ("down", "changed_at", "returned_at", "accepted"):
            setattr(self, key, np.full(n, -1, dtype=np.int64))
        self.held_from = np.zeros(n, dtype=np.int64)
        self.outcome = np.full(n, "timeout", dtype=object)
        phrases = _commands(p) if commands is None else commands
        self.start_text, self.event_text, self.return_text = [
            np.asarray(words, dtype=object).copy() for words in phrases]
        if any(words.shape != (n,) for words in (self.start_text, self.event_text, self.return_text)):
            raise ValueError("expected a start/event/resume string per episode")
        self._update()

    def _update(self):
        p = self.plan
        trigger = self.live & self.held & (self.t - self.down == p.event_lag)
        self.changed_at[trigger & (p.task != STABLE)] = self.t
        changed = self.changed_at >= 0
        swap = trigger & (p.task == SWAP)
        a, b = p.first[swap], p.second[swap]
        self.destinations[swap, a], self.destinations[swap, b] = (
            self.destinations[swap, b], self.destinations[swap, a])
        temporary = (p.task == RESUME) | (p.task == OCCLUDE)
        pending = changed & (self.t - self.changed_at < p.pause_steps)
        returned = self.live & temporary & changed & (self.t == self.changed_at + p.pause_steps)
        self.returned_at[returned] = self.t
        self.goal = np.where(changed & (p.task == REVISE), p.second, p.first)
        self.disabled = changed & (p.task == INVALID)
        self.stop = changed & (p.task == STOP)
        self.paused = pending & (p.task == RESUME)
        self.covered = pending & (p.task == OCCLUDE)
        self.dest = self.destinations[self.rows, self.goal]
        self.elapsed = np.where(self.held, self.clock[:, self.t] - self.held_from, 0)
        self.message = self.start_text.copy() if self.t == 0 else np.where(
            self.live & trigger, self.event_text, np.where(returned, self.return_text, ""))

    def observe(self):
        if self.t >= self.plan.horizon:
            raise RuntimeError("episode horizon exhausted")
        return (render_codes(self._codes(), self.tiles), self.message.tolist(),
                self.plan.dt_ms[:, self.t].copy(), self.prev.copy())

    def teacher(self):
        """Privileged behavior-cloning labels, never used in evaluation."""
        a = np.full(len(self.plan), MOVE, dtype=np.int64)
        a[~self.held & (self.cursor == self.source)] = DOWN
        at_dest = self.held & (self.cursor == self.dest)
        a[at_dest] = UP
        a[at_dest & (self.elapsed < self.plan.hold_ms)] = WAIT
        a[self.disabled | self.stop] = CANCEL
        a[self.paused | self.covered | ~self.live] = WAIT
        return a, np.where(a == MOVE, np.where(self.held, self.dest, self.source), IGNORE)

    def step(self, action, target):
        if self.t >= self.plan.horizon:
            raise RuntimeError("episode horizon exhausted")
        a, z = np.asarray(action), np.asarray(target)
        if any(x.shape != self.live.shape or not np.issubdtype(x.dtype, np.integer) for x in (a, z)):
            raise ValueError("expected one integer action and one target per episode")
        if (self.live & ((a < WAIT) | (a > CANCEL))).any():
            raise ValueError("unknown action")
        moving = self.live & (a == MOVE)
        if (moving & ((z < 0) | (z >= CELLS))).any():
            raise ValueError("move target outside board")
        self.prev = np.where(self.live, a, self.prev)
        nxt = move_toward(self.cursor, np.where(moving, z, self.cursor))
        self.cursor[moving] = nxt[moving]
        press = self.live & (a == DOWN)
        pick = press & ~self.held & (self.cursor == self.source)
        bad_press = press & ~pick
        self.down[pick] = self.t
        self.held_from[pick] = self.clock[pick, self.t]
        self.held[press] = True
        up, cancel = self.live & (a == UP), self.live & (a == CANCEL)
        self.canceled[cancel & self.held] = True
        self.released[up & self.held] = True
        inside = self.destinations == self.cursor[:, None]
        accepted = up & self.held & inside.any(1) & ~self.covered
        accepted &= ~(self.disabled & (self.cursor == self.dest))
        self.accepted[accepted] = inside[accepted].argmax(1)
        self.outcome[bad_press] = "invalid_down"
        self.outcome[up] = "rejected"
        self.outcome[accepted] = "accepted"
        self.outcome[cancel] = "cancel_without_pick"
        self.outcome[self.canceled] = "canceled"
        self.held[up | cancel] = False
        self.live &= ~(up | cancel | bad_press)
        self.t += 1
        if self.t < self.plan.horizon:
            self._update()


def demonstrations(plan):
    """Return teacher trajectories, omitting only the shared post-terminal suffix."""
    if plan.split not in ("train", "dev"):
        raise ValueError("no test demonstrations")
    env = Arena(plan)
    batch, length = len(plan), plan.horizon
    cells = np.empty((batch, length, CELLS), dtype=np.uint8)
    text = np.empty((batch, length), dtype=object)
    names = ("prev_action", "action", "target", "held", "goal", "source", "destination",
             "cursor", "request_ms", "elapsed_ms")
    y = {k: np.empty((batch, length), dtype=np.int64) for k in names}
    valid = np.zeros((batch, length), dtype=bool)
    for t in range(length):
        if not env.live.any():
            break
        valid[:, t] = env.live
        cells[:, t] = env._codes()
        text[:, t] = env.message
        action, target = env.teacher()
        dest = np.where(env.disabled | env.covered, IGNORE, env.dest)
        for name, arr in zip(names, (env.prev, action, target, env.held, env.goal, env.source,
                                     dest, env.cursor, plan.hold_ms, env.elapsed), strict=True):
            y[name][:, t] = arr
        env.step(action, target)
    if env.live.any() or env.held.any():
        raise RuntimeError("expert timed out or left an input down")
    end = env.t
    return dict(rgb=render_codes(cells[:, :end]), text=text[:, :end].tolist(),
                dt_ms=plan.dt_ms[:, :end].copy(), valid=valid[:, :end].copy(),
                **{k: v[:, :end].copy() for k, v in y.items()})


def demo_batch(b, rng, *, split="train", tasks=None, **kwargs):
    return demonstrations(make_schedule(b, rng, split=split, tasks=tasks, **kwargs))
