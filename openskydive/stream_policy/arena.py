"""Closed-loop, pixel-only drag-and-drop tasks for an incremental policy.

Only pixels, an incremental Chinese message, dt and the preceding command
are observations. Position arrays and teacher outputs are privileged labels.
No OS or browser input. All clock values are simulated integer milliseconds.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

WAIT, MOVE, DOWN, UP, CANCEL = range(5)
ACTIONS = ("wait", "move", "down", "up", "cancel")
TASKS = ("stable", "swap", "revise", "invalid", "stop", "resume", "timed", "occlude")
STABLE, SWAP, REVISE, INVALID, STOP, RESUME, TIMED, OCCLUDE = range(len(TASKS))
COLORS = ("红", "绿", "蓝", "紫")
T = 24
COLS, ROWS, TILE = 12, 8, 8
HEIGHT, WIDTH = ROWS * TILE, COLS * TILE
CELLS = COLS * ROWS
STRIDE = 2
HOLD_MS = 120
IGNORE = -100

TRAIN_PHRASES = {
    "start": ("把橙色方块拖到{color}色目标。", "请将橙色块放到{color}色框里。",
              "拖动方块，放进{color}色框。", "把方块移到{color}色位置。"),
    "hold": ("按住至少120毫秒再松开。", "至少按住120毫秒。", "按住满120毫秒再放。"),
    "revise": ("改放到{color}色目标。", "换到{color}色框。", "改拖到{color}色位置。"),
    "stop": ("停下，取消拖动。", "取消这次拖动。", "停止，别放下。"),
    "pause": ("先按住别动，等我说继续。", "暂停拖动，别松开。", "先停一下，保持按住。"),
    "resume": ("继续。", "接着拖动。", "继续原任务。"),
}
_PHRASES = {
    "train": TRAIN_PHRASES,
    "dev": {
        "start": ("请把方块拖到{color}色框。", "将橙色方块放到{color}色目标。"),
        "hold": ("按住至少120毫秒。",),
        "revise": ("改放进{color}色框。",),
        "stop": ("停下，取消。",),
        "pause": ("暂停，别松开。",),
        "resume": ("继续拖动。",),
    },
    "test": {
        "start": ("请把橙色方块移到{color}色框里。", "拖动橙色块，放到{color}色位置。"),
        "hold": ("至少按住120毫秒再放。",),
        "revise": ("换到{color}色目标。", "改拖到{color}色框里。"),
        "stop": ("停止，取消这次拖动。", "取消，别放下。"),
        "pause": ("先暂停，保持按住。", "先按住别动，别松开。"),
        "resume": ("接着拖。", "继续拖。"),
    },
}
_DELAYS = {"train": (16, 32, 48), "dev": (14, 30, 46), "test": (12, 24, 40, 52)}
_FOLDS = {"train": tuple(range(12)), "dev": (12, 13), "test": (14, 15)}


def layout_fold(objects: np.ndarray) -> np.ndarray:
    """Assign the unordered five physical positions to a single split."""
    ordered = np.sort(np.asarray(objects, dtype=np.int64), axis=-1)
    if ordered.shape[-1] != 5:
        raise ValueError("a board has a source and four targets")
    key = ordered @ np.array([CELLS ** i for i in range(5)], dtype=np.int64)
    key ^= key >> 15
    key *= 2654431
    key ^= key >> 19
    return key % 16


def _distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum(abs(a // COLS - b // COLS), abs(a % COLS - b % COLS))


def _layouts(rng: np.random.Generator, n: int, split: str) -> np.ndarray:
    out = np.empty((n, 6), dtype=np.int64)
    i = 0
    while i < n:
        size = max(64, (n - i) * (7 if split == "train" else 40))
        cells = rng.integers(CELLS, size=(size, 6), dtype=np.int64)
        objects = cells[:, :5]
        d = _distance(objects[:, :1], objects[:, 1:])
        good = (d >= 3).all(1) & (d <= 4).any(1)
        good &= (np.diff(np.sort(cells, axis=1), axis=1) > 0).all(1)
        good &= np.isin(layout_fold(objects), _FOLDS[split])
        chosen = cells[good][:(n - i)]
        out[i:i + len(chosen)] = chosen
        i += len(chosen)
    return out


@dataclass(frozen=True)
class Schedule:
    """Private simulator configuration. Never give this object to the policy."""

    split: str
    objects: np.ndarray  # source, then one position per colour
    cursor0: np.ndarray
    first: np.ndarray
    second: np.ndarray
    task: np.ndarray
    event_lag: np.ndarray
    pause_steps: np.ndarray
    dt_ms: np.ndarray
    wording: np.ndarray

    def __len__(self) -> int:
        return len(self.task)

    def subset(self, indices: np.ndarray) -> Schedule:
        return Schedule(self.split, *(getattr(self, k)[indices].copy()
                        for k in self.__dataclass_fields__ if k != "split"))


def make_schedule(b: int, rng: np.random.Generator, *, split: str = "train",
                  tasks: Sequence[str] | None = None) -> Schedule:
    if b <= 0 or split not in _PHRASES:
        raise ValueError("expected a positive batch size and a known split")
    if tasks is None:
        task = rng.integers(len(TASKS), size=b)
    else:
        if not len(tasks):
            raise ValueError("pass at least one task")
        task = np.array([TASKS.index(tasks[i % len(tasks)]) for i in range(b)])
    layout = _layouts(rng, b, split)
    source, targets = layout[:, 0], layout[:, 1:5]
    first = rng.integers(4, size=b)
    # Include near timed drops so that a fixed number of steps cannot
    # reliably satisfy the timer at the first valid release opportunity.
    near = _distance(source[:, None], targets) <= 4
    nearby = np.argmax(np.where(near, rng.random(near.shape), -1), axis=1)
    first = np.where((task == TIMED) & (rng.random(b) < 0.8), nearby, first)
    second = (first + rng.integers(1, 4, size=b)) % 4
    span = _distance(source, targets[np.arange(b), first])
    moves = (span + STRIDE - 1) // STRIDE
    # One or more moves happen before the update. Perturbations are tied
    # to a successful pick, never to a future inference or image read.
    lag = rng.integers(2, np.minimum(moves + 2, 5))
    duration = rng.integers(2, 7, size=b)
    dt_ms = rng.choice(_DELAYS[split], size=(b, T)).astype(np.int64)
    dt_ms[:, 0] = 0
    return Schedule(split, layout[:, :5].copy(), layout[:, 5].copy(), first, second,
                    task, lag, duration, dt_ms, rng.integers(0, 12, size=(b, 4)))


def _templates() -> np.ndarray:
    """Each cell is an 8 px tile. The dragged piece follows the pointer."""
    # 0 empty / 1 source / 2..5 colour / 6 disabled / 7 temporarily covered
    tiles = np.zeros((8, 8, 8, 3), dtype=np.uint8)
    tiles[:] = [26, 31, 42]
    tiles[:, 1:, 1:] = [33, 40, 53]
    tiles[1, 1:7, 1:7] = [249, 149, 46]
    tiles[1, 2:4, 2:4] = [255, 204, 100]
    for i, rgb in enumerate(((233, 57, 76), (48, 213, 108), (45, 141, 255), (175, 82, 240))):
        tiles[2 + i, 1:7, 1:7] = rgb
        tiles[2 + i, 3:5, 3:5] = [33, 40, 53]
    tiles[6, 1:7, 1:7] = [67, 75, 87]
    for i in range(1, 7):
        tiles[6, i, i] = tiles[6, i, 7 - i] = [212, 213, 218]
    tiles[7, 1:7, 1:7] = [75, 88, 108]
    tiles[7, 2:7:2, 1:7] = [138, 155, 176]
    pointed = tiles.copy()
    pointed[:, :2, :2] = pointed[:, 6:, 6:] = 250
    pointed[:, :2, 6:] = pointed[:, 6:, :2] = 250
    dragged = pointed.copy()
    dragged[:, 2:6, 2:6] = [249, 149, 46]
    dragged[:, 3:5, 3:5] = [255, 211, 143]
    return np.concatenate((tiles, pointed, dragged), axis=0)


_TILES = _templates()


def render_codes(codes: np.ndarray) -> np.ndarray:
    """Rasterize visible tiles. Never pass the codes to a policy."""
    shape = codes.shape[:-1]
    tiles = _TILES[codes].reshape(-1, ROWS, COLS, TILE, TILE, 3)
    return tiles.transpose(0, 1, 3, 2, 4, 5).reshape(*shape, HEIGHT, WIDTH, 3)


def _commands(plan: Schedule) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    words = _PHRASES[plan.split]

    def get(key: str, i: int, n: int) -> str:
        forms = words[key]
        return forms[plan.wording[i, n] % len(forms)]

    start, update, resume = [], [], []
    for i, task in enumerate(plan.task):
        text = get("start", i, 0).format(color=COLORS[plan.first[i]])
        if task == TIMED:
            text += get("hold", i, 1)
        first_event = ""
        if task == REVISE:
            first_event = get("revise", i, 2).format(color=COLORS[plan.second[i]])
        elif task == STOP:
            first_event = get("stop", i, 2)
        elif task == RESUME:
            first_event = get("pause", i, 2)
        start.append(text)
        update.append(first_event)
        resume.append(get("resume", i, 3) if task == RESUME else "")
    return tuple(np.asarray(row, dtype=object) for row in (start, update, resume))


def move_toward(cursor: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Move a pointer by up to STRIDE cells per axis."""
    dx = np.clip(target % COLS - cursor % COLS, -STRIDE, STRIDE)
    dy = np.clip(target // COLS - cursor // COLS, -STRIDE, STRIDE)
    return cursor + dx + COLS * dy


class Arena:
    """Batched synthetic application. All mutations follow commands actually issued.

    The application permits drops on ANY active target. It never checks which
    one the user wanted before accepting. A separate scorer evaluates intent.
    """

    def __init__(self, plan: Schedule):
        self.plan = plan
        n = len(plan)
        self.rows = np.arange(n)
        self.t = 0
        self.clock = plan.dt_ms.cumsum(axis=1)
        self.cursor = plan.cursor0.copy()
        self.source = plan.objects[:, 0].copy()
        self.destinations = plan.objects[:, 1:].copy()
        self.prev = np.full(n, WAIT, dtype=np.int64)
        self.live = np.ones(n, dtype=bool)
        self.held = np.zeros(n, dtype=bool)
        self.down = np.full(n, -1, dtype=np.int64)
        self.held_from = np.zeros(n, dtype=np.int64)
        self.changed_at = np.full(n, -1, dtype=np.int64)
        self.returned_at = np.full(n, -1, dtype=np.int64)
        self.accepted = np.full(n, -1, dtype=np.int64)
        self.canceled = np.zeros(n, dtype=bool)
        self.released = np.zeros(n, dtype=bool)
        self.outcome = np.full(n, "timeout", dtype=object)
        self.start_text, self.event_text, self.return_text = _commands(plan)
        self._update()

    def _update(self):
        p = self.plan
        step = self.t - self.down
        trigger = self.live & self.held & (step == p.event_lag)
        self.changed_at[trigger & (p.task != STABLE) & (p.task != TIMED)] = self.t
        changed = self.changed_at >= 0
        swap = trigger & (p.task == SWAP)
        a, b = p.first[swap], p.second[swap]
        self.destinations[swap, a], self.destinations[swap, b] = (
            self.destinations[swap, b], self.destinations[swap, a])
        pending = changed & (self.t - self.changed_at < p.pause_steps)
        temporary = (p.task == RESUME) | (p.task == OCCLUDE)
        returned = self.live & changed & temporary & (self.t == self.changed_at + p.pause_steps)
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

    def _codes(self) -> np.ndarray:
        board = np.zeros((len(self.plan), CELLS), dtype=np.uint8)
        board[self.rows[:, None], self.destinations] = np.where(
            self.covered[:, None], 7, np.arange(2, 6))
        board[self.disabled, self.dest[self.disabled]] = 6
        board[~self.held, self.source[~self.held]] = 1
        board[self.rows, self.cursor] += np.where(self.held, 16, 8).astype(np.uint8)
        return board

    def observe(self) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
        if self.t >= T:
            raise RuntimeError("episode horizon exhausted")
        return (render_codes(self._codes()), self.message.tolist(),
                self.plan.dt_ms[:, self.t].copy(), self.prev.copy())

    def teacher(self) -> tuple[np.ndarray, np.ndarray]:
        """Training labels only. This function is never called during evaluation."""
        action = np.full(len(self.plan), MOVE, dtype=np.int64)
        action[~self.held & (self.cursor == self.source)] = DOWN
        at_dest = self.held & (self.cursor == self.dest)
        action[at_dest] = UP
        action[at_dest & (self.plan.task == TIMED) & (self.elapsed < HOLD_MS)] = WAIT
        action[self.disabled | self.stop] = CANCEL
        action[self.paused | self.covered | ~self.live] = WAIT
        aim = np.where(self.held, self.dest, self.source)
        return action, np.where(action == MOVE, aim, IGNORE)

    def step(self, action: np.ndarray, target: np.ndarray) -> None:
        if self.t >= T:
            raise RuntimeError("episode horizon exhausted")
        a, z = np.asarray(action), np.asarray(target)
        if a.shape != self.live.shape or z.shape != a.shape or any(
            not np.issubdtype(x.dtype, np.integer) for x in (a, z)
        ):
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
        # The synthetic pointer is held even if pressed outside the piece.
        self.held[press] = True
        up = self.live & (a == UP)
        cancel = self.live & (a == CANCEL)
        self.canceled[cancel & self.held] = True
        self.released[up & self.held] = True
        inside = self.destinations == self.cursor[:, None]
        accepted = up & self.held & inside.any(1) & ~self.covered
        accepted &= ~(self.disabled & (self.cursor == self.dest))
        self.accepted[accepted] = np.argmax(inside[accepted], axis=1)
        self.outcome[bad_press] = "invalid_down"
        self.outcome[up] = "rejected"  # includes unmatched release
        self.outcome[accepted] = "accepted"
        self.outcome[cancel] = "cancel_without_pick"
        self.outcome[self.canceled] = "canceled"
        self.held[up | cancel] = False
        self.live &= ~(up | cancel | bad_press)
        self.t += 1
        if self.t < T:
            self._update()


def demonstrations(plan: Schedule) -> dict:
    """Generate supervised examples. Only the first four entries are inputs."""
    env = Arena(plan)
    b = len(plan)
    cells = np.zeros((b, T, CELLS), dtype=np.uint8)
    text = np.full((b, T), "", dtype=object)
    names = ("prev_action", "action", "target", "held", "goal", "source", "destination", "cursor")
    labels = {key: np.full((b, T), IGNORE, dtype=np.int64) for key in names}
    valid = np.zeros((b, T), dtype=bool)
    labels["action"].fill(WAIT)
    labels["prev_action"].fill(WAIT)
    for t in range(T):
        if not env.live.any():
            break
        valid[:, t] = env.live
        cells[:, t] = env._codes()
        text[:, t] = env.message
        act, aim = env.teacher()
        labels["prev_action"][:, t] = env.prev
        labels["action"][:, t] = act
        labels["target"][:, t] = aim
        labels["held"][:, t] = env.held
        labels["goal"][:, t] = env.goal
        labels["source"][:, t] = env.source
        labels["destination"][:, t] = np.where(env.disabled | env.covered, IGNORE, env.dest)
        labels["cursor"][:, t] = env.cursor
        env.step(act, aim)
    if env.live.any() or env.held.any():
        raise RuntimeError("the expert must terminate and release before the deadline")
    return dict(rgb=render_codes(cells), text=text.tolist(), dt_ms=plan.dt_ms.copy(),
                **labels, valid=valid)


def demo_batch(b: int, rng: np.random.Generator, *, split: str = "train",
               tasks: Sequence[str] | None = None) -> dict:
    if split not in ("train", "dev"):
        raise ValueError("demonstration batches are restricted to train/dev")
    return demonstrations(make_schedule(b, rng, split=split, tasks=tasks))

