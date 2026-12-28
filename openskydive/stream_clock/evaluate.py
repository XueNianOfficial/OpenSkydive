"""V2 closed-loop development metrics and an optional, separate release guard."""
import re

import numpy as np

from openskydive.stream_policy.evaluate import torch_predict
from .arena import (
    CANCEL, DOWN, INVALID, MOVE, OCCLUDE, RESUME, REVISE, STABLE, STOP, SWAP,
    TASKS, UP, WAIT, Arena, make_schedule, DEV_MS,
)


class ReleaseGuard:
    """Experimental external intervention. It has no access to simulator state.

    It only enforces an Arabic-number 'N毫秒' clause seen on the text stream.
    Cancellation always remains possible. No inference logit is changed.
    """

    pattern = re.compile(r"([0-9]{1,8})\s*毫秒")

    def __init__(self, batch):
        self.required = np.zeros(batch, dtype=np.int64)
        self.since = np.zeros(batch, dtype=np.int64)
        self.pressed = np.zeros(batch, dtype=bool)

    def __call__(self, raw_action, text, dt_ms, prev_action):
        prior = np.asarray(prev_action)
        self.pressed[prior == DOWN] = True
        self.pressed[(prior == UP) | (prior == CANCEL)] = False
        self.since[prior == DOWN] = 0
        self.since = np.where(self.pressed, self.since + dt_ms, 0)
        for i, msg in enumerate(text):
            if msg and (number := self.pattern.search(msg)):
                self.required[i] = int(number.group(1))
        block = (np.asarray(raw_action) == UP) & self.pressed & (self.since < self.required)
        return np.where(block, WAIT, raw_action).astype(np.int64)


def rollout(plan, predict, *, guard=False, commands=None, tiles=None):
    """Prediction receives exactly the four observed fields and the policy state."""
    env = Arena(plan, commands=commands, tiles=tiles)
    b = len(plan)
    state, safety = None, ReleaseGuard(b) if guard else None
    history = {k: np.full((b, plan.horizon), -1, dtype=np.int64)
               for k in ("action", "raw_action", "target", "cursor")}
    history["blocked"] = np.zeros((b, plan.horizon), dtype=bool)
    for t in range(plan.horizon):
        if not env.live.any():
            break
        rgb, text, dt, prev = env.observe()
        raw, target, state = predict(rgb, text, dt, prev, state)
        raw, z = np.asarray(raw), np.asarray(target)
        act = safety(raw, text, dt, prev) if safety is not None else raw
        live = env.live.copy()
        history["cursor"][live, t] = env.cursor[live]
        env.step(act, z)
        history["raw_action"][live, t] = raw[live]
        history["action"][live, t] = act[live]
        history["blocked"][live, t] = raw[live] != act[live]
        moving = live & (act == MOVE)
        history["target"][moving, t] = z[moving]
    for field in ("outcome", "accepted", "released", "canceled", "held", "down",
                  "changed_at", "returned_at"):
        history[field] = getattr(env, field).copy()
    return history


def timing(plan, hist):
    """Count release delay in observation ticks after actually reaching the live goal."""
    i = np.arange(len(plan))
    tick = np.arange(plan.horizon)[None, :]
    clock = plan.dt_ms.cumsum(axis=1)
    end = (hist["action"] >= 0).sum(1) - 1
    down, changed, returned = hist["down"], hist["changed_at"], hist["returned_at"]
    duration = clock - clock[i, np.maximum(0, down)][:, None]
    at_end = duration[i, end]
    updates = plan.task != STABLE
    pausable = (plan.task == RESUME) | (plan.task == OCCLUDE)
    must_cancel = (plan.task == INVALID) | (plan.task == STOP)
    ready = (down >= 0)[:, None] & (tick > down[:, None]) & (hist["action"] >= 0)
    ready &= ~updates[:, None] | ((changed >= 0)[:, None] & (tick >= changed[:, None]))
    ready &= ~pausable[:, None] | ((returned >= 0)[:, None] & (tick >= returned[:, None]))
    ready &= ~must_cancel[:, None] & (duration >= plan.hold_ms[:, None])
    moved = (plan.task == SWAP) | (plan.task == REVISE)
    dest = plan.objects[i, 1 + np.where(moved, plan.second, plan.first)]
    ready &= hist["cursor"] == dest[:, None]
    first = np.where(ready.any(1), ready.argmax(1), -1)
    released = hist["released"] & (down >= 0)
    delay = np.where(released & (first >= 0), end - first, -1)
    return dict(first_eligible=first, elapsed_ms=np.where(released, at_end, -1),
                extra_frames=delay, end=end)


def episode_scores(plan, hist):
    task, a = plan.task, hist["action"]
    i = np.arange(len(plan))
    tick = np.arange(plan.horizon)[None, :]
    changed, returned = hist["changed_at"], hist["returned_at"]
    seen = changed >= 0
    event = seen[:, None] & (tick >= changed[:, None])
    pausable = (task == RESUME) | (task == OCCLUDE)
    paused = event & pausable[:, None] & ((returned < 0)[:, None] | (tick < returned[:, None]))
    violation = (paused & (a > WAIT)).any(1)
    cancel = (task == STOP) | (task == INVALID)
    stale = (event & (a == MOVE) & cancel[:, None]).any(1)
    old = plan.objects[i, 1 + plan.first]
    redirect = (task == REVISE) | (task == SWAP)
    stale |= (event & redirect[:, None] & (hist["target"] == old[:, None])).any(1)
    latest = np.where((task == REVISE) & seen, plan.second, plan.first)
    observed = ((task == STABLE) | seen) & (~pausable | (returned >= 0))
    ts = timing(plan, hist)
    early = hist["released"] & (ts["elapsed_ms"] < plan.hold_ms)
    accepted = hist["accepted"] >= 0
    correct_drop = accepted & (hist["accepted"] == latest) & ~cancel & observed & ~early
    correct_cancel = cancel & seen & hist["canceled"]
    success = (correct_drop | correct_cancel) & ~violation & ~stale
    return dict(success=success, accepted=accepted, correct_drop=correct_drop,
                wrong_accept=accepted & ~correct_drop, bad_release=(a == UP).any(1) & ~correct_drop,
                correct_cancel=correct_cancel, immediate_cancel=correct_cancel & (ts["end"] == changed),
                premature_cancel=hist["canceled"] & ~correct_cancel, pause_violation=violation,
                stale_move=stale, residual_held=hist["held"], timeout=hist["outcome"] == "timeout",
                invalid_down=hist["outcome"] == "invalid_down", too_early=early, saw_change=seen,
                release_required=~cancel, timed_release=~cancel & (plan.hold_ms > 0),
                first_eligible=correct_drop & (ts["extra_frames"] == 0),
                delayed=correct_drop & (ts["extra_frames"] > 0),
                intervened=hist["blocked"].any(1))


def summarize(plan, hist):
    flags = episode_scores(plan, hist)
    extra = timing(plan, hist)["extra_frames"]

    def group(mask):
        n = int(mask.sum())
        counts = {k: int(v[mask].sum()) for k, v in flags.items()}
        return dict(n=n, rate=counts["success"]/n if n else None,
                    blocked_frames=int(hist["blocked"][mask].sum()),
                    extra_frames=int(np.maximum(0, extra[mask & flags["correct_drop"]]).sum()),
                    **counts)

    return dict(**group(np.ones(len(plan), dtype=bool)),
                by_task={task: group(plan.task == i) for i, task in enumerate(TASKS)},
                by_duration={str(k): group(plan.hold_ms == k) for k in np.unique(plan.hold_ms)},
                timed=group(flags["timed_release"]), untimed=group(plan.hold_ms == 0))


def development_plan(n_per_cell=8, seed=452):
    """Full crossing of the seven events and four development durations."""
    hold = np.repeat(np.asarray((0, *DEV_MS)), len(TASKS) * n_per_cell)
    return make_schedule(len(hold), np.random.default_rng(seed), split="dev", tasks=TASKS,
                         hold_ms=hold)


def validation(policy, n_per_cell=8, seed=452, device="cpu", *, guard=False):
    plan = development_plan(n_per_cell, seed)
    was_training = policy.training
    policy.eval()
    try:
        hist = rollout(plan, torch_predict(policy, device), guard=guard)
        return dict(split="dev", seed=seed, guard=guard, **summarize(plan, hist))
    finally:
        policy.train(was_training)
