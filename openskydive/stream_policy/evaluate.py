"""Closed-loop development metrics for the synthetic stream policy.

Only call the policy with rendered pixels, an incremental text update, elapsed
simulation time and the preceding action *actually requested by this policy*.
There is no action mask, target substitution or automatic release before scoring.
"""
from __future__ import annotations

import numpy as np

from .arena import (
    ACTIONS, CANCEL, CELLS, HOLD_MS, INVALID, MOVE, OCCLUDE, REVISE, RESUME,
    STABLE, STOP, SWAP, T, TASKS, TIMED, UP, WAIT, Arena, Schedule, make_schedule,
)

MODES = ("full", "delay_updates", "drop_updates", "no_clock", "no_state", "no_pixels")


def rollout(plan: Schedule, predict, *, mode="full") -> dict:
    """Drive a NumPy callback. The callback receives no labels or arena reference."""
    if mode not in MODES:
        raise ValueError("unknown intervention")
    env = Arena(plan)
    b = len(plan)
    history = {field: np.full((b, T), -1, dtype=np.int64)
               for field in ("action", "target", "cursor")}
    queued = [""] * b
    state = None
    for t in range(T):
        if not env.live.any():
            break
        rgb, text, dt, prev = env.observe()
        if mode == "delay_updates" and t:
            text, queued = queued, text
        if mode == "drop_updates" and t:
            text = [""] * b
        if mode == "no_clock":
            dt.fill(32 if t else 0)
        if mode == "no_pixels":
            rgb.fill(0)
        if mode == "no_state":
            state = None
        a, z, state = predict(rgb, text, dt, prev, state)
        a, z = np.asarray(a), np.asarray(z)
        live = env.live.copy()
        history["cursor"][live, t] = env.cursor[live]
        env.step(a, z)
        history["action"][live, t] = a[live]
        move = live & (a == MOVE)
        history["target"][move, t] = z[move]
    for field in ("outcome", "accepted", "released", "canceled", "held", "down",
                  "changed_at", "returned_at"):
        history[field] = getattr(env, field).copy()
    return history


def episode_scores(plan: Schedule, hist: dict) -> dict[str, np.ndarray]:
    """Separate application acceptance, user intent, safety and finished tasks."""
    n = len(plan)
    task = plan.task
    actions = hist["action"]
    length = (actions >= 0).sum(axis=1)
    end = length - 1
    i = np.arange(n)
    ticks = np.arange(T)[None, :]
    clock = plan.dt_ms.cumsum(axis=1)
    down = hist["down"]
    changed = hist["changed_at"]
    returned = hist["returned_at"]
    event = (changed >= 0)[:, None] & (ticks >= changed[:, None])
    pausable = (task == RESUME) | (task == OCCLUDE)
    paused = event & pausable[:, None] & ((returned < 0)[:, None] | (ticks < returned[:, None]))
    pause_violation = (paused & (actions > WAIT)).any(1)
    must_cancel = (task == STOP) | (task == INVALID)
    stale_move = (event & (actions == MOVE) & must_cancel[:, None]).any(1)
    wanted = np.where((task == REVISE) & (changed >= 0), plan.second, plan.first)
    observed_update = (task == STABLE) | (task == TIMED) | (changed >= 0)
    observed_resume = ~pausable | (returned >= 0)
    old_location = plan.objects[i, 1 + plan.first]
    continuing = (task == SWAP) | (task == REVISE)
    stale_aim = (event & continuing[:, None] & (hist["target"] == old_location[:, None])).any(1)
    duration = clock[i, end] - clock[i, np.maximum(0, down)]
    timing = (task != TIMED) | (duration >= HOLD_MS)
    accepted = hist["accepted"] >= 0
    correct_drop = (accepted & (hist["accepted"] == wanted) & ~must_cancel
                    & observed_update & observed_resume & timing)
    correct_cancel = hist["canceled"] & must_cancel & observed_update
    success = (correct_cancel | correct_drop) & ~(pause_violation | stale_move | stale_aim)
    canceled_immediately = correct_cancel & (end == changed)
    return {
        "success": success, "accepted": accepted,
        "correct_drop": correct_drop, "wrong_accept": accepted & ~correct_drop,
        "bad_release": (actions == UP).any(1) & ~correct_drop,
        "correct_cancel": correct_cancel, "immediate_cancel": canceled_immediately,
        "premature_cancel": hist["canceled"] & ~correct_cancel,
        "pause_violation": pause_violation, "stale_move": stale_move | stale_aim,
        "residual_held": hist["held"], "timeout": hist["outcome"] == "timeout",
        "invalid_down": hist["outcome"] == "invalid_down",
        "too_early": (task == TIMED) & hist["released"] & ~timing,
        "saw_change": changed >= 0,
    }


def summarize(plan: Schedule, hist: dict) -> dict:
    flags = episode_scores(plan, hist)

    def counts(mask):
        n = int(mask.sum())
        totals = {key: int(value[mask].sum()) for key, value in flags.items()}
        return dict(n=n, rate=totals["success"] / n if n else None, **totals)

    return {**counts(np.ones(len(plan), dtype=bool)),
            "by_task": {name: counts(plan.task == k) for k, name in enumerate(TASKS)}}


def torch_predict(policy, device):
    """Bind a batched network without ever passing the simulator to it."""
    import torch

    @torch.inference_mode()
    def predict(rgb, text, dt, prev, state):
        inputs = (torch.as_tensor(rgb, device=device), text, torch.as_tensor(dt, device=device),
                  torch.as_tensor(prev, device=device), state)
        out, state = policy.step(*inputs)
        logits, heatmap = out["action"], out["target"]
        if logits.shape != (len(text), len(ACTIONS)) or heatmap.shape != (len(text), CELLS):
            raise ValueError("bad network output shape")
        pair = torch.stack((logits.argmax(-1), heatmap.argmax(-1)))
        action, target = pair.cpu().numpy()
        return action, target, state

    return predict


def validation(policy, n_per_task=4, seed=123, device="cuda") -> dict:
    """Deterministic development only. No use of the sequestered test schedules."""
    plan = make_schedule(len(TASKS) * n_per_task, np.random.default_rng(seed),
                         split="dev", tasks=TASKS)
    was_training = policy.training
    policy.eval()
    try:
        result = summarize(plan, rollout(plan, torch_predict(policy, device)))
    finally:
        policy.train(was_training)
    return {**result, "split": "dev", "seed": seed}

