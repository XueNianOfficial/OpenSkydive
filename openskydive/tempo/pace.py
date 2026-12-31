"""Causal movement veto on top of a frozen motor. No simulator or episode IDs here.

A veto changes the next send only. The caller owns the FIFO and feeds the returned
command (after any pending-message interlock) back to the motor at the next tick.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

WAIT, LEFT, RIGHT, UP, ESC = range(5)
WINDOW = 5
HISTORY = 6
FIXED = tuple(f"p{n}" for n in range(WINDOW))
FITTED = ("learned", "no_history")
POLICIES = (*FIXED, "rule", "table", *FITTED)
FORMAT = "tempo.pace.v1"
LAYERS = (5, 24, 16, 6)
TABLE_SHAPE = (WINDOW, 2, 11, 11, HISTORY + 1, 2, 3)
# Conditional survival of a message not yet received, given that one was scheduled.
SURVIVAL = (1.0, .75, .75, .5, .5)


@dataclass(frozen=True)
class Feedback:
    """Per stream telemetry. Candidate estimates are [send/veto, success, time, revision]
    with the final three values forming one vector. Time is a fraction of the budget.
    """

    guarded: np.ndarray
    eligible: np.ndarray
    veto: np.ndarray
    sent: np.ndarray
    estimates: np.ndarray | None


def history_estimate(factory, before, after):
    """Compare six completed rounds using only each pair of visible RGB frames."""
    before, after = np.asarray(before), np.asarray(after)
    if (before.ndim != 5 or before.shape[1:] != (HISTORY, 3, 48, 80)
            or not len(before) or after.shape != before.shape
            or before.dtype != np.uint8 or after.dtype != np.uint8):
        raise ValueError("History requires two uint8 [B,6,3,48,80] arrays")
    n = len(before) * HISTORY
    # Dummy intents only select a motor head. The frozen, intent-free visual
    # measurement compares the current screen to its own reference.
    motor = factory.batch_from_logits(np.zeros((n, 2, 2), np.float32), np.zeros(n, np.int64))
    for t, images in ((0, before), (7, after)):
        motor(images.reshape(n, 3, 48, 80), np.full(n, 50*t), np.full(n, WAIT))
    return (motor.last_sensors[:, 0] > 0).reshape(-1, HISTORY)


def observation(motor):
    """Integer bins of the swap logit, signed sends, and cursor logits.

    Orient both displacements toward the original predicted goal. This removes
    the irrelevant left/right symmetry without referring to a labelled target.
    """
    direction = 2 * motor.logits[:, 0].argmax(-1) - 1
    sensors = motor.last_sensors
    seen = sensors[:, 2:].argmax(-1) - 5
    return np.column_stack((sensors[:, 0] > 0, direction * motor.issued.offset,
                            direction * seen)).astype(np.int8)


def features(obs, counts, use_history):
    """Short, per-row representation shared by fitting and deployment."""
    swap, issued, seen = obs.astype(np.float32).T
    history = counts.astype(np.float32) / 3 - 1 if use_history else np.zeros_like(seen)
    return np.column_stack((swap, issued/5, seen/5, np.abs(issued-seen)/3, history))


def table_index(obs, counts):
    return (obs[:, 0], obs[:, 1]+5, obs[:, 2]+5, counts)


def utility(estimates, tick):
    """No-message and revision tasks have equal mass before the first receipt."""
    ordinary, elapsed, revised = np.moveaxis(estimates, -1, 0)
    return .5 * (ordinary - elapsed + SURVIVAL[tick] * revised)


def evaluate(bundle, policy, tick, obs, counts):
    if policy == "table":
        return bundle["table"][tick][table_index(obs, counts)]
    x = features(obs, counts, policy == "learned")
    for i in range(len(LAYERS)-1):
        # Use independent row sums for the same result with one or many streams.
        weight = bundle[f"{policy}.w{i}"][tick]
        bias = bundle[f"{policy}.b{i}"][tick]
        x = np.einsum("ij,kj->ik", x, weight, optimize=False) + bias
        if i != len(LAYERS)-2:
            x = np.tanh(x)
    return x.clip(0, 1).reshape(-1, 2, 3)


def load_pace(path: str | Path):
    """Read a numeric bundle with no executable checkpoint payload."""
    shapes = {"table": TABLE_SHAPE}
    for policy in FITTED:
        for i, (a, b) in enumerate(zip(LAYERS[:-1], LAYERS[1:], strict=True)):
            shapes[f"{policy}.w{i}"] = (WINDOW, b, a)
            shapes[f"{policy}.b{i}"] = (WINDOW, b)
    with np.load(path, allow_pickle=False) as checkpoint:
        if (set(checkpoint.files) != set(shapes) | {"format", "seed"}
                or checkpoint["format"].item() != FORMAT):
            raise ValueError("Unknown pacing checkpoint")
        result = {"seed": int(checkpoint["seed"].item())}
        for key, shape in shapes.items():
            value = checkpoint[key]
            if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"Invalid pacing parameter {key}")
            if key == "table" and (value.min() < 0 or value.max() > 1):
                raise ValueError("Invalid table estimates")
            value.setflags(write=False)
            result[key] = value
    return result


class Pace:
    """At most one veto per tick, before receipt. Cannot issue, alter, or undo a release."""

    def __init__(self, policy: str, history, n: int, bundle=None):
        history = np.asarray(history)
        if not isinstance(n, (int, np.integer)) or n < 1 or history.shape != (n, HISTORY):
            raise ValueError("Expected six history flags per stream")
        if history.dtype != np.bool_:
            raise ValueError("History must be observed bool flags")
        if policy not in POLICIES:
            raise ValueError("Unknown pacing policy")
        if policy in ("table", *FITTED) and bundle is None:
            raise ValueError("Fitted policies require a pacing bundle")
        self.policy, self.bundle, self.n = policy, bundle, n
        self.counts = history.sum(axis=1, dtype=np.int8)
        self.received = np.zeros(n, bool)
        self.tick = 0
        self.feedback = None

    def step(self, tick, motor, guarded, received):
        action, arrival = np.asarray(guarded), np.asarray(received)
        if not isinstance(tick, (int, np.integer)) or tick != self.tick:
            raise ValueError("Start at tick 0 and advance exactly one tick per call")
        if (action.shape != (self.n,) or action.dtype.kind not in "iu"
                or (action < WAIT).any() or (action > ESC).any()):
            raise ValueError("Expected one guarded command per stream")
        if arrival.shape not in ((), (self.n,)) or arrival.dtype != np.bool_:
            raise ValueError("Received must be bool or bool[B]")
        received = self.received | arrival
        eligible = (~received & ((action == LEFT) | (action == RIGHT)) & (tick < WINDOW))
        veto = np.zeros(self.n, bool)
        estimates = None
        if eligible.any():
            if self.policy in FIXED:
                veto = eligible & (tick < int(self.policy[1]))
            elif self.policy == "rule":
                # Three waits keep the earliest possible UP from preceding t=7.
                # A fourth wait is justified only by frequent, still unseen swaps.
                likely = (self.counts >= 4) & (motor.last_sensors[:, 0] <= 0)
                veto = eligible & ((tick < 3) | ((tick == 3) & likely))
            else:
                obs = observation(motor)
                if len(obs) != self.n:
                    raise ValueError("Motor and gate batches differ")
                estimates = evaluate(self.bundle, self.policy, tick, obs, self.counts)
                values = utility(estimates, tick)
                veto = eligible & (values[:, 1] > values[:, 0])
        sent = action.copy()
        sent[veto] = WAIT
        self.feedback = Feedback(action.copy(), eligible, veto, sent.copy(), estimates)
        self.received = received
        self.tick += 1
        return sent
