"""A small inverse-gain expert trained on independent synthetic relative moves.

A fixed random hidden layer and a ridge-fitted readout learn the correction
to unit gain. No scene, absolute position or future observation enters the
estimator. Changes of gain after the three observations remain unobservable.
"""

from dataclasses import dataclass

import numpy as np

History = tuple[tuple[int, int, int, int], ...]


def _training(rng, n):
    limits = np.array([95, 63])
    position = rng.integers(0, limits + 1, (n, 2))
    gain = rng.uniform(0.75, 1.25, (n, 1))
    history = np.empty((n, 3, 4), dtype=np.int64)
    # A broad move followed by two smaller independent requests.
    for i, bound in enumerate((limits, 14, 8)):
        delta = rng.integers(-bound, bound + 1, (n, 2))
        step = np.rint(delta * gain).astype(np.int64)
        if i == 0:
            step += rng.integers(-6, 7, (n, 2))
        next_position = np.clip(position + step, 0, limits)
        history[:, i, :2] = delta
        history[:, i, 2:] = next_position - position
        position = next_position
    return history, 1.0 / gain[:, 0] - 1.0


def _features(history):
    # Keep the perturbed first move separate. Project the displacement
    # residual onto the command and supply its magnitude as a reliability cue.
    # Screen clipping inside the plausible gain range can still bias this.
    command, observed = history[..., :2], history[..., 2:]
    slack = np.array([6.5, 0.5, 0.5])[:, None]
    magnitude = np.abs(command)
    residual = observed - command
    valid = (magnitude > 2) & (np.abs(residual) <= 0.25 * magnitude + slack)
    cmd = command * valid
    strength = (cmd * cmd).sum(axis=-1)
    projection = (cmd * residual).sum(axis=-1)
    parts = []
    for block, floor in ((slice(0, 1), 144), (slice(1, 3), 4)):
        power = strength[..., block].sum(axis=-1)
        signal = projection[..., block].sum(axis=-1)
        parts.extend((4 * signal / (power + floor), power / (power + floor)))
    return np.stack(parts, axis=-1)


@dataclass(frozen=True)
class Expert:
    weights: np.ndarray
    bias: np.ndarray
    readout: np.ndarray

    @property
    def parameters(self) -> int:
        """384 scalar parameters including 64 fitted output weights."""
        return self.weights.size + self.bias.size + self.readout.size

    def scale(self, history: History) -> float:
        """Predict an inverse gain from three (dx, dy, measured_dx, measured_dy) rows."""
        moves = np.asarray(history, dtype=np.float64)
        if moves.shape != (3, 4) or not np.isfinite(moves).all():
            raise ValueError("expected three finite command/observation pairs")
        hidden = np.tanh(_features(moves) @ self.weights + self.bias)
        # Centering the activation gives an exact unit fallback at zero evidence.
        correction = (hidden - np.tanh(self.bias)) @ self.readout
        return max(0.8, min(4 / 3, float(1 + correction)))


def fit(seed: int = 6131) -> Expert:
    """Fit in memory using an isolated generator. Never read evaluation records."""
    rng = np.random.default_rng(seed)
    history, target = _training(rng, 16384)
    weights = rng.normal(size=(4, 64))
    bias = rng.normal(size=64)
    hidden = np.tanh(_features(history) @ weights + bias) - np.tanh(bias)
    readout = np.linalg.solve(hidden.T @ hidden + 0.1 * np.eye(64), hidden.T @ target)
    return Expert(weights, bias, readout)
