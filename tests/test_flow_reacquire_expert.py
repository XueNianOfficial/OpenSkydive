"""Independent CPU-only tests for the synthetic movement expert."""

from random import Random

import numpy as np
import pytest

from openskydive.flow.reacquire_expert import fit


@pytest.fixture(scope="module")
def expert():
    return fit()


def test_reproducible_private_generator(expert):
    state = np.random.get_state()
    other = fit(6131)
    after = np.random.get_state()
    np.testing.assert_array_equal(state[1], after[1])
    assert state[0] == after[0] and state[2:] == after[2:]
    assert expert.parameters == 384 and expert.readout.size == 64
    for field in ("weights", "bias", "readout"):
        np.testing.assert_array_equal(getattr(expert, field), getattr(other, field))
    assert not np.array_equal(fit(6132).weights, expert.weights)


def test_no_evidence_and_input_contract(expert):
    assert expert.scale(((0, 0, 0, 0),) * 3) == 1.0
    # Small movements round identically throughout the gain interval.
    assert expert.scale(((2, -1, 2, -1),) * 3) == 1.0
    with pytest.raises(ValueError):
        expert.scale(((7, 8, 9, 10),) * 2)
    with pytest.raises(ValueError):
        expert.scale(((1, 2, 3, float("nan")),) * 3)


def _holdout():
    # Independent scalar simulator. Here commands are target-directed, so
    # the residuals influence future commands, unlike the fitting samples.
    rng = Random(9327)
    for _ in range(1024):
        gain = rng.uniform(0.75, 1.25)
        x, y = rng.randrange(96), rng.randrange(64)
        tx, ty = rng.randrange(96), rng.randrange(64)
        moves = []
        for t in range(3):
            dx, dy = tx - x, ty - y
            sx, sy = round(dx * gain), round(dy * gain)
            if t == 0:
                sx += rng.randint(-6, 6)
                sy += rng.randint(-6, 6)
            nx = min(95, max(0, x + sx))
            ny = min(63, max(0, y + sy))
            moves.append((dx, dy, nx - x, ny - y))
            x, y = nx, ny
            tx = min(95, max(0, tx + rng.randint(-5, 5)))
            ty = min(63, max(0, ty + rng.randint(-5, 5)))
        yield tuple(moves), 1 / gain


def test_unseen_feedback_trajectories(expert):
    learned = unit = 0.0
    for history, inverse in _holdout():
        scale = expert.scale(history)
        assert type(scale) is float and 0.8 <= scale <= 4 / 3
        learned += abs(scale - inverse)
        unit += abs(1 - inverse)
    assert learned < unit * 0.6
