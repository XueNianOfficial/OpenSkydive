"""Development control for disappearance risk in synthetic independent bit streams."""

from collections import deque
from math import exp, expm1, fsum, log
from typing import NamedTuple

# Inverse microseconds. Neither the true rate nor a clock class is an input.
RATES = tuple(1 / (5000 * 2 ** (n / 2)) for n in range(15))
VISIBLE = 0.72
SPAN_US = 250_000


class Frame(NamedTuple):
    drawn: int
    delivered: int
    visible: tuple[int, int, int, int]


def disappearance_risk(age_us, probabilities):
    """Probability of absence given a visible start and a rate distribution."""
    return (1 - VISIBLE) * fsum(
        p * -expm1(-rate * age_us) for rate, p in zip(RATES, probabilities, strict=True)
    )


class RateProbe:
    """Update on delivery. Predict only for a currently observed visible target.

    Each bit independently keeps its value until a renewal, then redraws it
    from the visible prior. The four bits share one unknown renewal rate.
    The control fixes only the gaps in the transition likelihood.
    """

    def __init__(self, *, fixed_gap=False):
        self._history = deque()
        self._now = None
        self._fixed_gap = fixed_gap

    def observe(self, frame: Frame) -> bool:
        drawn, delivered, bits = frame
        if (
            type(drawn) is not int
            or type(delivered) is not int
            or drawn > delivered
            or (self._now is not None and delivered < self._now)
        ):
            raise ValueError("noncausal observation")
        if len(bits) != 4 or any(type(v) is not int or v not in (0, 1) for v in bits):
            raise ValueError("invalid observation")
        self._now = delivered
        if self._history and drawn <= self._history[-1][0]:
            return False
        while self._history and self._history[0][0] < drawn - SPAN_US:
            self._history.popleft()
        self._history.append((drawn, tuple(bits)))
        return True

    def _log_likelihood(self, rate):
        score = 0.0
        previous = None
        for drawn, bits in self._history:
            if previous is not None:
                last, old = previous
                gap = 16_000 if self._fixed_gap else drawn - last
                refresh = -expm1(-gap * rate)
                for before, after in zip(old, bits, strict=True):
                    mark = VISIBLE if after else 1 - VISIBLE
                    score += log(refresh * mark + (1 - refresh) * (before == after))
            previous = drawn, bits
        return score

    def distribution(self):
        """Uniform prior on a geometric grid. The first mark is rate independent."""
        scores = [self._log_likelihood(rate) for rate in RATES]
        peak = max(scores)
        weights = [exp(score - peak) for score in scores]
        total = fsum(weights)
        return tuple(weight / total for weight in weights)

    def disappearance(
        self, target: int, now_us: int, lag_us: int = 8000
    ) -> float | None:
        if type(target) is not int or not 0 <= target < 4:
            raise ValueError("invalid target")
        if (
            type(now_us) is not int
            or type(lag_us) is not int
            or lag_us < 0
            or (self._now is not None and now_us < self._now)
        ):
            raise ValueError("invalid issue time")
        if not self._history or not self._history[-1][1][target]:
            return None
        age = now_us + lag_us - self._history[-1][0]
        return disappearance_risk(age, self.distribution())
