"""Causal disappearance monitor. Times are integer microseconds."""

from bisect import bisect_right
from itertools import groupby
from math import exp, expm1, fsum, log
from typing import NamedTuple

from .renewal import RATES, VISIBLE, Frame

HALF_LIFE = 500000
THRESHOLD = 0.80
TAIL = 2000
LAG = 8000
WAIT = 22000


class Memory:
    """Log likelihoods over a fixed rate grid, updated by each new source."""

    def __init__(self, fixed=False):
        self.fixed = fixed
        self.logs = [0.0] * len(RATES)
        self.last = None

    def update(self, frame, *, interrupted=False):
        old = self.last
        if frame.drawn > frame.delivered or (old and frame.delivered < old.delivered):
            raise ValueError("invalid observation time")
        if len(frame.visible) != 4 or any(v not in (0, 1) for v in frame.visible):
            raise ValueError("invalid observation bits")
        if old is not None and frame.drawn <= old.drawn:
            return False
        self.last = frame
        if old is not None:
            elapsed = frame.drawn - old.drawn
            decay = 2 ** (-elapsed / HALF_LIFE)
            gap = 16000 if self.fixed else elapsed
            for i, rate in enumerate(RATES):
                self.logs[i] *= decay
                if interrupted:
                    continue
                refresh = -expm1(-gap * rate)
                for before, after in zip(old.visible, frame.visible, strict=True):
                    prob = VISIBLE if after else 1 - VISIBLE
                    self.logs[i] += log(
                        refresh * prob + (1 - refresh) * (before == after)
                    )
        return True

    def persistent(self, age):
        """P(absent at horizon | absent at source), under the fitted model."""
        if age < 0:
            raise ValueError("negative horizon")
        peak = max(self.logs)
        weights = [exp(v - peak) for v in self.logs]
        return 1 - VISIBLE * fsum(
            w * (-expm1(-r * age)) for w, r in zip(weights, RATES, strict=True)
        ) / fsum(weights)


class Check(NamedTuple):
    frame: Frame
    prior: float
    fixed: float
    actual: float


def merged(frames):
    """Coalesce simultaneous deliveries and never regress to an older picture."""
    latest = -1
    for _, group in groupby(
        sorted(frames, key=lambda r: r.delivered), key=lambda r: r.delivered
    ):
        frame = max(group, key=lambda r: r.drawn)
        if frame.drawn > frame.delivered:
            raise ValueError("future source")
        if frame.drawn > latest:
            yield frame
            latest = frame.drawn


def inspect(frames, commands, proposal, stop):
    """Return the last usable observation. Stop is only an interruption boundary."""
    _, _, now, source, _ = proposal
    due = now + LAG
    if due >= stop:
        return None
    prior, fixed, actual = Memory(), Memory(True), Memory()
    for frame in frames:
        if frame.delivered > due - TAIL:
            break
        old = actual.last
        crossed = old is not None and bisect_right(
            commands, frame.drawn
        ) != bisect_right(commands, old.drawn)
        actual.update(frame, interrupted=crossed)
        fixed.update(frame, interrupted=crossed)
    latest = actual.last
    if latest is None or latest.drawn <= source:
        return None
    age = due - latest.drawn
    return Check(latest, *(model.persistent(age) for model in (prior, fixed, actual)))


def hold(check, action, mode):
    if mode not in ("direct", "always", "prior", "fixed", "actual"):
        raise ValueError("unknown gate")
    if mode == "direct" or check is None or check.frame.visible[action - 1]:
        return False
    return mode == "always" or getattr(check, mode) >= THRESHOLD


def retry(frames, proposal, stop):
    """Wait for the same object once. A command always beats an issue on a tie."""
    _, _, now, _, action = proposal
    first_due = now + LAG
    if first_due >= stop:
        return "cancel", None
    candidate = None
    for frame in frames:
        if frame.delivered >= stop or frame.delivered > first_due + WAIT:
            break
        if frame.drawn >= first_due and frame.visible[action - 1]:
            candidate = frame
            break
    if candidate is None:
        return ("cancel" if stop <= first_due + WAIT else "timeout"), None
    due = candidate.delivered + LAG
    if due >= stop:
        return "cancel", None
    last = candidate
    for frame in frames:
        if frame.delivered > due - TAIL:
            break
        if frame.drawn > last.drawn:
            last = frame
    if not last.visible[action - 1]:
        return "second_veto", None
    return "retry", due
