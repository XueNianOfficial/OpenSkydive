"""One-shot cancellation before an irreversible handoff on a single event loop."""


def _nonnegative(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer")


class Pending:
    """Track a proposal backed by a valid frame, with integer microsecond times.

    The caller delivers events in arrival order and drains the inclusive cutoff
    before calling finish. At equal arrival times the caller's delivery order
    applies. A revision always takes precedence over visual cancellation.
    """

    def __init__(
        self, *, epoch: int, proposed: int, source: int, cutoff: int, mode: str
    ):
        for value in (epoch, proposed, source, cutoff):
            _nonnegative(value)
        if not source <= proposed <= cutoff:
            raise ValueError("expected source <= proposed <= cutoff")
        if type(mode) is not str or mode not in ("sealed", "input", "live", "fresh"):
            raise ValueError("unknown cancellation mode")
        self._epoch = epoch
        self._last = proposed
        self._cutoff = cutoff
        self._mode = mode
        self._initial = self._latest = source
        self._seen = {source: True}
        self._revised = False
        self._invalid = False
        self._finished = False

    def _open(self) -> None:
        if self._finished:
            raise RuntimeError("proposal already consumed")

    def _arrives(self, arrived: int, source: int = 0) -> bool:
        self._open()
        _nonnegative(arrived)
        if arrived < self._last:
            raise ValueError("event arrived before proposal or prior event")
        if source > arrived:
            raise ValueError("frame from the future")
        self._last = arrived
        return arrived <= self._cutoff

    def observe(self, arrived: int, source: int, valid: bool) -> None:
        """Only a strictly newer frame can change a visual decision."""
        _nonnegative(source)
        if type(valid) is not bool:
            raise ValueError("expected a boolean visual verdict")
        if not self._arrives(arrived, source):
            return
        # Source timestamps identify immutable frames in this simulation.
        if self._seen.setdefault(source, valid) != valid:
            raise ValueError("conflicting verdicts for the same frame")
        if source <= self._latest or self._mode in ("sealed", "input"):
            return
        self._latest = source
        if not valid:
            self._invalid = True

    def revise(self, arrived: int, epoch: int) -> None:
        """A stop or replacement advances the owning command epoch."""
        _nonnegative(epoch)
        if self._arrives(arrived) and self._mode != "sealed" and epoch > self._epoch:
            self._revised = True

    def finish(self) -> str:
        """Consume this proposal once, even when the decision is to cancel."""
        self._open()
        self._finished = True
        if self._revised:
            return "revision"
        if self._invalid:
            return "visual"
        if self._mode == "fresh" and self._latest == self._initial:
            return "unconfirmed"
        return "dispatch"
