"""Single-episode recurrent inference with event-gated fast-state updates."""

from numbers import Integral

import torch

from .resume_model import IDLE, ResumeStream, _kind

MODES = ("full", "masked", "skip", "blind", "ignore_command", "ignore_source")


class ActivationStream:
    """Cache logits only. Authorization and frame freshness are external checks.

    "masked" computes the skipped transition and discards it. "blind" is a
    negative control which can miss commands and corrupt the suspension stack.
    """

    def __init__(self, net, mode: str, *, max_reuse_us=None):
        if mode not in MODES:
            raise ValueError("unknown activation mode")
        if max_reuse_us is not None and (
            type(max_reuse_us) is not int
            or max_reuse_us <= 0
            or mode not in ("skip", "masked")
        ):
            raise ValueError("expected a positive refresh interval for skip or masked")
        self.max_reuse_us = max_reuse_us
        self.updated = -1
        self.mode = mode
        self.stream = ResumeStream(net)
        self.executed = self.reused = False
        self._now = self._source = -1
        self._visible = self._logits = None

    @torch.no_grad()
    def step(self, obs: torch.Tensor, now: int, source: int) -> torch.Tensor:
        """Consume one observed frame. Times are microseconds, -1 means no source."""
        if (
            not isinstance(obs, torch.Tensor)
            or obs.device.type != "cpu"
            or obs.dtype != torch.float32
            or obs.shape != (12,)
        ):
            raise ValueError("expected one CPU float32 observation of shape (12,)")
        if any(
            isinstance(t, bool) or not isinstance(t, Integral) for t in (now, source)
        ):
            raise ValueError("expected integer microseconds")
        now, source = int(now), int(source)
        if now <= self._now or not -1 <= source <= now:
            raise ValueError("invalid source or non-increasing arrival time")

        # Snapshot the four visible bits even when the caller reuses its buffer.
        values = obs.tolist()
        visible = values[:4]
        idle = _kind(values[8:]) == IDLE
        reuse = (
            self.mode != "full"
            and self._logits is not None
            and visible == self._visible
            and (idle or self.mode in ("blind", "ignore_command"))
            and (
                (source >= 0 and self._source >= 0)
                or self.mode in ("blind", "ignore_source")
            )
            and (self.max_reuse_us is None or now - self.updated < self.max_reuse_us)
        )
        execute = not reuse or self.mode == "masked"
        if not reuse:
            self._logits = self.stream.step(obs)
            self.updated = now
        elif execute:
            # A cached idle step never changes the slow state or parent stack.
            # ResumeStream replaces, rather than mutating, its fast state.
            before = self.stream.fast
            try:
                self.stream.step(obs)
            finally:
                self.stream.fast = before

        self.reused, self.executed = reuse, execute
        self._now, self._source, self._visible = now, source, visible
        return self._logits.clone()
