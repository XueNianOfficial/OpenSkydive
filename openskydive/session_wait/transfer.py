"""Drive a single serialized wait01 series using supplied operations only."""

from .accounting import NAMES
from .control import Control
from .interval import require


class Halted(RuntimeError):
    """A recorded negative decision ends collection, including ordinary timeout."""


def _guard(control, phase, index, prior, validate):
    """No slow identity or custody check may hold the receiver's lock."""
    if control.phase == "handoff_stop":
        return "handoff_stop"
    if phase == "watch":
        return control.guard(phase)
    try:
        faults = validate(index, prior)
    except BaseException as primary:
        # Preserve the first error even if the receiver has stopped meanwhile.
        try:
            control.guard(phase, ("supervision",))
        except BaseException as secondary:
            primary.add_note(
                f"guard after validation error: {type(secondary).__name__}"
            )
        raise
    return control.guard(phase, faults)


def _checkpoint(mark, checkpoint):
    if mark is not None and checkpoint is not None:
        require(checkpoint(mark) is True, "unconfirmed exit checkpoint")


def transfer(control, *, cpu, sleep, admitted, validate, session, checkpoint=None):
    """The owner always stops the sampler and seals records, including on error.

    Only a verified Session may return from `session`. It must already have a
    natural drain, a closed Job, a matching child receipt and a durable link.
    """
    require(
        type(control) is Control
        and control.phase == "new"
        and all(callable(f) for f in (cpu, sleep, admitted, validate, session))
        and (checkpoint is None or callable(checkpoint)),
        "new series and complete dependencies required",
    )
    initial = control.admit(cpu, sleep, admitted)
    if not initial.verified:
        raise Halted("unverified initial loop: " + initial.reason)
    if initial.reason != "joint":
        raise Halted("initial screen: " + initial.reason)
    prior = control.opening.manifest
    mark = None
    for index, name in enumerate(NAMES):
        # The prefix is frozen at exit. Delay its file write until after the
        # historical probe so the write cannot extend the measured old suffix.
        try:
            phase = _guard(
                control, "first" if not index else "probe", index, prior, validate
            )
        except BaseException as primary:
            try:
                _checkpoint(mark, checkpoint)
            except BaseException as secondary:
                primary.add_note(f"checkpoint: {type(secondary).__name__}: {secondary}")
            raise
        _checkpoint(mark, checkpoint)
        while phase == "watch":
            action = control.await_row()
            if action == "stop":
                phase = "handoff_stop"
                break
            phase = _guard(control, action, index, prior, validate)
        if phase != "admitted":
            raise Halted(f"before {name}: {phase}")
        intent = control.take()
        if intent is None:
            raise Halted(f"withheld after registration: {name}")
        require(
            intent.index == index and intent.previous == prior,
            "launch differs from registration",
        )
        child = session(intent, name, control.healthy)
        mark = control.ended(child)
        prior = child.receipt
    _checkpoint(mark, checkpoint)
    control.finish(cpu)
    return True
