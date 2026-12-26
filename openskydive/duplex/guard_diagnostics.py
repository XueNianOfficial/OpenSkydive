"""Closed-vocabulary WGC/native guard diagnostics; no Win32 calls or identifiers.

Codes classify the check which refused authorization, not a claim about an
unregistered window's process or contents. A refusal never authorizes a retry.
"""
from enum import Enum


class GuardReason(str, Enum):
    EXACT_GUARD_OTHER = "other_exact_guard"
    REGISTERED_ROOT_ABSENT = "root_not_registered"
    FOREIGN_INTERSECTING_ROOT = "unregistered_intersecting_visible_root"
    REGISTERED_IDENTITY_UNAVAILABLE = "registered_identity_unavailable"
    REGISTERED_IDENTITY_CHANGED = "registered_identity_changed"
    OWNED_WORKER_NOT_LIVE = "owned_worker_not_live"
    ROOT_NOT_EXACT = "root_not_exact"
    INPUT_CHANGED = "external_input_or_session_tick_changed"
    INPUT_PREFLIGHT_FAILED = "input_idle_or_witness_preflight_failed"
    INPUT_WITNESS_UNAVAILABLE = "input_witness_unavailable"
    SESSION_STOPPED = "session_stopped"
    SESSION_ABORT_REQUESTED = "session_abort_requested"
    WORKER_FAILURE = "provider_worker_failure"
    DIAGNOSTIC_FAILURE = "diagnostic_failure"
    DEADLINE = "deadline"


class SafetyViolationError(RuntimeError):
    """A native operation cannot be proven confined to the owned workbench."""

    def __init__(self, message: str, *, reason: GuardReason = GuardReason.EXACT_GUARD_OTHER):
        super().__init__(message)
        self.reason = reason if isinstance(reason, GuardReason) else GuardReason.EXACT_GUARD_OTHER


def guard_reason(exc: Exception) -> GuardReason | None:
    if isinstance(exc, SafetyViolationError):
        reason = exc.reason
        return reason if isinstance(reason, GuardReason) else GuardReason.EXACT_GUARD_OTHER
    return None


def failure_summary(exc: Exception) -> str:
    reason = guard_reason(exc)
    if reason is not None:
        return f"SafetyViolationError: {reason.value}"
    return f"{type(exc).__name__}: {exc}"[:240]


def failure_detail(exc: Exception) -> str | dict:
    reason = guard_reason(exc)
    if reason is not None:
        return {"schema_version": 1, "reason_code": reason.value}
    return failure_summary(exc)


def arming_abort_reason(reason: GuardReason, writer_reason: GuardReason | None) -> str:
    if reason is GuardReason.WORKER_FAILURE:
        if writer_reason is not None:
            return f"WGC arm guard refusal: {writer_reason.value}"
        return "WGC arm provider/writer failure"
    return f"WGC arm stopped: {reason.value}"

def watchdog_input_reason(stopped, changed) -> GuardReason | None:
    """Same fail-closed watchdog predicate; an OS-query fault is not user input."""
    try:
        if not stopped() and changed():
            return GuardReason.INPUT_CHANGED
    except Exception:
        return GuardReason.INPUT_WITNESS_UNAVAILABLE
    return None
