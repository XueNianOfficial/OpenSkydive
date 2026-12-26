"""Experimental desired-state toggle transaction; pure CPU, no motor I/O.

SET_TOGGLE(target, desired_bool) is not TOGGLE(target). This contract requires
an independently deployment-qualified pixel-state detector; the existing
ViewPrediction has no such per-control state field. No oracle/evaluator data,
blind click, GUI, model, or native driver is used here.

The optional legacy crop reader at the end is only a candidate for the known
104x42 owned multiwindow renderer. Its agreement cues are NOT calibrated
probabilities or qualification for any native/runtime domain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import ARENA_H, ARENA_W, SETTINGS_TARGETS


def _finite(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _prob(value: object) -> bool:
    return _finite(value) and 0 <= value <= 1


@dataclass(frozen=True)
class ToggleDetectorPolicy:
    """External state-detector qualification, NOT produced by a fixture score.

    An integrator must bind this to a held-out, backend/domain-specific detector
    and its chosen operating point. Default is deliberately disabled.
    """

    detector_id: str
    domain: str
    targets: frozenset[str] = frozenset()
    deployment_qualified: bool = False
    min_state_confidence: float = 0.95
    min_state_margin: float = 0.80
    min_target_confidence: float = 0.90
    min_foreground_confidence: float = 0.90
    max_observation_age_s: float = 0.20

    def __post_init__(self) -> None:
        if (
            not self.detector_id
            or not self.domain
            or type(self.targets) is not frozenset
            or not self.targets.issubset(SETTINGS_TARGETS)
            or type(self.deployment_qualified) is not bool
            or not all(
                _prob(x)
                for x in (
                    self.min_state_confidence,
                    self.min_state_margin,
                    self.min_target_confidence,
                    self.min_foreground_confidence,
                )
            )
            or not _finite(self.max_observation_age_s)
            or not 0 < self.max_observation_age_s <= 1
        ):
            raise ValueError("Invalid bounded toggle detector policy")


@dataclass(frozen=True)
class ToggleStateEvidence:
    target: str
    value: bool | None
    state_confidence: float
    state_margin: float
    xy: tuple[float, float] | None
    target_confidence: float
    target_visible: bool
    foreground: str
    foreground_confidence: float
    screen_state: str
    epoch: int
    frame_seq: int
    prediction_source_seq: int
    frame_start: float
    prediction_source_start: float
    observed_at: float
    generation: int
    detector_id: str
    domain: str


@dataclass(frozen=True)
class ToggleClick:
    """One scoped effect proposal; caller must guard actual subevents."""

    target: str
    desired: bool
    expected_before: bool
    xy: tuple[float, float]
    epoch: int
    evidence_seq: int
    generation: int


@dataclass(frozen=True)
class ToggleDispatchReceipt:
    target: str
    epoch: int
    accepted_semantic_clicks: int
    dispatched: bool
    completed_at: float
    safety_blocked: bool = False
    interrupted: bool = False


@dataclass(frozen=True)
class ToggleDecision:
    status: str
    reason: str = ""


class SetToggleGate:
    """Single desired-state command, at most one claimed click, no retry.

    prepare/claim use qualified *fresh* pixel-proven state of the same target.
    Caller uses the live writer/epoch lock at claim and repeats existing
    per-input scope/epoch/user guards at actual native dispatch. A claim is
    consumed even if dispatch fails or is ambiguous; it cannot be retried.

    No detector evidence available => abstain. State already equals requested
    value => success without input. Otherwise one scoped click requires a
    complete accepted receipt and a new qualified post-dispatch visual value.
    """

    def __init__(
        self, epoch: int, target: str, desired: bool, policy: ToggleDetectorPolicy
    ):
        if (
            type(epoch) is not int
            or epoch < 1
            or target not in SETTINGS_TARGETS
            or type(desired) is not bool
            or not isinstance(policy, ToggleDetectorPolicy)
        ):
            raise ValueError("Only explicit desired booleans on scoped toggle targets")
        self.epoch, self.target, self.desired, self.policy = (
            epoch,
            target,
            desired,
            policy,
        )
        self.decision = ToggleDecision("new")
        self._before: ToggleStateEvidence | None = None
        self._claimed_at: float | None = None
        self._receipt: ToggleDispatchReceipt | None = None
        self.claim_count = 0

    def _set(self, status: str, reason: str = "") -> ToggleDecision:
        self.decision = ToggleDecision(status, reason)
        return self.decision

    def _current(self, current_epoch: int, cancelled: bool) -> bool:
        if type(current_epoch) is not int or current_epoch != self.epoch or cancelled:
            self._set("cancelled", "request epoch expired")
            return False
        return True

    def _evidence_error(
        self,
        evidence: ToggleStateEvidence,
        *,
        current_generation: int,
        min_boundary: float,
        now: float,
    ) -> str | None:
        q = self.policy
        if not q.deployment_qualified or self.target not in q.targets:
            return "state detector not deployment-qualified for this target/domain"
        if not isinstance(evidence, ToggleStateEvidence):
            return "missing per-toggle pixel state evidence"
        e = evidence
        if (
            e.target != self.target
            or e.epoch != self.epoch
            or e.detector_id != q.detector_id
            or e.domain != q.domain
        ):
            return "state evidence identity does not match command and detector"
        if (
            type(e.value) is not bool
            or not _prob(e.state_confidence)
            or not _prob(e.state_margin)
            or e.state_confidence < q.min_state_confidence
            or e.state_margin < q.min_state_margin
        ):
            return "toggle value unknown or ambiguous"
        if (
            e.foreground != "settings"
            or e.screen_state != "ready"
            or not _prob(e.foreground_confidence)
            or e.foreground_confidence < q.min_foreground_confidence
        ):
            return "settings foreground/ready state uncertain"
        if (
            e.target_visible is not True
            or not _prob(e.target_confidence)
            or e.target_confidence < q.min_target_confidence
            or not isinstance(e.xy, tuple)
            or len(e.xy) != 2
            or not all(_finite(x) for x in e.xy)
            or not (0 <= e.xy[0] < ARENA_W and 0 <= e.xy[1] < ARENA_H)
        ):
            return "toggle target invisible or uncertain"
        if (
            type(current_generation) is not int
            or current_generation < 0
            or type(e.generation) is not int
            or e.generation != current_generation
            or type(e.frame_seq) is not int
            or e.frame_seq < 1
            or type(e.prediction_source_seq) is not int
            or e.prediction_source_seq != e.frame_seq
            or not all(
                _finite(x)
                for x in (
                    e.frame_start,
                    e.prediction_source_start,
                    e.observed_at,
                    min_boundary,
                    now,
                )
            )
            or not min_boundary
            <= e.prediction_source_start
            == e.frame_start
            <= e.observed_at
            <= now
            or now - e.frame_start > q.max_observation_age_s
        ):
            return "stale capture, cached source, generation, or boundary"
        return None

    def prepare(
        self,
        evidence: ToggleStateEvidence,
        *,
        current_epoch: int,
        current_generation: int,
        min_boundary: float,
        now: float,
        cancelled: bool = False,
    ) -> ToggleDecision:
        if not self._current(current_epoch, cancelled) or self.decision.status != "new":
            return self.decision
        error = self._evidence_error(
            evidence,
            current_generation=current_generation,
            min_boundary=min_boundary,
            now=now,
        )
        if error:
            return self._set("abstained", error)
        if evidence.value is self.desired:
            return self._set(
                "already_satisfied", "qualified state already equals desired value"
            )
        self._before = evidence
        return self._set(
            "armed", "known opposite state; one guarded click may be claimed"
        )

    def claim(
        self,
        evidence: ToggleStateEvidence,
        *,
        current_epoch: int,
        current_generation: int,
        min_boundary: float,
        now: float,
        cancelled: bool = False,
    ) -> ToggleClick | None:
        if (
            not self._current(current_epoch, cancelled)
            or self.decision.status != "armed"
        ):
            return None
        error = self._evidence_error(
            evidence,
            current_generation=current_generation,
            min_boundary=min_boundary,
            now=now,
        )
        if (
            error
            or self._before is None
            or evidence.frame_seq < self._before.frame_seq
            or evidence.frame_start < self._before.frame_start
            or (
                evidence.frame_seq == self._before.frame_seq
                and evidence != self._before
            )
        ):
            self._set(
                "abstained",
                error
                or "claim observation is out of order or conflicts with the same frame",
            )
            return None
        if evidence.value is self.desired:
            self._set("already_satisfied", "state reached desired value before claim")
            return None
        self._before, self._claimed_at = evidence, now
        self.claim_count += 1
        self._set("claimed")
        return ToggleClick(
            self.target,
            self.desired,
            bool(evidence.value),
            evidence.xy,
            self.epoch,
            evidence.frame_seq,
            evidence.generation,
        )

    def record_dispatch(
        self,
        receipt: ToggleDispatchReceipt,
        *,
        current_epoch: int,
        now: float,
        cancelled: bool = False,
    ) -> ToggleDecision:
        if (
            not self._current(current_epoch, cancelled)
            or self.decision.status != "claimed"
        ):
            return self.decision
        if (
            not isinstance(receipt, ToggleDispatchReceipt)
            or receipt.target != self.target
            or type(receipt.epoch) is not int
            or receipt.epoch != self.epoch
            or receipt.dispatched is not True
            or receipt.safety_blocked is not False
            or receipt.interrupted is not False
            or type(receipt.accepted_semantic_clicks) is not int
            or receipt.accepted_semantic_clicks != 1
            or not _finite(receipt.completed_at)
            or not _finite(now)
            or self._claimed_at is None
            or not self._claimed_at <= receipt.completed_at <= now
        ):
            return self._set(
                "failed",
                "unaccepted, partial, ambiguous, or invalid transition; no replay",
            )
        self._receipt = receipt
        return self._set("awaiting_verification")

    def verify(
        self,
        evidence: ToggleStateEvidence,
        *,
        current_epoch: int,
        current_generation: int,
        now: float,
        cancelled: bool = False,
    ) -> ToggleDecision:
        if (
            not self._current(current_epoch, cancelled)
            or self.decision.status != "awaiting_verification"
        ):
            return self.decision
        assert self._before is not None and self._receipt is not None
        error = self._evidence_error(
            evidence,
            current_generation=current_generation,
            min_boundary=self._receipt.completed_at,
            now=now,
        )
        if error or evidence.frame_seq <= self._before.frame_seq:
            return self._set(
                "failed", (error or "post-action sequence is not new") + "; no replay"
            )
        if evidence.value is not self.desired:
            return self._set(
                "failed", "desired toggle effect not visually established; no replay"
            )
        return self._set("verified", "fresh qualified pixel state equals desired value")


@dataclass(frozen=True)
class LegacyCropRead:
    value: bool | None
    color_vote: bool | None
    knob_vote: bool | None
    reason: str
    track_agreement: float = 0.0
    knob_agreement: float = 0.0
    opposite_white_fraction: float = 0.0
    domain: str = "legacy_owned_multiwindow_toggle_crop_candidate"
    deployment_qualified: bool = False


def decode_legacy_toggle_crop(rgb: np.ndarray) -> LegacyCropRead:
    """Unqualified template candidate for the legacy 104x42 Tk Canvas only.

    The known renderer uses green (#10b981) + white knob right for ON and
    gray (#94a3b8) + white knob left for OFF. Require agreement of track color
    bands and knob side. No inferred state from target presence or a single
    pixel; abstain on mismatch. Not valid for passive single-window ON/OFF text,
    arbitrary UI themes, inaccurate ROI, or an unvalidated capture backend.
    """
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.shape != (42, 104, 3)
        or rgb.dtype != np.uint8
    ):
        return LegacyCropRead(None, None, None, "wrong exact candidate crop")
    arr = rgb.astype(np.int16)
    bands = np.concatenate(
        (arr[6:9, 8:96].reshape(-1, 3), arr[34:37, 8:96].reshape(-1, 3))
    )
    green, gray = (16, 185, 129), (148, 163, 184)
    track = [
        float(np.all(np.abs(bands - np.asarray(c)) <= 18, axis=1).mean())
        for c in (gray, green)
    ]
    color = (
        True
        if track[1] >= 0.90 and track[0] <= 0.05
        else False
        if track[0] >= 0.90 and track[1] <= 0.05
        else None
    )
    is_white = np.all(arr >= 242, axis=-1)
    left = float(is_white[16:26, 18:28].mean())
    right = float(is_white[16:26, 76:86].mean())
    knob = (
        True
        if right >= 0.90 and left <= 0.35
        else False
        if left >= 0.90 and right <= 0.35
        else None
    )
    if color is None or knob is None or color is not knob:
        return LegacyCropRead(
            None,
            color,
            knob,
            "track/knob evidence uncertain or disagrees",
            max(track),
            max(left, right),
            min(left, right),
        )
    return LegacyCropRead(
        color,
        color,
        knob,
        "template cues agree; not deployment-qualified",
        track[int(color)],
        right if color else left,
        left if color else right,
    )
