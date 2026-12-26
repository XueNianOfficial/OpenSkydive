"""Bounded visual-state-conditioned language repair for a failed navigation goal.

This is a symbolic feedback experiment, not multimodal token/KV fusion. It never
lets an LLM choose physical coordinates or replay an already completed action.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from . import APP_CODES


@dataclass(frozen=True)
class VisualFeedback:
    epoch: int
    seq: int
    frame_start: float
    app: str
    foreground: str
    foreground_confidence: float
    state: str
    visible_target: bool
    visible_page_flip: bool

    def allowed_routes(self) -> tuple[str, ...]:
        if (
            self.epoch < 1
            or self.seq < 1
            or self.app not in APP_CODES
            or self.state != "ready"
        ):
            return ("STOP",)
        if self.foreground == self.app and self.foreground_confidence >= 0.80:
            return ("ALREADY_OPEN", "STOP")
        if self.visible_target:
            return ("OPEN", "STOP")
        if self.visible_page_flip:
            return ("FLIP_OPEN", "STOP")
        return ("STOP",)

    def prompt(self) -> str:
        # Only structured model predictions, not OCR, clipboard, or screen text.
        return (
            "Repair one failed navigation goal in an isolated test desktop. "
            "Never change the requested application or issue unrelated actions. "
            "Use the latest visual observations to choose exactly one allowed route. "
            "OPEN: click visible target. FLIP_OPEN: change page then seek target. "
            "ALREADY_OPEN: target is confirmed foreground. STOP: no safe progress. "
            f"Epoch={self.epoch}; observation={self.seq}; target={self.app}; "
            f"foreground={self.foreground}; foreground_confidence={self.foreground_confidence:.3f}; "
            f"state={self.state}; target_visible={self.visible_target}; page_flip_visible={self.visible_page_flip}. "
            f"Allowed outputs: {' / '.join(self.allowed_routes())}. Output the exact token only."
        )


def feedback_from_observation(epoch: int, app: str, obs: Any) -> VisualFeedback:
    from . import APP_TO_TARGET, FOREGROUND_APPS, STATES

    view = obs.view
    fg = getattr(view, "foreground_app", "none")
    state = getattr(view, "state", "unknown")
    return VisualFeedback(
        epoch=epoch,
        seq=obs.frame.seq,
        frame_start=obs.frame.start,
        app=app,
        foreground=fg if fg in FOREGROUND_APPS else "none",
        foreground_confidence=float(
            (getattr(view, "foreground_probs", None) or {}).get(fg, 0.0)
        ),
        state=state if state in STATES else "unknown",
        visible_target=view.score_of(APP_TO_TARGET[app]) >= 0.45
        and view.xy_of(APP_TO_TARGET[app]) is not None,
        visible_page_flip=view.score_of("page_flip") >= 0.45
        and view.xy_of("page_flip") is not None,
    )


def request_navigation_replan(
    qwen: Any, feedback: VisualFeedback, cancelled: Callable[[], bool]
) -> tuple[str, str, int]:
    """Use actual local language inference; fail closed on malformed or stale outputs."""
    allowed = feedback.allowed_routes()
    if cancelled() or allowed == ("STOP",):
        return "STOP", "", 0
    prompt = feedback.prompt()
    tok = getattr(qwen, "tok", None)
    if tok is not None:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    try:
        raw, n = qwen.generate_stream_json(prompt, 12, None, cancelled)
    except (ValueError, RuntimeError):
        return "STOP", "", 0
    route = raw.strip().upper()
    if cancelled() or n >= 12 or route not in allowed:
        return "STOP", raw.strip(), int(n)
    return route, raw.strip(), int(n)
