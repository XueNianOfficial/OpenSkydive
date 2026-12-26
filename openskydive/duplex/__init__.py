"""Stage 15 research components for simulated streams and offline plan validation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "duplex"
DATASET_DIR = OUT / "dataset"
MODEL_DIR = Path(
    os.environ.get("OPENSKYDIVE_MODEL_DIR", str(ROOT / "models" / "Qwen3.5-4B"))
)

# Physical primary-display arena (1:1 physical pixels under Per-Monitor DPI Awareness).
ARENA_X = 80
ARENA_Y = 80
ARENA_W = 960
ARENA_H = 600
ARENA_RECT = (ARENA_X, ARENA_Y, ARENA_W, ARENA_H)  # (left, top, width, height)
ARENA_BBOX = (ARENA_X, ARENA_Y, ARENA_X + ARENA_W, ARENA_Y + ARENA_H)  # (l, t, r, b)
ARENA_SHAPE = (ARENA_H, ARENA_W, 3)
HUMAN_TAKEOVER_MARGIN_PX = 40
KILL_CORNER_PX = 8

# Application vocabulary (8 real desktop windows across a 2-page launcher dock).
APP_CODES = (
    "notepad",
    "notes",
    "calc",
    "settings",
    "files",
    "calendar",
    "mail",
    "terminal",
)
FOREGROUND_APPS = ("none",) + APP_CODES

APP_NAMES: dict[str, str] = {
    "notepad": "记事本",
    "notes": "便签",
    "calc": "计算器",
    "settings": "设置",
    "files": "云盘",
    "calendar": "日历",
    "mail": "邮件",
    "terminal": "终端",
}
NAME_TO_APP: dict[str, str] = {v: k for k, v in APP_NAMES.items()}
APP_SYNONYMS: dict[str, str] = {
    **NAME_TO_APP,
    "文本": "notepad",
    "文档": "notepad",
    "备忘": "notes",
    "备忘录": "notes",
    "笔记": "notes",
    "算盘": "calc",
    "控制面板": "settings",
    "偏好设置": "settings",
    "选项": "settings",
    "文件": "files",
    "网盘": "files",
    "资料库": "files",
    "日程": "calendar",
    "排期": "calendar",
    "邮箱": "mail",
    "收件箱": "mail",
    "控制台": "terminal",
    "命令行": "terminal",
    "监控": "terminal",
}

APP_TO_TARGET: dict[str, str] = {code: f"app_{code}" for code in APP_CODES}
TARGET_TO_APP: dict[str, str] = {v: k for k, v in APP_TO_TARGET.items()}

# Visual target vocabulary localized by DuplexVision in arena-local [0, 960) x [0, 600) pixels.
LAUNCHER_TARGETS = tuple(APP_TO_TARGET[c] for c in APP_CODES) + ("page_flip",)
EDITOR_TARGETS = (
    "notepad_editor",
    "notes_input",
    "notes_save",
    "notes_clear",
)
CALC_TARGETS = (
    "calc_0",
    "calc_1",
    "calc_2",
    "calc_3",
    "calc_4",
    "calc_5",
    "calc_6",
    "calc_7",
    "calc_8",
    "calc_9",
    "calc_plus",
    "calc_minus",
    "calc_mul",
    "calc_eq",
    "calc_clear",
)
SLIDER_TARGETS = (
    "slider_start",
    "slider_end",
    "slider_knob",
)
SETTINGS_TARGETS = (
    "toggle_sync",
    "toggle_notify",
    "toggle_turbo",
)
MODAL_TARGETS = (
    "modal_dismiss",
    "modal_confirm",
)

TARGETS = (
    LAUNCHER_TARGETS
    + EDITOR_TARGETS
    + CALC_TARGETS
    + SLIDER_TARGETS
    + SETTINGS_TARGETS
    + MODAL_TARGETS
)
TARGET_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(TARGETS)}

STATES = ("ready", "busy", "modal", "saved", "unfocused")
STATE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(STATES)}

ACTIONS = (
    "click",
    "double_click",
    "type",
    "drag",
    "hotkey",
    "flip_page",
    "cancel_modal",
)
ACTION_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(ACTIONS)}

VERDICTS = ("accept", "wait", "retry", "dismiss_modal")
VERDICT_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(VERDICTS)}

MODE_NAMES = (
    "duplex_full",
    "naive_parallel",
    "serial_ondemand",
    "no_verify",
    "no_preempt",
)

MEMORIZE = "@"
RECALL = "常用"

CALC_SYMBOL_TO_TARGET: dict[str, str] = {
    "0": "calc_0",
    "1": "calc_1",
    "2": "calc_2",
    "3": "calc_3",
    "4": "calc_4",
    "5": "calc_5",
    "6": "calc_6",
    "7": "calc_7",
    "8": "calc_8",
    "9": "calc_9",
    "+": "calc_plus",
    "-": "calc_minus",
    "*": "calc_mul",
    "×": "calc_mul",
    "=": "calc_eq",
    "C": "calc_clear",
    "c": "calc_clear",
}

TOGGLE_SYNONYMS: dict[str, str] = {
    "同步": "toggle_sync",
    "云同步": "toggle_sync",
    "同步开关": "toggle_sync",
    "提醒": "toggle_notify",
    "通知": "toggle_notify",
    "消息提醒": "toggle_notify",
    "加速": "toggle_turbo",
    "性能加速": "toggle_turbo",
    "极速模式": "toggle_turbo",
}


def in_arena_local(x: float, y: float) -> bool:
    """Check whether arena-local pixel coordinates fall strictly inside (960, 600)."""
    return 0.0 <= float(x) < float(ARENA_W) and 0.0 <= float(y) < float(ARENA_H)


def in_arena_screen(sx: float, sy: float) -> bool:
    """Check whether physical screen coordinates fall strictly inside ARENA_RECT."""
    left, top, right, bottom = ARENA_BBOX
    return float(left) <= float(sx) < float(right) and float(top) <= float(sy) < float(
        bottom
    )


def arena_to_screen(x: float, y: float) -> tuple[int, int]:
    """Convert arena-local (x, y) in [0, 960) x [0, 600) to physical screen (sx, sy)."""
    if not in_arena_local(x, y):
        raise ValueError(
            f"Arena-local point ({x}, {y}) outside (0..{ARENA_W}, 0..{ARENA_H})"
        )
    return round(ARENA_X + float(x)), round(ARENA_Y + float(y))


def screen_to_arena(sx: float, sy: float) -> tuple[float, float]:
    """Convert physical screen (sx, sy) inside ARENA_RECT to arena-local (x, y)."""
    return float(sx) - float(ARENA_X), float(sy) - float(ARENA_Y)


@dataclass(frozen=True)
class ActionCommand:
    """Atomic motor command consumed by Win32Driver. Coordinates are arena-local (0..960, 0..600)."""

    kind: str
    target: str = ""
    xy: tuple[float, float] | None = None
    end_xy: tuple[float, float] | None = None
    text: str | None = None
    keys: tuple[str, ...] | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in ACTIONS:
            raise ValueError(
                f"Unknown action kind {self.kind!r}; expected one of {ACTIONS}"
            )


@dataclass
class ViewPrediction:
    """Pure RGB visual prediction produced by DuplexVision on a (600, 960, 3) arena frame."""

    target_scores: dict[str, float]
    target_xy: dict[str, tuple[float, float]]
    state: str = "ready"
    state_probs: dict[str, float] = field(default_factory=dict)
    foreground_app: str = "none"
    foreground_probs: dict[str, float] = field(default_factory=dict)
    embedding: Any = None
    hidden: Any = None
    raw_scores: Any = None

    def score_of(self, target: str) -> float:
        key = APP_TO_TARGET.get(target, target)
        return float(self.target_scores.get(key, 0.0))

    def xy_of(self, target: str) -> tuple[float, float] | None:
        key = APP_TO_TARGET.get(target, target)
        return self.target_xy.get(key)

    def locate(
        self, target: str, threshold: float = 0.45
    ) -> tuple[str, tuple[float, float]]:
        """Locate target in arena-local pixels, falling back to page_flip for off-page launcher apps."""
        key = APP_TO_TARGET.get(target, target)
        if self.score_of(key) >= threshold and key in self.target_xy:
            return key, self.target_xy[key]
        if (
            key in APP_TO_TARGET.values()
            and self.score_of("page_flip") >= threshold
            and "page_flip" in self.target_xy
        ):
            return "page_flip", self.target_xy["page_flip"]
        raise LookupError(
            f"Target {target!r} (resolved {key!r}) not visible above {threshold}"
        )

    def slider_drag_endpoints(
        self, percent: float, threshold: float = 0.35
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Compute arena-local (knob_xy, goal_xy) from purely visual slider landmarks."""
        for req in ("slider_knob", "slider_start", "slider_end"):
            if self.score_of(req) < threshold or req not in self.target_xy:
                raise LookupError(f"Slider landmark {req!r} not visible")
        knob = self.target_xy["slider_knob"]
        x0, y0 = self.target_xy["slider_start"]
        x1, y1 = self.target_xy["slider_end"]
        alpha = max(0.0, min(1.0, float(percent) / 100.0))
        goal = (x0 + alpha * (x1 - x0), y0 + alpha * (y1 - y0))
        return knob, goal


@dataclass
class StepOutcome:
    """Execution & closed-loop verification record for one dispatched OS action."""

    command: ActionCommand
    dispatched: bool
    verdict: str = "accept"
    started_at: float = 0.0
    sent_at: float = 0.0
    verified_at: float = 0.0
    frame_seq_before: int = 0
    frame_seq_after: int = 0
    interrupted: bool = False
    paused_by_user: bool = False
    safety_blocked: bool = False
    receipt_mismatch: float | None = None
    retries: int = 0
    error: str = ""
    details: dict[str, Any] = field(default_factory=dict)


__all__ = [
    "ACTIONS",
    "ACTION_INDEX",
    "APP_CODES",
    "APP_NAMES",
    "APP_SYNONYMS",
    "APP_TO_TARGET",
    "ARENA_BBOX",
    "ARENA_H",
    "ARENA_RECT",
    "ARENA_SHAPE",
    "ARENA_W",
    "ARENA_X",
    "ARENA_Y",
    "CALC_SYMBOL_TO_TARGET",
    "CALC_TARGETS",
    "DATASET_DIR",
    "EDITOR_TARGETS",
    "FOREGROUND_APPS",
    "HUMAN_TAKEOVER_MARGIN_PX",
    "KILL_CORNER_PX",
    "LAUNCHER_TARGETS",
    "MEMORIZE",
    "MODAL_TARGETS",
    "MODEL_DIR",
    "MODE_NAMES",
    "NAME_TO_APP",
    "OUT",
    "RECALL",
    "ROOT",
    "SETTINGS_TARGETS",
    "SLIDER_TARGETS",
    "STATES",
    "STATE_INDEX",
    "TARGETS",
    "TARGET_INDEX",
    "TARGET_TO_APP",
    "TOGGLE_SYNONYMS",
    "VERDICTS",
    "VERDICT_INDEX",
    "ActionCommand",
    "StepOutcome",
    "ViewPrediction",
    "arena_to_screen",
    "in_arena_local",
    "in_arena_screen",
    "screen_to_arena",
]
