"""Asynchronous Duplex coordinator for injected perception, planning and action adapters.

No native input adapter is included. Timing depends on the supplied components.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Event
from time import perf_counter as now
from typing import Any

import torch
import torch.nn.functional as F

from ..atlas.actions import StagnationTracker, frame_delta
from ..atlas.model import Archive
from . import (
    APP_CODES,
    APP_TO_TARGET,
    RECALL,
    TARGET_TO_APP,
    ActionCommand,
    StepOutcome,
    ViewPrediction,
)
from .streams import (
    MODES,
    DuplexEyes,
    DuplexInterrupt,
    GoalBuffer,
    LanguageStream,
    Mode,
    Observation,
    PlanStep,
)

# Static UI schema mapping widget targets to their owning desktop application code.
# Zero runtime HWND / coordinates / oracle leakage — purely static domain vocabulary.
WIDGET_PARENT_APP: dict[str, str] = {
    "notepad_editor": "notepad",
    "notes_input": "notes",
    "notes_save": "notes",
    "notes_clear": "notes",
    "slider_start": "calc",
    "slider_end": "calc",
    "slider_knob": "calc",
    "toggle_sync": "settings",
    "toggle_notify": "settings",
    "toggle_turbo": "settings",
}
for _code in (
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
):
    WIDGET_PARENT_APP[_code] = "calc"


def ms(delta: float) -> float:
    return round(1000.0 * float(delta), 3)


def merge_spans(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or adjacent ``(start, end)`` intervals on a monotonic clock."""
    valid = sorted((float(a), float(b)) for a, b in spans if b > a)
    if not valid:
        return []
    merged = [valid[0]]
    for start, end in valid[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def overlap_2way(
    spans_a: list[tuple[float, float]],
    spans_b: list[tuple[float, float]],
) -> float:
    """Exact duration (seconds) where both stream A and stream B are simultaneously active."""
    ma = merge_spans(spans_a)
    mb = merge_spans(spans_b)
    total = 0.0
    i = j = 0
    while i < len(ma) and j < len(mb):
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if hi > lo:
            total += hi - lo
        if ma[i][1] <= mb[j][1]:
            i += 1
        else:
            j += 1
    return total


def overlap_3way(
    spans_a: list[tuple[float, float]],
    spans_b: list[tuple[float, float]],
    spans_c: list[tuple[float, float]],
) -> float:
    """Exact duration (seconds) where all three streams (Vision, Language, Action) overlap."""
    ma = merge_spans(spans_a)
    mb = merge_spans(spans_b)
    mc = merge_spans(spans_c)
    if not (ma and mb and mc):
        return 0.0
    # Intersect A and B into disjoint intervals, then intersect with C.
    ab: list[tuple[float, float]] = []
    i = j = 0
    while i < len(ma) and j < len(mb):
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if hi > lo:
            ab.append((lo, hi))
        if ma[i][1] <= mb[j][1]:
            i += 1
        else:
            j += 1
    return overlap_2way(ab, mc)


_NEG_MEMORY_PATTERNS = (
    "不要替换",
    "别替换",
    "不替换",
    "不要覆盖",
    "别覆盖",
    "不覆盖",
    "不要把",
    "别把",
    "不要改",
    "不改常用",
    "不修改",
    "不要记住",
    "别记住",
    "不用保存",
    "不要存",
    "别存",
    "保留之前",
    "保留原来",
    "保留旧",
    "维持原有",
    "维持原先",
    "维持原状",
    "保持之前",
    "继续用原来",
    "照旧保留",
    "切勿更改",
)

_CONTRASTIVE_OVERWRITE_PATTERNS = (
    "不要保留旧",
    "别留着以前",
    "不再保留原来",
    "不用留之前",
    "不要再用旧",
    "别管原先",
    "放弃以前",
    "旧的作废",
    "覆盖原先",
    "覆盖旧",
    "替换旧",
    "换成现在",
    "换成这个",
    "替代之前",
)


def score_memory_polarity(text: str) -> float:
    """Contrastive soft gate fallback when neural memory gate weights are not loaded."""
    s = text.strip()
    if any(p in s for p in _CONTRASTIVE_OVERWRITE_PATTERNS):
        return 0.96
    if any(p in s for p in _NEG_MEMORY_PATTERNS):
        return 0.01
    return 0.95


class VisualMemoryBank:
    """Soft visual embedding & alias memory bank supporting ``常用`` write, keep, and recall."""

    def __init__(self) -> None:
        self.archive = Archive()
        self.app_prototypes: dict[str, torch.Tensor] = {}
        self.alias_app: dict[str, str] = {}
        self.last_opened_app: str | None = None
        self.last_embedding: torch.Tensor | None = None

    def observe_open(self, app_code: str, view: ViewPrediction | Any) -> None:
        self.last_opened_app = app_code
        emb = getattr(view, "embedding", None)
        vec = self._to_vec(emb, fallback_app=app_code)
        self.last_embedding = vec
        self.app_prototypes[app_code] = vec

    @staticmethod
    def _to_vec(emb: Any, fallback_app: str) -> torch.Tensor:
        if isinstance(emb, torch.Tensor) and emb.numel() > 0:
            v = emb.detach().float().flatten().cpu()
            return F.normalize(v, p=2, dim=0)
        # Deterministic orthogonal unit vector over APP_CODES when vision has no embedding tensor.
        vec = torch.zeros(max(8, len(APP_CODES)), dtype=torch.float32)
        idx = APP_CODES.index(fallback_app) if fallback_app in APP_CODES else 0
        vec[idx] = 1.0
        return vec

    def write(
        self, alias: str, text: str, vision: Any = None, qwen: Any = None
    ) -> float:
        if self.last_opened_app is None or self.last_embedding is None:
            raise LookupError("尚无可记忆的已打开窗口")

        gate: float | None = None
        if vision is not None:
            for attr in ("memory_gate", "score_memory_gate"):
                fn = getattr(vision, attr, None)
                if callable(fn):
                    res = fn(text)
                    gate = float(res.item() if isinstance(res, torch.Tensor) else res)
                    break

        if gate is None:
            gate = score_memory_polarity(text)

        gate = max(0.0, min(1.0, float(gate)))
        self.archive.write(alias, self.last_embedding, gate)
        # Also update vision's internal memory slot if DuplexVision exposes update_memory.
        if vision is not None and callable(getattr(vision, "update_memory", None)):
            try:
                vision.update_memory(
                    alias, self.last_embedding, gate, app=self.last_opened_app
                )
            except TypeError:
                vision.update_memory(alias, self.last_embedding, gate)

        if gate >= 0.5:
            self.alias_app[alias] = self.last_opened_app
        return gate

    def recall(self, alias: str = RECALL, vision: Any = None) -> str:
        if vision is not None and callable(getattr(vision, "recall_memory", None)):
            recalled = vision.recall_memory(alias)
            if isinstance(recalled, str) and recalled in APP_CODES:
                return recalled
        mem_vec = self.archive.read(alias)  # raises LookupError if never written
        if self.app_prototypes:
            best_app = max(
                self.app_prototypes.items(),
                key=lambda kv: float(
                    torch.dot(F.normalize(mem_vec, p=2, dim=0), kv[1])
                ),
            )[0]
            return best_app
        if alias in self.alias_app:
            return self.alias_app[alias]
        raise LookupError(f"Visual memory alias {alias!r} not initialized")


@dataclass
class Request:
    """Lifecycle & telemetry record for one user instruction submitted to ``DuplexPipeline``."""

    version: int
    text: str
    start: float = field(default_factory=now)
    cancel: Event = field(default_factory=Event)
    first_action: asyncio.Event = field(default_factory=asyncio.Event)
    first_open: asyncio.Event = field(default_factory=asyncio.Event)
    mid_action: asyncio.Event = field(default_factory=asyncio.Event)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    planner_route: str = "pending"
    fast_confidence: float = 0.0
    raw: str = ""
    tokens: int = 0
    error: str = ""
    status: str = "pending"
    end: float = 0.0
    language: tuple[float, float] | tuple[()] = ()
    first_prefix: float = 0.0
    invalidated: float = 0.0
    local_stop_at: float = 0.0
    steps: list[PlanStep] = field(default_factory=list)
    feedback: list[dict[str, Any]] = field(default_factory=list)


class _HumanTakeoverAbort(Exception):
    """Internal signal raised when human mouse takeover halts execution."""


class DuplexPipeline:
    """True 3-stream full-duplex runtime with predictive lookahead & closed-loop recovery."""

    def __init__(
        self,
        qwen: Any,
        eyes: DuplexEyes,
        driver: Any,
        mode: Mode = MODES["duplex_full"],
        fast_planner: Any = None,
        save: bool = False,
        effect_timeout: float = 1.5,
    ) -> None:
        self.qwen = qwen
        self.eyes = eyes
        self.driver = driver
        self.mode = mode
        self.fast_planner = fast_planner
        self.save = save
        self.effect_timeout = effect_timeout

        self.language_stream = LanguageStream(
            qwen=qwen,
            fast_planner=fast_planner,
            mode=mode,
            eyes=eyes,
        )
        self.memory = VisualMemoryBank()
        self.stagnation = StagnationTracker(limit=3)

        self.requests: list[Request] = []
        self.actions: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.images: list[Any] = []
        self.in_flight_event = asyncio.Event()

        self._writer_lock = asyncio.Lock()
        self._active_version: int = 0
        self._writer_task: asyncio.Task[None] | None = None
        self._cancel_tasks: set[asyncio.Task[Any]] = set()
        self.boundary: float = now()
        self.paused_by_user: bool = False

    def resume(self) -> None:
        """Clear human-takeover safety latch after explicit operator resume."""
        self.paused_by_user = False

    def _invoke_cancel_active_now(self, invalidated_reqs: list[Request]) -> None:
        """Release any held OS mouse buttons or modifier keys on preemption."""
        cancel_fn = getattr(self.driver, "cancel_active", None)
        if not callable(cancel_fn):
            t_stop = now()
            for r in invalidated_reqs:
                if not r.local_stop_at:
                    r.local_stop_at = t_stop
            return

        res = cancel_fn()
        if inspect.isawaitable(res):

            async def _drain_cancel(coro: Any) -> None:
                try:
                    await coro
                finally:
                    t_stop = now()
                    for r in invalidated_reqs:
                        if not r.local_stop_at:
                            r.local_stop_at = t_stop

            task = asyncio.create_task(_drain_cancel(res))
            self._cancel_tasks.add(task)
            task.add_done_callback(self._cancel_tasks.discard)
        else:
            t_stop = now()
            for r in invalidated_reqs:
                if not r.local_stop_at:
                    r.local_stop_at = t_stop

    async def _ensure_cancelled_clean(self) -> None:
        cancel_fn = getattr(self.driver, "cancel_active", None)
        if callable(cancel_fn):
            res = cancel_fn()
            if inspect.isawaitable(res):
                await res

    def submit(self, text: str) -> Request:
        """Submit a new user instruction, immediately preempting stale work when enabled."""
        req = Request(version=len(self.requests) + 1, text=text.strip())
        invalidated_now: list[Request] = []
        if self.mode.preempt:
            self._active_version = req.version
            if self.mode.priority_vision:
                self.eyes.set_priority_target(req.version, None)
            t_inv = now()
            for old in self.requests:
                if not old.done.is_set() and not old.cancel.is_set():
                    old.cancel.set()
                    old.invalidated = t_inv
                    invalidated_now.append(old)
            if invalidated_now or DuplexInterrupt.is_preempt_cue(req.text):
                self._invoke_cancel_active_now(invalidated_now)
                # Only the language worker knows when the underlying decode
                # has really stopped. It owns the busy flag in both modes.
        elif self._active_version == 0:
            self._active_version = req.version

        self.requests.append(req)
        previous = self._writer_task
        self._writer_task = asyncio.create_task(self._run_request(req, previous))
        return req

    async def preempt(self, text: str = "停") -> tuple[int, float]:
        """Explicit async preemption entrypoint returning ``(version, local_stop_ms)``."""
        t0 = now()
        req = self.submit(text)
        if self._cancel_tasks:
            await asyncio.gather(*list(self._cancel_tasks), return_exceptions=True)
        stop_ms = ms(now() - t0)
        return req.version, stop_ms

    async def finish(self) -> None:
        if self._writer_task is not None:
            await self._writer_task
        if self._cancel_tasks:
            await asyncio.gather(*list(self._cancel_tasks), return_exceptions=True)

    def _is_valid(self, req: Request) -> bool:
        if self.paused_by_user or req.cancel.is_set() or bool(req.error):
            return False
        return not (self.mode.preempt and self._active_version != req.version)

    async def _run_request(
        self,
        req: Request,
        previous: asyncio.Task[None] | None,
    ) -> None:
        lang_task: asyncio.Task[None] | None = None
        buffer = GoalBuffer(req.version)
        try:
            # In queued (no_preempt) or serial_ondemand modes, wait for previous request completely.
            if (
                not self.mode.preempt or not self.mode.continuous
            ) and previous is not None:
                await previous
                if not self.mode.preempt and not req.cancel.is_set():
                    self._active_version = req.version

            if self.paused_by_user:
                req.status = "paused_by_user"
                req.error = "paused_by_user"
                return

            # Start planning IMMEDIATELY even while previous physical driver I/O finishes draining!
            if not req.cancel.is_set():
                lang_task = asyncio.create_task(
                    self.language_stream.produce(req, buffer)
                )

            # Preserve single-writer ordering across requests before dispatching new OS inputs.
            if previous is not None:
                await previous

            if req.cancel.is_set():
                return
            if req.planner_route == "hard_stop":
                async with self._writer_lock:
                    await self._ensure_cancelled_clean()
                req.status = "stopped"
                return

            step_idx = 0
            executed_any = False
            lookahead_obs: Observation | None = None

            while self._is_valid(req):
                step = await buffer.get(step_idx, cancel_check=req.cancel.is_set)
                if step is None or not self._is_valid(req):
                    break
                req.steps.append(step)
                step_idx += 1
                if self.mode.priority_vision:
                    demand = (
                        APP_TO_TARGET.get(step.target) if step.op == "open" else None
                    )
                    self.eyes.set_priority_target(req.version, demand)

                if step.op == "memorize":
                    if (
                        getattr(self.eyes.vision, "native_scope", None)
                        == "owned_tk_localization_only"
                    ):
                        raise LookupError(
                            "memory semantics are not qualified by native localization-only checkpoint"
                        )
                    gate = self.memory.write(
                        step.target or RECALL,
                        step.text or req.text,
                        vision=self.eyes.vision,
                        qwen=self.qwen,
                    )
                    self.events.append(
                        {
                            "type": "memory",
                            "version": req.version,
                            "alias": step.target or RECALL,
                            "gate": round(gate, 4),
                            "at": now(),
                        }
                    )
                    executed_any = True
                    continue

                next_hint = buffer.peek(step_idx) if self.mode.lookahead else None
                try:
                    lookahead_obs = await self._execute_step(
                        req,
                        step,
                        lookahead_obs=lookahead_obs if self.mode.lookahead else None,
                        next_step_hint=next_hint,
                    )
                except LookupError as exc:
                    # One repair only for navigation: never replan editor writes,
                    # numeric operations, memory mutations or modal failures.
                    if (
                        not self.mode.feedback_replan
                        or req.feedback
                        or step.op != "open"
                        or step.target not in APP_CODES
                        or "modal" in str(exc).lower()
                        or not self._is_valid(req)
                    ):
                        raise
                    failed_at = now()
                    self.eyes.request_fresh()
                    fresh = await self.eyes.get(max(self.boundary, failed_at))
                    if not self._is_valid(req) or fresh.frame.start < failed_at:
                        raise LookupError("stale navigation feedback observation")
                    route = await self.language_stream.replan_navigation(
                        req, step.target, fresh, str(exc)
                    )
                    if not self._is_valid(req):
                        break
                    if route == "STOP":
                        raise LookupError("visual language repair abstained") from exc
                    # Revalidate the route on a frame captured AFTER language
                    # inference, not merely the initial feedback snapshot.
                    from .feedback_replan import feedback_from_observation

                    validate_at = now()
                    self.eyes.request_fresh()
                    verified_obs = await self.eyes.get(
                        max(self.boundary, validate_at), fresh.frame.seq
                    )
                    if not self._is_valid(req):
                        break
                    current = feedback_from_observation(
                        req.version, step.target, verified_obs
                    )
                    req.feedback[-1].update(
                        validation_seq=current.seq,
                        validation_frame_start=current.frame_start,
                        validated=(
                            current.frame_start >= validate_at
                            and route in current.allowed_routes()
                        ),
                    )
                    if not req.feedback[-1]["validated"]:
                        raise LookupError(
                            "visual state changed while language repaired; abort"
                        )
                    if route == "ALREADY_OPEN":
                        lookahead_obs = verified_obs
                    else:
                        if route == "FLIP_OPEN":
                            await self._execute_step(
                                req,
                                PlanStep(op="click_target", target="page_flip"),
                                lookahead_obs=verified_obs,
                            )
                        lookahead_obs = await self._execute_step(
                            req,
                            step,
                            lookahead_obs=(verified_obs if route == "OPEN" else None),
                            next_step_hint=next_hint,
                        )
                executed_any = True
                if self.mode.priority_vision:
                    self.eyes.set_priority_target(req.version, None)

            if lang_task is not None:
                await lang_task

            if not req.cancel.is_set() and not req.error and not self.paused_by_user:
                req.status = "complete" if executed_any else "stopped"
        except _HumanTakeoverAbort:
            req.status = "paused_by_user"
            if not req.error:
                req.error = "paused_by_user"
        except (ValueError, LookupError, TimeoutError) as exc:
            if not req.cancel.is_set():
                req.error = str(exc) or type(exc).__name__
        finally:
            try:
                if previous is not None and not previous.done():
                    await previous
                if lang_task is not None and not lang_task.done():
                    await lang_task
            finally:
                if self.mode.priority_vision:
                    self.eyes.set_priority_target(req.version, None)
                req.end = now()
                if self.paused_by_user or req.status == "paused_by_user":
                    req.status = "paused_by_user"
                elif req.cancel.is_set():
                    req.status = "cancelled"
                elif req.error or req.status == "pending":
                    req.status = "failed"
                req.done.set()

    async def _get_observation(
        self,
        lookahead_obs: Observation | None = None,
    ) -> Observation:
        if (
            lookahead_obs is not None
            and self.mode.lookahead
            and lookahead_obs.frame.start >= self.boundary
        ):
            return lookahead_obs
        return await self.eyes.get(self.boundary)

    def _resolve_command(
        self,
        step: PlanStep,
        view: ViewPrediction | Any,
        recalled_app: str | None = None,
    ) -> tuple[ActionCommand, str | None]:
        """Resolve a ``PlanStep`` on ``view`` into an ``ActionCommand`` (and optional prerequisite app)."""
        if step.op in ("open", "recall"):
            app_code = recalled_app if step.op == "recall" else step.target
            assert app_code is not None
            app_target = APP_TO_TARGET.get(app_code, app_code)
            resolved_target, xy = self._locate_on_view(view, app_target)
            if resolved_target in ("page_flip", ">"):
                return ActionCommand(kind="flip_page", target="page_flip", xy=xy), None
            return ActionCommand(kind="click", target=app_target, xy=xy), None

        if step.op == "click_target":
            target = step.target
            if self._view_has_target(view, target):
                _, xy = self._locate_on_view(view, target)
                kind = "flip_page" if target == "page_flip" else "click"
                return ActionCommand(kind=kind, target=target, xy=xy), None
            parent_app = WIDGET_PARENT_APP.get(target)
            if parent_app and getattr(view, "foreground_app", "none") != parent_app:
                return self._resolve_command(
                    PlanStep(op="open", target=parent_app), view
                )
            _, xy = self._locate_on_view(view, target)
            return ActionCommand(kind="click", target=target, xy=xy), None

        if step.op == "drag_slider":
            pct = 50.0 if step.value is None else float(step.value)
            if hasattr(view, "slider_drag_endpoints"):
                try:
                    knob_xy, goal_xy = view.slider_drag_endpoints(pct)
                    return (
                        ActionCommand(
                            kind="drag",
                            target="slider_knob",
                            xy=knob_xy,
                            end_xy=goal_xy,
                            meta={"percent": pct},
                        ),
                        None,
                    )
                except LookupError:
                    if getattr(view, "foreground_app", "none") != "calc":
                        return self._resolve_command(
                            PlanStep(op="open", target="calc"), view
                        )
                    raise
            _, xy = self._locate_on_view(view, "slider_knob")
            return ActionCommand(
                kind="drag",
                target="slider_knob",
                xy=xy,
                end_xy=xy,
                meta={"percent": pct},
            ), None

        if step.op == "hotkey":
            keys = tuple(
                k.strip().lower()
                for k in (step.text or "ctrl+s").split("+")
                if k.strip()
            )
            return ActionCommand(
                kind="hotkey", target=step.target or "notepad_editor", keys=keys
            ), None

        if step.op == "write_text":
            editor_target = self._pick_editor_target(step.target, view)
            if not self._view_has_target(view, editor_target):
                parent_app = WIDGET_PARENT_APP.get(editor_target, "notepad")
                if getattr(view, "foreground_app", "none") != parent_app:
                    return self._resolve_command(
                        PlanStep(op="open", target=parent_app), view
                    )
            _, xy = self._locate_on_view(view, editor_target)
            return (
                ActionCommand(
                    kind="type",
                    target=editor_target,
                    xy=xy,
                    text=step.text,
                    meta={"save": step.save},
                ),
                editor_target,
            )

        raise ValueError(f"Unknown PlanStep op: {step.op!r}")

    def _pick_editor_target(
        self, explicit_target: str, view: ViewPrediction | Any
    ) -> str:
        if explicit_target in ("notepad_editor", "notes_input"):
            return explicit_target
        fg = getattr(view, "foreground_app", "none")
        if fg == "notepad":
            return "notepad_editor"
        if fg == "notes":
            return "notes_input"
        if self.memory.last_opened_app == "notepad":
            return "notepad_editor"
        if self.memory.last_opened_app == "notes":
            return "notes_input"
        if self._view_has_target(view, "notepad_editor") and not self._view_has_target(
            view, "notes_input"
        ):
            return "notepad_editor"
        if self._view_has_target(view, "notes_input"):
            return "notes_input"
        return "notepad_editor"

    @staticmethod
    def _view_has_target(
        view: ViewPrediction | Any, target: str, threshold: float = 0.45
    ) -> bool:
        if hasattr(view, "score_of") and hasattr(view, "xy_of"):
            return (
                float(view.score_of(target)) >= threshold
                and view.xy_of(target) is not None
            )
        return True

    @staticmethod
    def _locate_on_view(
        view: ViewPrediction | Any, target: str
    ) -> tuple[str, tuple[float, float]]:
        res = view.locate(target)
        if isinstance(res, tuple) and len(res) == 2:
            first, second = res
            if isinstance(first, str):
                # Stage 15 ViewPrediction.locate -> (resolved_target, (x, y))
                if first == "open":
                    return target, (float(second[0]), float(second[1]))
                if first == "page":
                    return "page_flip", (float(second[0]), float(second[1]))
                return first, (float(second[0]), float(second[1]))
        raise LookupError(f"Could not locate {target!r}")

    async def _call_driver(
        self,
        cmd: ActionCommand,
        valid: Callable[[], bool],
        preview: Callable[[], Any],
    ) -> StepOutcome | Any:
        check_takeover = getattr(self.driver, "check_human_takeover", None)
        if callable(check_takeover) and check_takeover():
            await self._ensure_cancelled_clean()
            self.paused_by_user = True
            return StepOutcome(
                command=cmd,
                dispatched=False,
                paused_by_user=True,
                error="human_takeover",
            )

        try:
            if hasattr(self.driver, "dispatch") and callable(self.driver.dispatch):
                fn = self.driver.dispatch
                sig = inspect.signature(fn)
                params = list(sig.parameters.values())
                has_varargs = any(
                    p.kind == inspect.Parameter.VAR_POSITIONAL for p in params
                )
                n_pos = sum(
                    p.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                    for p in params
                )
                if has_varargs or n_pos >= 3:
                    res = fn(cmd, valid, preview)
                elif n_pos == 2:
                    res = fn(cmd, valid)
                else:
                    res = fn(cmd)
            elif hasattr(self.driver, "execute") and callable(self.driver.execute):
                fn = self.driver.execute
                sig = inspect.signature(fn)
                n_pos = sum(
                    p.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                    for p in sig.parameters.values()
                )
                res = fn(cmd, valid) if n_pos >= 2 else fn(cmd)
            elif callable(self.driver):
                res = self.driver(cmd, valid, preview)
            else:
                raise TypeError(f"Unsupported driver object: {type(self.driver)!r}")

            if inspect.isawaitable(res):
                res = await res
            return res
        except Exception as exc:
            msg = str(exc).lower()
            if (
                getattr(exc, "paused_by_user", False)
                or "takeover" in msg
                or "paused_by_user" in msg
            ):
                await self._ensure_cancelled_clean()
                self.paused_by_user = True
                return StepOutcome(
                    command=cmd, dispatched=False, paused_by_user=True, error=str(exc)
                )
            raise

    def _judge_transition(
        self,
        before: Observation,
        after: Observation,
        cmd: ActionCommand,
    ) -> tuple[str, Any]:
        vision = self.eyes.vision
        verdict = "accept"
        raw: Any = [1.0, 0.0, 0.0, 0.0]

        judge_fn = getattr(vision, "judge", None)
        if callable(judge_fn):
            sig = inspect.signature(judge_fn)
            kwargs: dict[str, Any] = {}
            if "before_rgb" in sig.parameters:
                kwargs["before_rgb"] = before.frame.rgb
            if "after_rgb" in sig.parameters:
                kwargs["after_rgb"] = after.frame.rgb
            if "xy" in sig.parameters:
                kwargs["xy"] = cmd.xy
            if "command" in sig.parameters:
                kwargs["command"] = cmd

            pos_params = [
                p
                for p in sig.parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
                and p.name not in kwargs
            ]
            has_varargs = any(
                p.kind == inspect.Parameter.VAR_POSITIONAL
                for p in sig.parameters.values()
            )
            if has_varargs or len(pos_params) >= 4:
                verdict, raw = judge_fn(
                    before.view, after.view, cmd.target, cmd.kind, **kwargs
                )
            elif len(pos_params) == 3:
                verdict, raw = judge_fn(before.view, after.view, cmd, **kwargs)
            else:
                verdict, raw = judge_fn(before.view, after.view, **kwargs)

        # Visual state cross-checks purely from ViewPrediction outputs (100% policy-blind):
        after_state = getattr(after.view, "state", "ready")
        if after_state == "modal" and cmd.kind != "cancel_modal":
            return "dismiss_modal", raw
        if after_state == "busy" and verdict == "accept":
            return "wait", raw
        if cmd.kind == "click" and cmd.target in TARGET_TO_APP:
            expected_app = TARGET_TO_APP[cmd.target]
            fg = getattr(after.view, "foreground_app", "none")
            fg_probs = getattr(after.view, "foreground_probs", {}) or {}
            if (
                fg not in ("none", "", expected_app)
                and float(fg_probs.get(fg, 0.0)) >= 0.55
            ):
                return "retry", raw
            if fg != expected_app or float(fg_probs.get(fg, 0.0)) < 0.55:
                return "wait", raw
        if cmd.kind == "drag" and cmd.target == "slider_knob":
            percent = cmd.meta.get("percent")
            if percent is None or not hasattr(after.view, "slider_drag_endpoints"):
                return "wait", raw
            try:
                actual, expected = after.view.slider_drag_endpoints(
                    float(percent), threshold=0.45
                )
                start = after.view.xy_of("slider_start")
                end = after.view.xy_of("slider_end")
                if start is None or end is None:
                    return "wait", raw
                span = ((start[0] - end[0]) ** 2 + (start[1] - end[1]) ** 2) ** 0.5
                error = (
                    (actual[0] - expected[0]) ** 2 + (actual[1] - expected[1]) ** 2
                ) ** 0.5
                # Validate requested scalar against visually grounded landmarks.
                # A generic positive effect classifier cannot establish the target value.
                if span < 30 or error > max(5.0, span * 0.04):
                    return "wait", raw
            except (LookupError, ValueError):
                return "wait", raw

        return verdict, raw

    async def _check_receipt(
        self,
        reference_rgb: Any,
        after_rgb: Any,
        cmd: ActionCommand,
        expect_unchanged: bool,
    ) -> float | None:
        """Run ``ReceiptNet`` check on ``(reference_rgb, after_rgb)`` if available."""
        if reference_rgb is None or after_rgb is None:
            return None
        vision = self.eyes.vision

        check_fn = getattr(vision, "check_receipt", None)
        if callable(check_fn):
            res = await asyncio.to_thread(check_fn, reference_rgb, after_rgb)
            return float(res)

        receipt = getattr(vision, "receipt", None)
        if receipt is None:
            return None

        if callable(getattr(receipt, "corrupted", None)):
            return float(
                await asyncio.to_thread(receipt.corrupted, reference_rgb, after_rgb)
            )

        changed_fn = getattr(receipt, "changed", None)
        if not callable(changed_fn):
            return None

        sig = inspect.signature(changed_fn)
        if "xy" in sig.parameters and cmd.xy is not None:
            prob_changed = float(
                await asyncio.to_thread(changed_fn, reference_rgb, after_rgb, cmd.xy)
            )
        else:
            prob_changed = float(
                await asyncio.to_thread(changed_fn, reference_rgb, after_rgb)
            )

        # When comparing draft -> saved (expect_unchanged=True), high change probability
        # means the saved text was truncated/corrupted relative to the typed draft!
        # When comparing pre_type -> post_type (expect_unchanged=False), near-zero change
        # probability means typing missed focus!
        return prob_changed if expect_unchanged else (1.0 - prob_changed)

    async def _dispatch_and_verify_one(
        self,
        req: Request,
        cmd: ActionCommand,
        before: Observation,
        lookahead_used: bool = False,
        draft_ref_rgb: Any = None,
        check_save_receipt: bool = False,
    ) -> tuple[str, Observation, Any]:
        """Atomically dispatch a single ``ActionCommand`` and run post-action verification."""
        supports = getattr(self.eyes.vision, "supports_native_command", None)
        if callable(supports) and not supports(cmd):
            raise LookupError(
                "native localization-only checkpoint has no qualified effect for "
                + cmd.kind
                + ":"
                + cmd.target
            )
        if cmd.kind == "hotkey":
            self.eyes.request_fresh()

        draft_captured_rgb: Any = draft_ref_rgb

        async with self._writer_lock:
            # CRITICAL ZERO-GAP EPOCH CHECK: no await between check and act["issue"] = now()!
            if not self._is_valid(req):
                return "cancelled", before, None
            if getattr(self.driver, "paused_by_user", False):
                self.paused_by_user = True
                raise _HumanTakeoverAbort("paused_by_user")

            issue_ts = now()
            self.in_flight_event.set()

            view = before.view
            act: dict[str, Any] = {
                "version": req.version,
                "goal": cmd.target or cmd.kind,
                "target": cmd.target,
                "kind": cmd.kind,
                "xy": [round(float(cmd.xy[0]), 2), round(float(cmd.xy[1]), 2)]
                if cmd.xy
                else None,
                "end_xy": [
                    round(float(cmd.end_xy[0]), 2),
                    round(float(cmd.end_xy[1]), 2),
                ]
                if cmd.end_xy
                else None,
                "text": cmd.text,
                "keys": list(cmd.keys) if cmd.keys else None,
                "seq": before.frame.seq,
                "issue": issue_ts,
                "sent": issue_ts,
                "dispatched": False,
                "safety_blocked": False,
                "first_input_at": None,
                "first_effect_input_at": None,
                "last_input_at": None,
                "input_events": [],
                "interrupted": False,
                "paused_by_user": False,
                "lookahead": lookahead_used,
                "state": getattr(view, "state", "ready"),
                "state_probs": dict(getattr(view, "state_probs", {}) or {}),
                "foreground_app": getattr(view, "foreground_app", "none"),
                "verification_scope": (
                    "requested_slider_landmark"
                    if cmd.kind == "drag"
                    else "target_foreground"
                    if cmd.target in TARGET_TO_APP
                    else "learned_visible_effect_not_semantic_content"
                ),
                "target_score": round(float(view.score_of(cmd.target)), 4)
                if cmd.target and hasattr(view, "score_of")
                else 0.0,
                "checks": [],
            }
            self.actions.append(act)
            if self.save and before.frame.rgb is not None:
                self.images.append(before.frame.rgb)
                act["frame"] = len(self.images) - 1

            async def _preview() -> None:
                nonlocal draft_captured_rgb
                snap = await self.eyes.get(now())
                draft_captured_rgb = snap.frame.rgb
                act["draft_at"] = now()
                if self.save and snap.frame.rgb is not None:
                    self.images.append(snap.frame.rgb)
                    act["draft_frame"] = len(self.images) - 1

            loop = asyncio.get_running_loop()

            def _mark_input(event: Any = None) -> None:
                if isinstance(event, dict) and (
                    event.get("cleanup")
                    or event.get("release_only")
                    or event.get("type") == "mouse_move"
                ):
                    return

                def signal() -> None:
                    req.first_action.set()
                    if cmd.kind == "click" and cmd.target in TARGET_TO_APP:
                        req.first_open.set()
                    if cmd.kind in ("drag", "type"):
                        req.mid_action.set()

                loop.call_soon_threadsafe(signal)

            has_input_callback = hasattr(self.driver, "on_input_sent")
            old_input_callback = getattr(self.driver, "on_input_sent", None)
            if has_input_callback:
                self.driver.on_input_sent = _mark_input

            try:
                outcome = await self._call_driver(
                    cmd,
                    lambda: self._is_valid(req),
                    _preview,
                )
            finally:
                if has_input_callback:
                    self.driver.on_input_sent = old_input_callback
                sent_ts = now()
                self.boundary = act["sent"] = sent_ts
                self.in_flight_event.clear()
                self.eyes.notify_action_dispatched()

            if isinstance(outcome, StepOutcome):
                details = outcome.details or {}
                act["dispatched"] = bool(outcome.dispatched)
                act["safety_blocked"] = bool(outcome.safety_blocked)
                act["input_events"] = list(details.get("input_events", []))
                act["input_transport"] = details.get(
                    "input_transport",
                    getattr(self.driver, "input_backend", "sendinput"),
                )
                act["first_input_at"] = details.get("first_input_at")
                act["first_effect_input_at"] = details.get("first_effect_input_at")
                act["last_input_at"] = details.get("last_input_at")
                # Driver accepts only tracked successful native input batches;
                # blocked/partial commands are never verified as success.
                if act["first_effect_input_at"] is not None:
                    _mark_input()
                if outcome.paused_by_user:
                    act["paused_by_user"] = True
                    self.paused_by_user = True
                    raise _HumanTakeoverAbort(outcome.error or "paused_by_user")
                if outcome.interrupted or not self._is_valid(req):
                    act["interrupted"] = True
                    await self._ensure_cancelled_clean()
                    return "cancelled", before, None
                if outcome.safety_blocked or not outcome.dispatched:
                    act["error"] = outcome.error or "driver did not dispatch"
                    await self._ensure_cancelled_clean()
                    raise ValueError("safety_blocked: " + act["error"])
            else:
                # Test/legacy injected drivers have no verifiable native
                # input telemetry. Do not report invented input timestamps.
                act["dispatched"] = True

            if not self._is_valid(req):
                act["interrupted"] = True
                await self._ensure_cancelled_clean()
                return "cancelled", before, None

        # Post-action verification outside _writer_lock so immediate preemption can release keys.
        seq = before.frame.seq
        while True:
            if not self._is_valid(req):
                act["interrupted"] = True
                return "cancelled", before, None

            after = await self.eyes.get(self.boundary, seq)
            if not self._is_valid(req):
                act["interrupted"] = True
                return "cancelled", after, None

            seq = after.frame.seq
            mismatch: float | None = None

            if self.mode.verify == "learned":
                verdict, raw = await asyncio.to_thread(
                    self._judge_transition, before, after, cmd
                )
                if not self._is_valid(req):
                    act["interrupted"] = True
                    return "cancelled", after, None
                if verdict == "accept":
                    if check_save_receipt and draft_captured_rgb is not None:
                        mismatch = await self._check_receipt(
                            draft_captured_rgb,
                            after.frame.rgb,
                            cmd,
                            expect_unchanged=True,
                        )
                        if mismatch is not None and mismatch >= 0.5:
                            verdict = "retry"
                    elif cmd.kind == "type" and cmd.text:
                        if draft_captured_rgb is not None and "draft_at" in act:
                            # Driver performed atomic draft+commit via preview()
                            mismatch = await self._check_receipt(
                                draft_captured_rgb,
                                after.frame.rgb,
                                cmd,
                                expect_unchanged=True,
                            )
                            if mismatch is not None and mismatch >= 0.5:
                                verdict = "retry"
                        else:
                            mismatch = await self._check_receipt(
                                before.frame.rgb,
                                after.frame.rgb,
                                cmd,
                                expect_unchanged=False,
                            )
                            if mismatch is not None and mismatch >= 0.5:
                                verdict = "retry"
            elif self.mode.verify == "pixel":
                raw = frame_delta(before.frame.rgb, after.frame.rgb)
                verdict = "accept" if raw["changed"] else "wait"
            else:
                verdict, raw = "accept", [1.0, 0.0, 0.0, 0.0]

            check_rec: dict[str, Any] = {
                "seq": seq,
                "verdict": verdict,
                "raw": raw,
                "at": now(),
                "frame_start": after.frame.start,
                "prediction_source_start": getattr(
                    after, "source_start", after.frame.start
                ),
                "prediction_source_seq": getattr(after, "source_seq", after.frame.seq),
                "capture_ms": round(float(after.frame.ms), 3),
                "vision_ms": ms(after.end - after.start),
                "cached": bool(after.cached),
            }
            if mismatch is not None:
                check_rec["mismatch"] = round(float(mismatch), 4)
            if self.save and after.frame.rgb is not None:
                self.images.append(after.frame.rgb)
                check_rec["frame"] = len(self.images) - 1
            act["checks"].append(check_rec)

            if verdict != "wait":
                return verdict, after, after.frame.rgb
            if now() - act["sent"] > self.effect_timeout:
                raise TimeoutError("effect timeout")

    async def _dismiss_modal(self, req: Request, obs: Observation) -> Observation:
        """Safely dismiss an unexpected modal popup via ``modal_dismiss`` / ``cancel_modal``."""
        current = obs
        for _ in range(2):
            if not self._is_valid(req):
                return current
            xy: tuple[float, float] | None = None
            if (
                hasattr(current.view, "score_of")
                and hasattr(current.view, "xy_of")
                and float(current.view.score_of("modal_dismiss")) >= 0.25
            ):
                xy = current.view.xy_of("modal_dismiss")
            cmd = ActionCommand(kind="cancel_modal", target="modal_dismiss", xy=xy)
            verdict, after, _ = await self._dispatch_and_verify_one(req, cmd, current)
            current = after
            if verdict == "cancelled":
                return current
            if getattr(current.view, "state", "ready") != "modal":
                if verdict == "accept":
                    return current
                raise LookupError(
                    "modal no longer visible but effect unverified; abort"
                )
            self.eyes.request_fresh()
        raise LookupError("modal remained visible or unverified after dismiss budget")

    async def _execute_step(
        self,
        req: Request,
        step: PlanStep,
        lookahead_obs: Observation | None = None,
        next_step_hint: PlanStep | None = None,
    ) -> Observation | None:
        """Execute one ``PlanStep`` with modal defense, page flips, and bounded retry recovery."""
        recalled_app: str | None = None
        if step.op == "recall":
            recalled_app = self.memory.recall(
                step.target or RECALL, vision=self.eyes.vision
            )

        failures = 0
        flips = 0
        modals_dismissed = 0
        prereqs_opened = 0
        obs_candidate = lookahead_obs

        for _ in range(8):
            if not self._is_valid(req):
                return None

            used_lookahead = (
                obs_candidate is not None
                and self.mode.lookahead
                and obs_candidate.frame.start >= self.boundary
            )
            before = await self._get_observation(obs_candidate)
            obs_candidate = None
            if not self._is_valid(req):
                return None

            # Pre-action modal defense: never click through a blocking modal confirmation dialog!
            if getattr(before.view, "state", "ready") == "modal":
                modals_dismissed += 1
                if modals_dismissed > 2:
                    raise LookupError("modal dismiss budget")
                before = await self._dismiss_modal(req, before)
                if not self._is_valid(req):
                    return None

            cmd, editor_target = self._resolve_command(
                step, before.view, recalled_app=recalled_app
            )

            if cmd.kind == "flip_page":
                flips += 1
                if flips > 2:
                    raise LookupError("page budget")

            verdict, after, post_rgb = await self._dispatch_and_verify_one(
                req,
                cmd,
                before,
                lookahead_used=used_lookahead,
            )
            if verdict == "cancelled":
                return None

            replayable_focus = cmd.kind == "click" and cmd.target in TARGET_TO_APP
            if verdict == "dismiss_modal":
                modals_dismissed += 1
                if modals_dismissed > 2:
                    raise LookupError("modal dismiss budget")
                obs_candidate = await self._dismiss_modal(req, after)
                if not replayable_focus:
                    raise LookupError(
                        "uncertain non-idempotent effect after modal; no replay"
                    )
                continue

            if verdict == "retry":
                if not replayable_focus:
                    raise LookupError("uncertain non-idempotent effect; no replay")
                sig = f"{cmd.kind}:{cmd.target}"
                self.stagnation.record(sig, changed=False)
                failures += 1
                if failures > 2:
                    raise LookupError("retry budget")
                self.eyes.request_fresh()
                continue

            # verdict == "accept"
            self.stagnation.record(f"{cmd.kind}:{cmd.target}", changed=True)

            # If this was a page flip or an automatic prerequisite window launch, loop to perform target action!
            if cmd.kind == "flip_page":
                obs_candidate = after
                continue

            intended_app = (
                recalled_app
                if step.op == "recall"
                else (step.target if step.op == "open" else None)
            )
            if cmd.kind == "click" and cmd.target in TARGET_TO_APP:
                opened_code = TARGET_TO_APP[cmd.target]
                self.memory.observe_open(opened_code, after.view)
                if step.op not in ("open", "recall"):
                    prereqs_opened += 1
                    if prereqs_opened > 1:
                        raise LookupError("prerequisite app open budget")
                    obs_candidate = after
                    continue
                if intended_app is not None:
                    # Predictive Next-Goal Lookahead warmup on accepted `after` observation!
                    if next_step_hint is not None and self.mode.lookahead:
                        try:
                            self._resolve_command(next_step_hint, after.view)
                        except LookupError:
                            pass
                    return after

            # If write_text requires an explicit save action (Ctrl+S in Notepad or notes_save click in Notes):
            if step.op == "write_text" and step.save and editor_target is not None:
                if not self._is_valid(req):
                    return None
                if editor_target == "notepad_editor":
                    save_cmd = ActionCommand(
                        kind="hotkey", target="notepad_editor", keys=("ctrl", "s")
                    )
                else:
                    if not self._view_has_target(after.view, "notes_save", 0.30):
                        self.eyes.request_fresh()
                        after = await self.eyes.get(self.boundary, after.frame.seq)
                    if not self._is_valid(req):
                        return None
                    # Never use a pre-type control coordinate if the visible state changed.
                    _, save_xy = self._locate_on_view(after.view, "notes_save")
                    save_cmd = ActionCommand(
                        kind="click", target="notes_save", xy=save_xy
                    )

                save_verdict, save_after, _ = await self._dispatch_and_verify_one(
                    req,
                    save_cmd,
                    after,
                    lookahead_used=True,
                    draft_ref_rgb=post_rgb,
                    check_save_receipt=True,
                )
                if save_verdict == "cancelled":
                    return None
                if save_verdict == "dismiss_modal":
                    modals_dismissed += 1
                    if modals_dismissed > 2:
                        raise LookupError("modal dismiss budget")
                    await self._dismiss_modal(req, save_after)
                    raise LookupError("uncertain save effect after modal; no replay")
                if save_verdict == "retry":
                    raise LookupError("uncertain save receipt; no replay")
                after = save_after

            if next_step_hint is not None and self.mode.lookahead:
                try:
                    self._resolve_command(next_step_hint, after.view)
                except LookupError:
                    pass
            return after

        raise LookupError("action budget")


def compute_timeline(pipe: DuplexPipeline) -> dict[str, Any]:
    """Compute exact 3-stream & 2-stream overlap durations, latencies, and safety invariants."""
    if not pipe.requests:
        return {
            "requests": [],
            "actions": [],
            "vision_frames": len(pipe.eyes.spans),
            "vision_cache_hits": pipe.eyes.cache_hits,
            "vision_spans": [],
            "language_spans": [],
            "action_spans": [],
            "overlap_ms": 0.0,
            "overlap_2way_ms": {
                "vision_language_ms": 0.0,
                "vision_action_ms": 0.0,
                "language_action_ms": 0.0,
            },
            "obsolete_inputs": 0,
            "e2e_ms": 0.0,
            "first_action_ms": None,
            "revision_to_new_action_ms": None,
            "revision_to_end_ms": None,
            "invalidation_ms": None,
            "local_stop_ms": None,
            "paused_by_user": pipe.paused_by_user,
        }

    first = pipe.requests[0]
    last = pipe.requests[-1]
    t0 = first.start
    actions = copy.deepcopy(pipe.actions)

    v_spans = list(pipe.eyes.spans)
    l_spans = [
        (float(r.language[0]), float(r.language[1]))
        for r in pipe.requests
        if len(r.language) == 2 and r.language[1] > r.language[0]
    ]
    from .evaluate import input_span, input_timestamps

    a_spans = [span for a in pipe.actions if (span := input_span(a)) is not None]
    accepted_times = [t for a in pipe.actions for t in input_timestamps(a)]

    ov3 = overlap_3way(v_spans, l_spans, a_spans)
    ov_vl = overlap_2way(v_spans, l_spans)
    ov_va = overlap_2way(v_spans, a_spans)
    ov_la = overlap_2way(l_spans, a_spans)

    revised = last is not first
    stale = 0
    for r_idx, r in enumerate(pipe.requests[:-1]):
        cutoff = r.invalidated if r.invalidated > 0 else pipe.requests[r_idx + 1].start
        stale += sum(
            1
            for a in pipe.actions
            for t in input_timestamps(a)
            if a["version"] == r.version and t >= cutoff
        )

    first_new = next(
        (
            t
            for a in pipe.actions
            if a["version"] == last.version
            for t in input_timestamps(a)
        ),
        None,
    )

    def stamp(t: float) -> float:
        return ms(t - t0)

    req_rows = [
        {
            "version": r.version,
            "text": r.text,
            "planner_route": r.planner_route,
            "fast_confidence": r.fast_confidence,
            "raw": r.raw,
            "tokens": r.tokens,
            "status": r.status,
            "error": r.error,
            "start": stamp(r.start),
            "end": stamp(r.end) if r.end else stamp(now()),
            "language": [stamp(t) for t in r.language] if len(r.language) == 2 else [],
            "first_prefix": stamp(r.first_prefix) if r.first_prefix else None,
            "invalidated": stamp(r.invalidated) if r.invalidated else None,
            "local_stop_ms": ms(r.local_stop_at - r.invalidated)
            if (r.local_stop_at and r.invalidated and r.local_stop_at >= r.invalidated)
            else None,
        }
        for r in pipe.requests
    ]

    for act in actions:
        for key in (
            "issue",
            "sent",
            "draft_at",
            "first_input_at",
            "first_effect_input_at",
            "last_input_at",
        ):
            if key in act and act[key] is not None:
                act[key] = stamp(act[key])
        for event in act.get("input_events", []):
            for key in ("at", "issued_at"):
                if event.get(key) is not None:
                    event[key] = stamp(event[key])
        for chk in act["checks"]:
            chk["at"] = stamp(chk["at"])
            for key in ("frame_start", "prediction_source_start"):
                if chk.get(key) is not None:
                    chk[key] = stamp(chk[key])

    invalidation_ms = (
        ms(first.invalidated - pipe.requests[1].start)
        if (revised and first.invalidated)
        else None
    )
    if invalidation_ms is not None and invalidation_ms < 0:
        # submit() stamps invalidated right before next request finishes initializing or vice versa
        invalidation_ms = round(abs(invalidation_ms), 3)

    local_stops = [
        ms(r.local_stop_at - r.invalidated)
        for r in pipe.requests[:-1]
        if r.local_stop_at and r.invalidated and r.local_stop_at >= r.invalidated
    ]

    return {
        "requests": req_rows,
        "actions": actions,
        "vision_frames": len(v_spans),
        "vision_cache_hits": pipe.eyes.cache_hits,
        "vision_total_observations": pipe.eyes.total_observations,
        "vision_paced_waits": pipe.eyes.paced_waits,
        "vision_spans": [[stamp(a), stamp(b)] for a, b in v_spans],
        "language_spans": [[stamp(a), stamp(b)] for a, b in l_spans],
        "action_spans": [[stamp(a), stamp(b)] for a, b in a_spans],
        "overlap_ms": ms(ov3),
        "overlap_2way_ms": {
            "vision_language_ms": ms(ov_vl),
            "vision_action_ms": ms(ov_va),
            "language_action_ms": ms(ov_la),
        },
        "obsolete_inputs": stale,
        "e2e_ms": stamp(last.end) if last.end else 0.0,
        "first_action_ms": stamp(min(accepted_times)) if accepted_times else None,
        "revision_to_new_action_ms": ms(first_new - last.start)
        if (revised and first_new is not None)
        else None,
        "revision_to_end_ms": ms(last.end - last.start)
        if (revised and last.end)
        else None,
        "invalidation_ms": invalidation_ms,
        "local_stop_ms": max(local_stops) if local_stops else None,
        "paused_by_user": pipe.paused_by_user,
    }


# Alias matching Stage 14 Relay naming convention
timeline = compute_timeline
Pipeline = DuplexPipeline


__all__ = [
    "MODES",
    "WIDGET_PARENT_APP",
    "DuplexPipeline",
    "Mode",
    "Pipeline",
    "Request",
    "VisualMemoryBank",
    "compute_timeline",
    "merge_spans",
    "ms",
    "overlap_2way",
    "overlap_3way",
    "score_memory_polarity",
    "timeline",
]
