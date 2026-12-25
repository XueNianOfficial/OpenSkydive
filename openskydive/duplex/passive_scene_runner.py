"""Single-window passive capture protocol; no GUI or Win32 imports.

The GUI owner publishes at most one immutable READY generation. The writer
returns a receipt for the actual captured witness, never an inferred label.
Only receipts accepted before the deadline become dataset records.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from typing import Callable, Protocol

import numpy as np

from . import ARENA_H, ARENA_W, FOREGROUND_APPS, STATES, TARGETS, TARGET_INDEX

DOMAIN = "native_singlewindow_passive_v1"
BACKEND = "owned_hwnd_printwindow"
INPUT_BACKEND = "passive_only_no_input"
WITNESS_H = 24
FULL_H = ARENA_H + WITNESS_H
WITNESS_CELL_W = 20
WITNESS_NBITS = 48
WITNESS_MAGIC = 0xD3
WITNESS_ZERO = (224, 32, 176)
WITNESS_ONE = (24, 232, 208)
MAX_SCENES = 512


def canonical_json(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


@dataclass(frozen=True)
class SceneSpec:
    scene_id: str
    split: str
    seed: int
    layout_family: str
    font_family: str
    app: str
    state: str
    page: int
    theme: int
    slider_value: int = 47
    toggles: tuple[bool, bool, bool] = (False, True, False)

    def __post_init__(self) -> None:
        if (not self.scene_id or not self.layout_family or not self.font_family or
                self.split not in ("train", "val") or self.app not in FOREGROUND_APPS or
                self.state not in STATES or self.page not in (0, 1) or self.theme not in (0, 1, 2)
                or type(self.seed) is not int or not 0 <= self.slider_value <= 100
                or type(self.toggles) is not tuple or len(self.toggles) != 3
                or any(type(x) is not bool for x in self.toggles)):
            raise ValueError("Invalid immutable scene specification")


@dataclass(frozen=True)
class TargetBox:
    name: str
    xyxy: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if self.name not in TARGET_INDEX or type(self.xyxy) is not tuple or len(self.xyxy) != 4:
            raise ValueError("Unknown target or non-immutable target bounds")
        x0, y0, x1, y1 = self.xyxy
        if not all(math.isfinite(x) for x in self.xyxy) or not (
            0 <= x0 < x1 <= ARENA_W and 0 <= y0 < y1 <= ARENA_H
        ):
            raise ValueError("Target bounds lie outside cropped content")

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.xyxy
        return (x0 + x1) / 2, (y0 + y1) / 2


@dataclass(frozen=True)
class SceneOracle:
    scene_id: str
    app: str
    state: str
    page: int
    layout_family: str
    font_family: str
    targets: tuple[TargetBox, ...]
    content_size: tuple[int, int] = (ARENA_W, ARENA_H)

    def __post_init__(self) -> None:
        if (self.app not in FOREGROUND_APPS or self.state not in STATES or self.page not in (0, 1)
                or type(self.targets) is not tuple or not self.targets
                or any(not isinstance(t, TargetBox) for t in self.targets)
                or len({t.name for t in self.targets}) != len(self.targets)
                or self.content_size != (ARENA_W, ARENA_H)):
            raise ValueError("Invalid immutable scene oracle")
        if tuple(sorted(self.targets, key=lambda t: TARGET_INDEX[t.name])) != self.targets:
            raise ValueError("Oracle target order must be canonical")


def validate_oracle(spec: SceneSpec, oracle: SceneOracle) -> None:
    if not isinstance(oracle, SceneOracle) or (oracle.scene_id, oracle.app, oracle.state,
        oracle.page, oracle.layout_family, oracle.font_family) != (spec.scene_id, spec.app,
        spec.state, spec.page, spec.layout_family, spec.font_family):
        raise ValueError("Stable rendered oracle disagrees with requested scene")


def scene_digest(spec: SceneSpec, oracle: SceneOracle) -> str:
    validate_oracle(spec, oracle)
    return sha256(canonical_json({"spec": asdict(spec), "oracle": asdict(oracle)})).hexdigest()


def witness_hex(generation: int, digest: str) -> str:
    if type(generation) is not int or not 0 < generation <= MAX_SCENES or not is_hash(digest):
        raise ValueError("Invalid generation or scene digest")
    return f"{WITNESS_MAGIC:02x}{generation:04x}{digest[:6]}"


def witness_bits(encoded: str) -> tuple[int, ...]:
    if not isinstance(encoded, str) or len(encoded) != WITNESS_NBITS // 4:
        raise ValueError("Invalid witness width")
    try:
        value = int(encoded, 16)
    except ValueError as exc:
        raise ValueError("Invalid witness encoding") from exc
    if f"{value:012x}" != encoded or value >> 40 != WITNESS_MAGIC:
        raise ValueError("Invalid witness canonical magic")
    return tuple((value >> shift) & 1 for shift in range(WITNESS_NBITS - 1, -1, -1))


def decode_visual_witness(header: np.ndarray) -> str:
    """Read every 20px cell in the *captured* 960x24 header; no metadata fallback."""
    if header.shape != (WITNESS_H, ARENA_W, 3) or header.dtype != np.uint8:
        raise ValueError("Invalid owned witness RGB shape/dtype")
    colors = np.asarray((WITNESS_ZERO, WITNESS_ONE), dtype=np.int16)
    result = 0
    for cell in range(WITNESS_NBITS):
        center = cell * WITNESS_CELL_W + WITNESS_CELL_W // 2
        patch = header[8:16, center-4:center+4].astype(np.int16)
        # Validate all 64 interior pixels, not a single aliased sample.
        error = np.max(np.abs(patch[..., None, :] - colors[None, None, :, :]), axis=-1)
        mask = np.all(error <= 24, axis=(0, 1))
        if int(mask.sum()) != 1:
            raise ValueError(f"Ambiguous/missing visual witness cell {cell}")
        result = (result << 1) | int(mask[1])
    decoded = f"{result:012x}"
    witness_bits(decoded)
    return decoded


def is_hash(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def frame_ref(generation: int) -> str:
    return f"frames/generation-{generation:05d}.npz"


@dataclass(frozen=True)
class ReadyScene:
    generation: int
    spec: SceneSpec
    oracle: SceneOracle
    scene_digest: str
    witness_hex: str
    published_at: float
    deadline: float


@dataclass(frozen=True)
class CaptureAck:
    generation: int
    scene_digest: str
    witness_hex: str  # extracted from actual RGB, not requested echo
    frame_ref: str
    rgb_sha256: str
    file_sha256: str
    capture_start: float
    capture_end: float
    persisted_at: float
    before_generation: int
    after_generation: int


@dataclass(frozen=True)
class CaptureFailure:
    generation: int
    reason: str


@dataclass(frozen=True)
class AcceptedScene:
    ready: ReadyScene
    ack: CaptureAck
    accepted_at: float


@dataclass(frozen=True)
class SceneEvent:
    kind: str
    generation: int
    at: float
    detail: str = ""


@dataclass(frozen=True)
class CollectionResult:
    complete: bool
    reason: str
    accepted: tuple[AcceptedScene, ...]
    events: tuple[SceneEvent, ...]


class LayoutPending(RuntimeError):
    """The owned layout has not yet reached its declared dimensions."""


class SceneRenderer(Protocol):
    def apply(self, spec: SceneSpec) -> None: ...
    def oracle(self, spec: SceneSpec) -> SceneOracle: ...
    def witness(self, bits: tuple[int, ...]) -> None: ...


class PassiveController:
    """One-slot GUI-side FSM; callbacks must be nonblocking.

    schedule() is the GUI event loop's after(); publish_ready()/take_ack()
    are nonblocking queue operations. The clock is shared with the writer.
    No disk, capture, socket, nested loop or waiting is done here.
    """
    def __init__(self, scenes: tuple[SceneSpec, ...],
                 scheduler: Callable[[int, Callable[[], None]], object],
                 now: Callable[[], float], renderer: SceneRenderer,
                 publish_ready: Callable[[ReadyScene], None],
                 take_ack: Callable[[], object | None], alive_input: Callable[[], bool],
                 on_finish: Callable[[CollectionResult], None], *, settle_ms: int = 40,
                 poll_ms: int = 10, render_timeout_s: float = 3., capture_timeout_s: float = 3.) -> None:
        if (type(scenes) is not tuple or not 1 <= len(scenes) <= MAX_SCENES or
            len({s.scene_id for s in scenes}) != len(scenes) or len({s.seed for s in scenes}) != len(scenes)
            or not 1 <= poll_ms <= settle_ms <= 1000
            or not 0 < render_timeout_s <= 15 or not 0 < capture_timeout_s <= 15
            or render_timeout_s <= 2 * settle_ms / 1000):
            raise ValueError("Invalid bounded collection protocol configuration")
        self.scenes = scenes
        self.schedule, self.now, self.renderer = scheduler, now, renderer
        self.publish_ready, self.take_ack, self.alive_input, self.on_finish = publish_ready, take_ack, alive_input, on_finish
        self.settle_s, self.poll_ms = settle_ms/1000, poll_ms
        self.render_timeout_s, self.capture_timeout_s = render_timeout_s, capture_timeout_s
        self.phase = "new"
        self.index = 0
        self.deadline = self.not_before = 0.
        self.first_oracle: SceneOracle | None = None
        self.ready: ReadyScene | None = None
        self.accepted: list[AcceptedScene] = []
        self.events: list[SceneEvent] = []
        self.result: CollectionResult | None = None

    @property
    def generation(self) -> int:
        return min(self.index + 1, len(self.scenes))

    def log(self, kind: str, detail: str = "") -> None:
        self.events.append(SceneEvent(kind, self.generation, self.now(), detail))

    def start(self) -> None:
        if self.phase != "new":
            raise RuntimeError("Controller may only start once")
        self.phase = "next"
        self.log("schedule_start")
        self.schedule(0, self._tick)

    def abort(self, reason: str) -> None:
        if self.result is not None:
            return
        self.log("abort", str(reason)[:300])
        self._finish(False, str(reason)[:300])

    def _finish(self, complete: bool, reason: str) -> None:
        self.phase = "finished"
        self.result = CollectionResult(complete, reason, tuple(self.accepted), tuple(self.events))
        self.on_finish(self.result)

    def _validate_ack(self, ack: object, now: float) -> CaptureAck:
        ready = self.ready
        if not isinstance(ack, CaptureAck) or ready is None:
            raise ValueError("Malformed ACK")
        if (type(ack.generation) is not int or ack.generation != ready.generation
                or type(ack.before_generation) is not int or type(ack.after_generation) is not int
                or ack.before_generation != ready.generation or ack.after_generation != ready.generation
                or ack.scene_digest != ready.scene_digest or ack.witness_hex != ready.witness_hex
                or ack.frame_ref != frame_ref(ready.generation) or not is_hash(ack.rgb_sha256)
                or not is_hash(ack.file_sha256)):
            raise ValueError("ACK generation/digest/visual witness/file identity mismatch")
        times = (ack.capture_start, ack.capture_end, ack.persisted_at)
        if (any(type(v) not in (float, int) or not math.isfinite(v) for v in times) or not
                ready.published_at <= ack.capture_start < ack.capture_end <= ack.persisted_at <= now < ready.deadline):
            raise ValueError("ACK timestamp outside the live READY interval")
        return ack

    def _tick(self) -> None:
        if self.result is not None:
            return
        try:
            if not self.alive_input():
                self.abort("User input/session changed")
                return
            t = self.now()
            message = self.take_ack()
            if message is not None:
                if self.phase != "waiting_ack":
                    raise ValueError("Unsolicited/duplicate ACK outside live READY")
                if isinstance(message, CaptureFailure):
                    raise RuntimeError(f"Capture writer failed generation {message.generation}: {message.reason[:200]}")
                if not self.alive_input():
                    self.abort("User input/session changed before ACK acceptance")
                    return
                accepted_at = self.now()
                ack = self._validate_ack(message, accepted_at)
                assert self.ready is not None
                self.accepted.append(AcceptedScene(self.ready, ack, accepted_at))
                self.log("ack_accepted")
                self.ready = None
                self.first_oracle = None
                self.index += 1
                self.phase = "finalize" if self.index == len(self.scenes) else "next"
                # Advance only on a separate event-loop turn. A queued duplicate
                # cannot be silently accepted as a new scene (including the last).
                self.schedule(self.poll_ms, self._tick)
                return
            if self.phase == "next":
                self.deadline = t + self.render_timeout_s
                self.renderer.apply(self.scenes[self.index])
                if self.now() >= self.deadline:
                    raise TimeoutError("Scene render deadline")
                self.log("render_applied")
                self.phase = "layout_first"
                self.not_before = self.now() + self.settle_s
            elif self.phase in ("layout_first", "layout_verify"):
                if t >= self.deadline:
                    raise TimeoutError("Layout/witness stabilization deadline")
                if t >= self.not_before:
                    try:
                        oracle = self.renderer.oracle(self.scenes[self.index])
                    except LayoutPending:
                        if self.phase == "layout_verify":
                            raise RuntimeError("Layout moved after witness was rendered")
                    else:
                        validate_oracle(self.scenes[self.index], oracle)
                        if self.now() >= self.deadline:
                            raise TimeoutError("Layout oracle deadline")
                        if self.phase == "layout_first":
                            self.first_oracle = oracle
                            self.renderer.witness(witness_bits(witness_hex(self.generation, scene_digest(self.scenes[self.index], oracle))))
                            if self.now() >= self.deadline:
                                raise TimeoutError("Witness render deadline")
                            self.log("witness_rendered")
                            self.phase = "layout_verify"
                            self.not_before = self.now() + self.settle_s
                        else:
                            if oracle != self.first_oracle:
                                raise ValueError("Oracle changed during layout/witness stabilization")
                            if not self.alive_input():
                                self.abort("User input/session changed before READY")
                                return
                            digest = scene_digest(self.scenes[self.index], oracle)
                            published = self.now()
                            if published >= self.deadline:
                                raise TimeoutError("READY missed layout deadline")
                            self.ready = ReadyScene(self.generation, self.scenes[self.index], oracle, digest,
                                                    witness_hex(self.generation, digest), published,
                                                    published + self.capture_timeout_s)
                            self.deadline = self.ready.deadline
                            self.phase = "waiting_ack"
                            self.publish_ready(self.ready)
                            self.log("ready_published")
            elif self.phase == "waiting_ack":
                if t >= self.deadline:
                    raise TimeoutError("Capture ACK deadline")
            elif self.phase == "finalize":
                self.log("complete")
                self._finish(True, "")
                return
            else:
                raise RuntimeError("Unexpected protocol phase")
        except Exception as exc:
            self.abort(f"{type(exc).__name__}: {exc}")
            return
        self.schedule(self.poll_ms, self._tick)


def oracle_arrays(oracle: SceneOracle) -> dict[str, np.ndarray]:
    n = len(TARGETS)
    present = np.zeros(n, dtype=np.bool_)
    xy = np.full((n, 2), -1., dtype=np.float32)
    boxes = np.zeros((n, 4), dtype=np.float32)
    for box in oracle.targets:
        i = TARGET_INDEX[box.name]
        present[i] = True
        xy[i] = box.center
        boxes[i] = box.xyxy
    return {"target_present": present, "target_xy": xy, "target_boxes": boxes,
            "state_idx": np.asarray(STATES.index(oracle.state), dtype=np.int64),
            "foreground_idx": np.asarray(FOREGROUND_APPS.index(oracle.app), dtype=np.int64)}


def manifest_scenes(train_count: int, val_count: int) -> tuple[SceneSpec, ...]:
    if type(train_count) is not int or type(val_count) is not int or min(train_count, val_count) < 1 or train_count + val_count > MAX_SCENES:
        raise ValueError("Invalid manifest size")
    result = []
    for split, count, base in (("train", train_count, 61000), ("val", val_count, 97000)):
        for i in range(count):
            if count == 2:
                app = (("none","calc") if split == "train" else ("settings","notes"))[i]
                state = ("ready","saved")[i]
            else:
                app = FOREGROUND_APPS[i % len(FOREGROUND_APPS)]
                state = STATES[(i // len(FOREGROUND_APPS) + i % 3) % len(STATES)]
            # Distinct directional layout and requested font groups. The GUI
            # verifies actual font resolution before accepting the oracle.
            layout = ("left" if split == "train" else "right") + ("_wide" if i % 2 else "_narrow")
            font = (("Segoe UI", "Tahoma") if split == "train" else ("Arial", "Calibri"))[i % 2]
            result.append(SceneSpec(f"{split}-{base+i}", split, base+i, layout, font, app, state,
                                    (i // 2 + i % 2) % 2, (i + (split == "val")) % 3,
                                    15 + (i*13 + 17*(split=="val")) % 71,
                                    (bool(i%2), bool((i//2)%2), bool((i//3)%2))))
    return tuple(result)
