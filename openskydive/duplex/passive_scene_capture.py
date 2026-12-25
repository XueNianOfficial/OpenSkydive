"""Writer-side passive native capture persistence; never accesses Tk objects."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import queue
import threading
import time
from typing import Callable

import numpy as np

from . import ARENA_H, ARENA_W
from .passive_scene_runner import (
    BACKEND, DOMAIN, FULL_H, INPUT_BACKEND, WITNESS_H, CaptureAck, CaptureFailure,
    CollectionResult, ReadyScene, SceneSpec, canonical_json, decode_visual_witness,
    frame_ref, oracle_arrays, scene_digest, witness_hex,
)

TRANSFORM = {"full_hwnd_size": [ARENA_W, FULL_H], "crop_xyxy": [0,WITNESS_H,ARENA_W,FULL_H],
             "content_size": [ARENA_W, ARENA_H]}


def _write_json_exclusive(path: Path, data: object) -> None:
    # All writes occur outside GUI callbacks in newly created run directories.
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("xb") as f:
        f.write(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8"))
        f.write(b"\n")
        f.flush()
        os.fsync(f.fileno())
    if path.exists():
        raise FileExistsError(path)
    os.replace(tmp, path)


def dataset_context(run_id: str) -> dict:
    return {"schema_version": 1, "run_id": run_id, "domain": DOMAIN,
            "capture_backend": BACKEND, "input_backend": INPUT_BACKEND,
            "coordinate_transform": TRANSFORM, "pair_provenance": "none_passive_localization",
            "causal_transition_pairs": 0, "receipt_pairs": 0,
            "capture_generation_proof": "one-slot frozen GUI generation plus decoded RGB witness; guard pre/post window composition"}


def prepare_output(path: Path, run_id: str, specs: tuple[SceneSpec, ...]) -> None:
    # A run is never appended to or overwritten; a failed partial run retains
    # its own immutable plan and accepted manifest.
    path.mkdir(parents=False, exist_ok=False)
    (path / "frames").mkdir()
    _write_json_exclusive(path / "planned_manifest.json", {
        **dataset_context(run_id), "planned_count": len(specs), "scenes": [asdict(s) for s in specs],
    })


def persist_ready(ready: ReadyScene, output: Path, run_id: str,
                  capture: Callable[[], np.ndarray], require_live: Callable[[], None],
                  stopped: threading.Event, now: Callable[[], float] = time.perf_counter) -> CaptureAck:
    """Capture only the frozen live READY, validate actual visual marker, stage a private NPZ.

    A file alone is *not* an accepted sample: only the GUI's validated ACK in
    the final manifest is admissible. A late or failed candidate may remain in
    this new private run directory, but cannot enter any accepted split.
    """
    def check() -> None:
        if stopped.is_set() or now() >= ready.deadline:
            raise TimeoutError("READY expired before capture/persistence finished")
        require_live()
        if stopped.is_set() or now() >= ready.deadline:
            raise TimeoutError("READY expired while checking live session")

    if (scene_digest(ready.spec, ready.oracle) != ready.scene_digest or
        witness_hex(ready.generation, ready.scene_digest) != ready.witness_hex):
        raise ValueError("Malformed immutable READY")
    check()
    started = now()
    if started < ready.published_at:
        raise ValueError("Capture predates READY publication")
    full = capture()  # exact owned HWND API; may stall independently of GUI
    ended = now()
    check()
    if (not isinstance(full, np.ndarray) or full.shape != (FULL_H,ARENA_W,3)
        or full.dtype != np.uint8 or not full.any() or ended <= started):
        raise ValueError("Owned PrintWindow RGB/timing invalid")
    header = np.ascontiguousarray(full[:WITNESS_H]).copy()
    actual_witness = decode_visual_witness(header)
    if actual_witness != ready.witness_hex:
        raise ValueError("Actual captured generation/scene witness differs from READY")
    rgb = np.ascontiguousarray(full[WITNESS_H:]).copy()
    if rgb.shape != (ARENA_H,ARENA_W,3) or not rgb.any():
        raise ValueError("Owned cropped scene RGB invalid")
    rgb_hash = sha256(rgb.tobytes(order="C")).hexdigest()
    path = output / frame_ref(ready.generation)
    tmp = path.with_suffix(".candidate.tmp")
    meta = {**dataset_context(run_id), "generation": ready.generation,
            "spec": asdict(ready.spec), "oracle": asdict(ready.oracle),
            "scene_digest": ready.scene_digest, "witness_hex": actual_witness,
            "rgb_sha256": rgb_hash, "capture_start": started, "capture_end": ended,
            "ready_at": ready.published_at, "deadline": ready.deadline}
    check()
    with tmp.open("xb") as f:
        np.savez_compressed(f, rgb=rgb, witness_rgb=header,
                            meta=np.asarray(canonical_json(meta).decode("utf-8")),
                            **oracle_arrays(ready.oracle))
        f.flush()
        os.fsync(f.fileno())
    check()
    if path.exists():
        raise FileExistsError("Duplicate generation artifact")
    os.replace(tmp, path)
    with path.open("rb") as f:
        file_hash = sha256(f.read()).hexdigest()
    check()
    persisted_at = now()
    if persisted_at >= ready.deadline:
        raise TimeoutError("READY expired at persistence boundary")
    return CaptureAck(ready.generation, ready.scene_digest, actual_witness, frame_ref(ready.generation),
                      rgb_hash, file_hash, started, ended, persisted_at,
                      ready.generation, ready.generation)


def capture_worker(ready_queue: queue.Queue, ack_queue: queue.Queue, output: Path, run_id: str,
                   capture: Callable[[], np.ndarray], require_live: Callable[[], None],
                   stopped: threading.Event, worker_failed: threading.Event) -> None:
    while not stopped.is_set():
        try:
            ready = ready_queue.get(timeout=.05)
        except queue.Empty:
            continue
        if not isinstance(ready, ReadyScene):
            worker_failed.set()
            return
        try:
            ack = persist_ready(ready, output, run_id, capture, require_live, stopped)
        except Exception as exc:
            ack = CaptureFailure(ready.generation, f"{type(exc).__name__}: {exc}"[:240])
        if stopped.is_set():
            return
        try:
            ack_queue.put_nowait(ack)
        except queue.Full:
            worker_failed.set()
            return
        if isinstance(ack, CaptureFailure):
            return


def write_result(output: Path, run_id: str, specs: tuple[SceneSpec, ...], result: CollectionResult,
                 worker_still_live: bool = False) -> dict:
    records = []
    for item in result.accepted:
        r, a = item.ready, item.ack
        records.append({"generation": r.generation, "spec": asdict(r.spec), "oracle": asdict(r.oracle),
                        "scene_digest": r.scene_digest, "witness_hex": a.witness_hex,
                        "frame_ref": a.frame_ref, "rgb_sha256": a.rgb_sha256, "file_sha256": a.file_sha256,
                        "capture_start": a.capture_start, "capture_end": a.capture_end,
                        "persisted_at": a.persisted_at, "before_generation": a.before_generation,
                        "after_generation": a.after_generation, "ready_at": r.published_at,
                        "deadline": r.deadline, "accepted_at": item.accepted_at})
    if result.complete and len(records) != len(specs):
        raise ValueError("Complete manifest is missing accepted generations")
    data = {**dataset_context(run_id), "planned_count": len(specs), "complete": result.complete,
            "abort_reason": result.reason, "accepted_frames": records,
            "accepted_count": len(records), "train_frames": sum(r["spec"]["split"] == "train" for r in records),
            "val_frames": sum(r["spec"]["split"] == "val" for r in records),
            "worker_still_live_at_shutdown": bool(worker_still_live),
            "events": [asdict(e) for e in result.events],
            "unacknowledged_artifact_policy": "Files absent from accepted_frames are not dataset samples"}
    _write_json_exclusive(output / "manifest.json", data)
    return data
