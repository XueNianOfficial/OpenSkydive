"""CPU synthetic ablations of Stage 15 visual caching. No desktop or GPU.

Run: python -B tools/duplex_vision_ablation.py
The schedule represents 60 Hz release slots, 50 ms pacing while the LLM is active,
and an assumed constant 4 ms encoding service time. Durations are modeled, not
real Vision/GPU/app latency. Only the freshness probes exercise real asyncio code.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from dataclasses import replace
from pathlib import Path
from time import perf_counter as now
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openskydive.duplex import ARENA_SHAPE
from openskydive.duplex.streams import MODES, DuplexEyes, frame_delta_fast
from openskydive.studio.capture import Frame


async def probe_freshness(style):
    """Interleave invalidation with the genuine producer code using a CPU pixel reader."""
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    started, release = threading.Event(), threading.Event()

    def see(im):
        if style == "during_encode" and im[5, 5, 0] == 180:
            started.set()
            if not release.wait(2):
                raise TimeoutError("test failed to release fake encoder")
        return int(im[1, 1, 0])

    eyes = DuplexEyes(
        SimpleNamespace(latest=None),
        SimpleNamespace(see=see),
        mode=replace(MODES["duplex_full"], paced_interval=0.50),
    )
    await eyes.encode(Frame(1, now(), now(), image))
    old = image.copy()
    old[4:12, 4:12] = 180  # enough to require a new pass
    eyes.set_llm_active(style == "during_pace")
    job = asyncio.create_task(eyes.encode(Frame(2, now(), now(), old)))
    try:
        async with asyncio.timeout(2):
            while not (
                eyes.paced_waits if style == "during_pace" else started.is_set()
            ):
                if job.done():
                    await job
                    raise AssertionError("test did not reach requested interleaving")
                await asyncio.sleep(0)
        boundary = now()
        eyes.notify_action_dispatched()
    finally:
        release.set()
    await job
    seq = 2
    if style == "during_encode":
        # Feed completed a capture straddling dispatch while old inference ran.
        seq = 3
        await eyes.encode(Frame(seq, boundary - 0.0001, boundary + 0.0001, old))
    new = old.copy()
    new[1, 1] = 255  # one changed pixel; off the ::4 grid
    obs = await eyes.encode(Frame(seq + 1, now(), now(), new))
    eyes.latest = obs
    got = await eyes.get(boundary, seq)
    return {
        "source_read": got.view,
        "visible": int(got.frame.rgb[1, 1, 0]),
        "cached": got.cached,
        "frame_start_passed": got.frame.start >= boundary,
    }


SITES = ((271, 351), (443, 751))
CHANGES = (7, 16, 25, 32, 46, 60, 76, 79, 96, 106, 118, 129, 141, 150, 163, 172)
MOVE_AT = 76
N_FRAMES = 180
FPS = 60


def synthetic_frame(k):
    im = np.full(ARENA_SHAPE, 32, np.uint8)
    # Persistent 1-pixel semantic marker in a larger screen control.
    # Its tiny state indicator may change independently of a background animation.
    y, x = SITES[int(k >= MOVE_AT)]
    im[y - 5 : y + 6, x - 5 : x + 6] = 200
    status = sum(t <= k for t in CHANGES)
    im[y, x] = 80 + status * 7
    # Floating secondary control opens elsewhere while old underlying control is
    # still rendered at exactly its previous value. No crop around the old
    # control can notice this; a global watchdog or other modality is needed.
    if k >= MOVE_AT:
        y0, x0 = SITES[0]
        im[y0 - 5 : y0 + 6, x0 - 5 : x0 + 6] = 200
        im[y0, x0] = 80 + 7 * sum(t < MOVE_AT for t in CHANGES)
    # Busy unrelated decoration before frame 120, quiet afterwards.
    if k < 120:
        im[8:16, (k % 9) * 16 : (k % 9) * 16 + 8] = 240
    return im


def read_state(im):
    # Surrogate ideal decoder; not OpenSkydive model accuracy. Locates current
    # control from the pixels, not an injected event timestamp or event label.
    for i in (1, 0):
        y, x = SITES[i]
        if im[y - 3, x, 0] == 200:
            return i, (int(im[y, x, 0]) - 80) // 7
    raise AssertionError("invalid synthetic frame")


def schedule(policy):
    # Bounded (one slot + one in-flight inference) virtual-clock policy comparison.
    if policy not in (
        "naive",
        "current_paced_gate",
        "tracked_roi",
        "tracked_roi_watchdog",
    ):
        raise ValueError(policy)
    calls, static_hits, stale_slots = 0, 0, 0
    last_rgb, last_seq, tracked, predicted = None, -100, None, None
    seen, true_state = {}, None
    duration, service_ms, min_interval_ms = 1000 / FPS, 4.0, 50.0
    # Capture tick boundary only: a deliberate discrete approximation, not actual wall clock.
    for k in range(N_FRAMES):
        im = synthetic_frame(k)
        _, true_state = read_state(im)
        if policy == "naive" or last_rgb is None:
            do_encode = True
        elif policy == "current_paced_gate":
            changed = frame_delta_fast(last_rgb, im)[0]
            do_encode = (
                changed and (k - last_seq) * duration >= service_ms + min_interval_ms
            )
            static_hits += int(not changed)
        else:
            y, x = SITES[tracked]
            yield_roi = np.s_[y - 8 : y + 9, x - 8 : x + 9]
            changed = not np.array_equal(im[yield_roi], last_rgb[yield_roi])
            do_encode = changed or (
                policy == "tracked_roi_watchdog" and k - last_seq >= 6
            )
            static_hits += int(not do_encode)
        if do_encode:
            calls += 1
            last_rgb, last_seq = im, k
            tracked, predicted = read_state(im)
            seen.setdefault(predicted, k * duration + service_ms)
        stale_slots += int(predicted != true_state)
    ages = [
        seen[i] - tick * duration
        for i, tick in enumerate(CHANGES, start=1)
        if i in seen
    ]
    return {
        "fake_encoder_calls": calls,
        "gate_or_roi_hits": static_hits,
        "unseen_marker_changes": len(CHANGES) - len(ages),
        "total_marker_changes": len(CHANGES),
        "stale_prediction_capture_slots": stale_slots,
        "modeled_detection_p50_ms_for_detected": round(float(np.median(ages)), 2),
        "modeled_detection_p95_ms_for_detected": round(
            float(np.percentile(ages, 95)), 2
        ),
    }


async def report():
    out = {
        "workload": "CPU schematic; ideal pixel reader; 60Hz 180 frames; constant 4ms modeled encode; no native actions or GPU",
        "scheduling": {
            p: schedule(p)
            for p in (
                "naive",
                "current_paced_gate",
                "tracked_roi",
                "tracked_roi_watchdog",
            )
        },
        "freshness": {},
    }
    for style in ("during_pace", "during_encode"):
        trials = [await probe_freshness(style) for _ in range(100)]
        out["freshness"][style] = {
            "n": len(trials),
            "stale_reads": sum(a["source_read"] != a["visible"] for a in trials),
        }
    return out


if __name__ == "__main__":
    print(json.dumps(asyncio.run(report()), indent=2))
