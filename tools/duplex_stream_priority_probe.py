"""Paired CPU fake-feed experiment through the actual DuplexEyes producer.

No native window, accelerator, trained model or input. Frame contents and
schedule are synthetic; measured durations are fake-producer wall time.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter as now
from time import sleep

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openskydive.duplex.streams import MODES, DuplexEyes
from openskydive.studio.capture import Frame

TARGET = "app_notes"
LEFT, RIGHT = (16, 16), (48, 48)
CHANGES = (4, 9, 14, 19, 24, 31, 37, 42, 47, 52)
MOVE_AT, MOTOR_AT, N_FRAMES = 24, 37, 58
FRAME_PERIOD = 0.020
SEED = 20261226


class LatestFeed:
    """Explicitly passive latest-only test feed; a wait never captures."""

    continuous = True

    def __init__(self):
        self.latest = None
        self.changed = asyncio.Event()
        self.closed = False
        self._error = None
        self.waiters = self.max_waiters = self.wait_calls = 0

    def push(self, seq, image):
        image.setflags(write=False)
        stamp = now()
        self.latest = Frame(seq, stamp, stamp, image)
        self.changed.set()
        return stamp

    def fail(self, error):
        self._error = error
        self.latest = None
        self.changed.set()

    def close(self):
        self.closed = True
        self.changed.set()

    async def get(self, seq=0):
        self.wait_calls += 1
        self.waiters += 1
        self.max_waiters = max(self.max_waiters, self.waiters)
        try:
            while not self.closed:
                if self._error is not None:
                    raise RuntimeError("Continuous passive feed fault") from self._error
                if self.latest is not None and self.latest.seq > seq:
                    return self.latest
                self.changed.clear()
                if self.latest is not None and self.latest.seq > seq:
                    continue
                await self.changed.wait()
            raise EOFError("fake feed closed")
        finally:
            self.waiters -= 1


@dataclass(frozen=True)
class FakeView:
    # The fake encoder derives both fields exclusively from pixels.
    value: int
    xy: tuple[int, int]

    def score_of(self, target):
        return 0.90 if target == TARGET else 0.0

    def xy_of(self, target):
        return self.xy if target == TARGET else None


class PixelReader:
    def __init__(self, delay=0.004):
        self.delay = delay

    def see(self, image):
        if self.delay:
            sleep(self.delay)
        x, y = RIGHT if image[RIGHT[1], RIGHT[0], 0] else LEFT
        return FakeView(int(image[y, x, 0]), (x, y))


class ObservedEyes(DuplexEyes):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.readiness = []

    async def encode(self, frame, allow_cache=True):
        result = await super().encode(frame, allow_cache=allow_cache)
        # This return precedes producer publication without an intervening await.
        self.readiness.append((now(), result))
        return result


def image_for(value=20, *, moved=False, old=24, decoration=0):
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb[LEFT[1], LEFT[0], 0] = old if moved else value
    if moved:
        rgb[RIGHT[1], RIGHT[0], 0] = value
    if decoration:
        rgb[2:5, 2:5, :] = decoration
    return rgb


def schedule():
    rng = random.Random(SEED)
    values = []
    for k in range(N_FRAMES):
        state = 20 + sum(t <= k for t in CHANGES)
        # Unrelated high-delta animation on one portion of the timeline.
        decoration = rng.choice((0, 64, 128, 192)) if k < 15 or 38 <= k < 45 else 0
        values.append((state, k >= MOVE_AT, decoration))
    return tuple(values)


def _p95(xs):
    return round(float(np.percentile(xs, 95)), 3) if xs else None


async def run_arm(priority, plan=None):
    plan = schedule() if plan is None else plan
    feed = LatestFeed()
    mode = replace(MODES["duplex_full"], priority_vision=priority)
    eyes = ObservedEyes(feed, PixelReader(), mode)
    releases = []
    cutoff = None
    async with asyncio.timeout(6):
        async with eyes:
            try:
                value, moved, decoration = plan[0]
                feed.push(1, image_for(value, moved=moved, decoration=decoration))
                await eyes.get(0)
                # A simulated ongoing decode and an already-committed navigation demand.
                eyes.set_llm_active(True)
                eyes.set_priority_target(1, TARGET)
                t0 = now()
                for k, (value, moved, decoration) in enumerate(plan[1:], 1):
                    await asyncio.sleep(max(0.0, t0 + k * FRAME_PERIOD - now()))
                    if k == MOTOR_AT:
                        eyes.notify_action_dispatched()  # Fake event, no input.
                    stamp = feed.push(
                        k + 1, image_for(value, moved=moved, decoration=decoration)
                    )
                    if k in CHANGES:
                        releases.append((value, k + 1, stamp, RIGHT if moved else LEFT))
                await asyncio.sleep(
                    max(0.0, t0 + len(plan) * FRAME_PERIOD + 0.06 - now())
                )
                cutoff = now()
            finally:
                feed.close()
    assert cutoff is not None
    rows = [(ready, obs) for ready, obs in eyes.readiness if ready <= cutoff]
    seen = []
    for j, (value, seq, released, expected_xy) in enumerate(releases):
        until = releases[j + 1][2] if j + 1 < len(releases) else cutoff
        eligible = [
            (ready, o)
            for ready, o in rows
            if released <= ready < until
            and o.source_seq >= seq
            and o.view.value == value
            and o.view.xy == expected_xy
        ]
        latency = round(1000 * (eligible[0][0] - released), 3) if eligible else None
        seen.append(
            {
                "value": value,
                "source_release_seq": seq,
                "expected_xy": list(expected_xy),
                "ready_latency_ms": latency,
                "matched_source_seq": eligible[0][1].source_seq if eligible else None,
                "matched_source_age_ms": round(
                    1000 * (eligible[0][0] - eligible[0][1].source_start), 3
                )
                if eligible
                else None,
            }
        )
    latencies = [
        r["ready_latency_ms"] for r in seen if r["ready_latency_ms"] is not None
    ]
    ages = [1000 * (ready - o.source_start) for ready, o in rows]
    return {
        "mode": "priority_watchdog" if priority else "existing_paced_gate",
        "changes": len(seen),
        "detected": len(latencies),
        "missed_persistent_changes": len(seen) - len(latencies),
        "first_ready_p50_ms_detected": round(float(np.median(latencies)), 3)
        if latencies
        else None,
        "first_ready_p95_ms_detected": _p95(latencies),
        "fake_encoder_calls": sum(not o.cached for _, o in rows),
        "cached_observations": sum(o.cached for _, o in rows),
        "published_observations": len(rows),
        "source_age_p95_ms": _p95(ages),
        "source_age_max_ms": round(max(ages), 3),
        "priority_roi_encodes": eyes.priority_roi_encodes,
        "priority_watchdog_encodes": eyes.priority_watchdog_encodes,
        "priority_feed_wakes": eyes.priority_feed_wakes,
        "max_passive_waiters": feed.max_waiters,
        "remaining_passive_waiters": feed.waiters,
        "changes_detail": seen,
    }


async def paired_report(order="AB"):
    if order not in ("AB", "BA"):
        raise ValueError("paired order must be AB or BA")
    plan = schedule()
    arms = {arm: await run_arm(arm == "B", plan) for arm in order}
    baseline, candidate = arms["A"], arms["B"]
    return {
        "scope": "CPU synthetic actual DuplexEyes producer, fake feed/pixel encoder/LLM/motor; no desktop/GPU/model",
        "order": order,
        "schedule_seed": SEED,
        "frames": N_FRAMES,
        "nominal_frame_period_ms": FRAME_PERIOD * 1000,
        "fake_encoder_service_sleep_ms": 4,
        "schedule_changes": list(CHANGES),
        "normal_llm_pace_ms": 50,
        "priority_llm_min_interval_ms": 25,
        "watchdog_ms": 100,
        "motor_freshness_event_tick": MOTOR_AT,
        "move_outside_old_roi_tick": MOVE_AT,
        "timing_note": "descriptive fake-producer wall time; fixed schedule, not deterministic exact timings or real latency",
        "baseline": baseline,
        "candidate": candidate,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--balanced", action="store_true", help="repeat both AB and BA fake-arm orders"
    )
    args = parser.parse_args(argv)

    async def experiment():
        if args.balanced:
            return {
                "scope": "balanced descriptive CPU synthetic repeats",
                "runs": [await paired_report("AB"), await paired_report("BA")],
            }
        return await paired_report()

    result = asyncio.run(experiment())
    root = Path(__file__).resolve().parents[1]
    result["source_sha256"] = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in (
            "openskydive/duplex/streams.py",
            "openskydive/duplex/runtime.py",
            "tools/duplex_stream_priority_probe.py",
        )
    }
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
