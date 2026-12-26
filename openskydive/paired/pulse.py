"""Does a real decode let the CUDA reader notice a brief launcher change?

The tester swaps two *rendered* launcher icons. The scheduler receives only
CDP pixels and the first actual Qwen target. No motor action is dispatched.
"""

import argparse
import asyncio
import base64
from collections import Counter
from time import perf_counter as now
from time import sleep

import cv2
import numpy as np
import torch

from ..relay import STRIDE, WIDTH
from ..relay.desk import Scene, render
from ..relay.environment import desktop
from ..relay.evaluate import percentiles
from ..relay.runtime import Request
from ..studio.capture import browser_feed
from .bridge import MeasuredPipeline, components
from .evidence import write
from .hardware import Board
from .publication_audit import PUBLICATION_SCHEMA
from .record import BrowserLatest, Journal
from .run import Models, prepare

COMMAND = "先打开搜索，然后打开相机，再去云盘，再去主页，再打开邮件，再打开日历，接着去下载，最后打开收藏"
SEEDS = (7650, 7654, 7658)


async def hold(seconds, timer):
    if timer == "asyncio":
        await asyncio.sleep(seconds)
        return
    if timer != "wall":
        raise ValueError("unknown timer")
    # A busy Windows 3.12 event loop can fire timers early. Only the stimulus
    # worker waits; the producer and language threads keep running.
    await asyncio.to_thread(sleep, seconds)


def materials(seed):
    """Renderer labels are used only to prepare stimuli and score predictions."""
    normal, buttons, _ = render(Scene(seed, tick=1))
    centers = (buttons["A"], buttons["B"])

    def crop(center):
        x, y = center
        return np.s_[y - 28 : y + 28, x - 28 : x + 28]

    a, b = map(crop, centers)
    moved = normal.copy()
    moved[a], moved[b] = normal[b], normal[a]
    screens = (normal, moved)
    urls = []
    for rgb in screens:
        data = cv2.imencode(".png", rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])[
            1
        ]
        urls.append("data:image/png;base64," + base64.b64encode(data).decode())
    return centers, urls, a, [im[a] for im in screens]


def measure(journal, windows, centers, tile, templates):
    # Classify the actual captured pixels independently of Reader. A capture
    # straddling a transition or starting before decode acknowledgement is excluded.
    states = {
        f.seq: int(
            np.argmin([cv2.norm(f.rgb[tile], ref, cv2.NORM_L1) for ref in templates])
        )
        for f in journal.frames
    }
    decode = journal.decoding[0]
    for window in windows:
        left, right = window["ack"], window["until"]
        expected = window["state"]
        x, y = centers[expected]
        ids = {
            f.seq
            for f in journal.frames
            if left <= journal.at(f.start) <= journal.at(f.end) < right
            and states[f.seq] == expected
        }
        encodes = [
            r for r in journal.readings if r["reason"] != "cache" and r["seq"] in ids
        ]
        ready = [r for r in encodes if r["end"] < right]
        matches = []
        for r in ready:
            row, col = divmod(r["cells"][0], WIDTH // STRIDE)
            if (
                r["scores"][0] >= 0.5
                and max(abs(col * STRIDE + 16 - x), abs(row * STRIDE + 16 - y)) <= 16
            ):
                matches.append(r)
        failure = (
            None
            if matches
            else "no_capture"
            if not ids
            else "not_encoded"
            if not encodes
            else "late"
            if not ready
            else "wrong_prediction"
        )
        window.update(
            captured=sorted(ids),
            encoded=[r["seq"] for r in encodes],
            busy=decode["start"] <= left and right <= decode["end"],
            matched=matches[0]["seq"] if matches else None,
            latency_ms=round(matches[0]["end"] - left, 3) if matches else None,
            miss=failure,
        )


async def observe(item, models, board, desk, cdp, folder):
    seed, arm = item["seed"], item["mode"]
    if item.get("publication_audit", False) and item.get("publication_schema") != PUBLICATION_SCHEMA:
        raise ValueError("new publication recordings require the prospectively declared v2 schema")
    centers, urls, tile, templates = materials(seed)
    await desk.reset(seed)
    j = Journal()
    source = BrowserLatest(browser_feed(cdp).acquire, j)
    windows = []
    torch.cuda.reset_peak_memory_stats()
    async with source:
        mode, eyes = components(
            arm, source, models.vision, j, publication_audit=item.get("publication_audit", False)
        )
        async with eyes:
            await eyes.get(0)
            pipe = MeasuredPipeline(models.qwen, eyes, None, mode)
            req, tokens = Request(1, COMMAND), asyncio.Queue()
            task = asyncio.create_task(pipe.language(req, COMMAND, tokens))
            try:
                goal = await asyncio.wait_for(tokens.get(), timeout=8)
                eyes.demand(req.version, goal)
                # A non-target change after the 100 ms watchdog deadline:
                # only the activity strip differs from the initial screen.
                await hold(0.110, item["timer"])
                await desk.page.evaluate("s => window.show(s)", urls[0])
                background = j.at()
                await hold(0.080, item["timer"])
                for k in range(8):
                    state = 1 - k % 2
                    begin = j.at()
                    if windows:
                        windows[-1]["until"] = begin
                    await desk.page.evaluate("s => window.show(s)", urls[state])
                    windows.append({"state": state, "begin": begin, "ack": j.at()})
                    await hold(item["duration_ms"] / 1000, item["timer"])
                windows[-1]["until"] = j.at()
            finally:
                await task
            end = now()
    measure(j, windows, centers, tile, templates)
    row = {
        **item,
        "command": COMMAND,
        "goal": goal,
        "language_error": req.error,
        "background_at": background,
        "expected_centers": centers,
        "windows": windows,
        "observed_ms": j.at(end),
        "timings": models.timings(j, board, end),
        "producer": {
            "paced_waits": eyes.paced_waits,
            "priority_feed_wakes": eyes.priority_feed_wakes,
            "target_roi": eyes.priority_roi_encodes,
            "watchdog": eyes.priority_watchdog_encodes,
        },
        **j.dump(folder),
    }
    write(folder / f"{item['run']}.json", row)
    if goal != "A" or req.error:
        raise RuntimeError(
            "first target is not Search or decode failed; retained failed probe"
        )
    return row


def summary(rows):
    windows = [w for r in rows for w in r["windows"]]
    busy = [w for w in windows if w["busy"]]
    latencies = [w["latency_ms"] for w in windows if w["matched"] is not None]
    return {
        "trials": len(rows),
        "changes": len(windows),
        "detected": len(latencies),
        "misses": dict(Counter(w["miss"] for w in windows if w["miss"])),
        "busy_changes": len(busy),
        "busy_detected": sum(w["miss"] is None for w in busy),
        "reader_calls": sum(len(r["timings"]["reader"]) for r in rows),
        "detected_ms": percentiles(latencies),
        **{key: sum(r["producer"][key] for r in rows) for key in rows[0]["producer"]},
    }


def pulse_order(timer, *, publication_audit=False, publication_schema=PUBLICATION_SCHEMA):
    """Keep the two timer conditions separate, including the initial legacy run."""
    if timer not in ("asyncio", "wall", None):
        raise ValueError("unknown timer")
    if type(publication_audit) is not bool or publication_schema not in (None, PUBLICATION_SCHEMA):
        raise ValueError("invalid publication audit")
    order = []
    for seed in SEEDS:
        for duration in (40, 75):
            for pair in (("paced", "priority"), ("priority", "paced")):
                for arm in pair:
                    order.append(
                        {
                            "run": f"p{len(order) + 1:02d}-{arm}",
                            "seed": seed,
                            "duration_ms": duration,
                            **({"timer": timer} if timer is not None else {}),
                            **({"publication_audit": True} if publication_audit else {}),
                            **({"publication_schema": publication_schema}
                               if publication_audit and publication_schema is not None else {}),
                            "mode": arm,
                        }
                    )
    return order


async def run(name, timer, *, publication_audit=False):
    order = pulse_order(timer, publication_audit=publication_audit)
    folder = prepare(name, "passive-pulse", order)
    results = []
    with Board() as board:
        models = Models()
        try:
            async with desktop(show=False) as (desk, cdp):
                warm = {**order[0], "run": "warm-pulse"}
                await observe(warm, models, board, desk, cdp, folder)
                write(
                    folder / "warmup.json",
                    {**models.warmup, "edge": desk.page.context.browser.version},
                )
                for item in order:
                    board.check()
                    row = await observe(item, models, board, desk, cdp, folder)
                    print(item["run"], summary([row])["detected"], "of 8", flush=True)
                    results.append(row)
        finally:
            models.close()
    report = {
        f"{arm}-{ms}": summary(
            [r for r in results if r["duration_ms"] == ms and r["mode"] == arm]
        )
        for arm in ("paced", "priority")
        for ms in (40, 75)
    }
    write(folder / "pulse.json", report)
    if not all(report[f"priority-{ms}"]["target_roi"] for ms in (40, 75)):
        raise RuntimeError("priority path was never exercised")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("id")
    p.add_argument("--timer", choices=("wall", "asyncio"), default="wall")
    p.add_argument("--publication-audit", action="store_true",
                   help="optional host publication stamps; not the legacy score")
    args = p.parse_args()
    asyncio.run(run(args.id, args.timer, publication_audit=args.publication_audit))
