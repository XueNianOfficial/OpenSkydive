"""snap01: finite, no-model development measurements on our headless page only."""

import argparse
import asyncio
import os
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from math import isfinite
from time import perf_counter as now

import cv2
import torch

from ..online.reader_plan import git_digests
from ..online.supervise import head
from ..overlap.disclosure import fingerprint
from ..paired.evidence import digest, new_run, require, run_path, write
from ..paired.hardware import Board
from ..paired.pulse import hold, materials
from ..paired.record import BrowserLatest, Journal
from ..studio.capture import browser_feed
from ..transient.consumption_plan import imported, inventory
from ..transient.consumption_run import settings, stimulate
from .breakdown import durations
from .instrument import OPTIONS, TimedGrab
from .page import page

NAME = "snap01"
BASE = "2409cd88290537c1ba2627893971e497ffa3dc5a"
FROZEN = "63981d38348d2b4895208485601b9b2e36b36814e6cb6dde42f80300df47c41c"
ORDER = "ALVBBVLA"
BOUND = 256


def schedule():
    """One warmup, two static controls and two moving intervals per browser."""
    items = []
    for block, arm in enumerate(ORDER):
        first = block < 4
        controls = ["plain", "timed"] if first else ["timed", "plain"]
        jobs = [
            ("warm", 7658, 0),
            *((kind, 7658, 0) for kind in controls),
            ("pulse", 7650, 40 if first else 75),
            ("pulse", 7654, 75 if first else 40),
        ]
        items.extend(
            {
                "run": f"b{block + 1}-{arm}-{i}",
                "block": block,
                "arm": arm,
                "kind": kind,
                "seed": seed,
                "duration_ms": ms,
            }
            for i, (kind, seed, ms) in enumerate(jobs)
        )
    return items


def cpu_only():
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not torch.cuda.is_initialized()
        and settings()
        == {"torch_threads": 1, "omp_threads": "1", "mkl_threads": "1", "offline": "1"},
        "offline CPU-only process required",
    )


def preflight():
    cpu_only()
    revision, files = head(), inventory()
    new = {
        f"openskydive/capture_study/{m}.py"
        for m in ("instrument", "page", "probe", "breakdown")
    }
    base = {k: v for k, v in files.items() if k not in new}
    require(
        new <= files.keys()
        and fingerprint(base) == FROZEN
        and git_digests(BASE, base) == base
        and git_digests(revision, files) == files
        and set(imported()) <= files.keys(),
        "unexpected sources for snap01",
    )
    return {
        "name": NAME,
        "scope": "development_headless_relay_no_models_no_inputs",
        "revision": revision,
        "sources": fingerprint(files),
        "python": platform.python_version(),
        "playwright": version("playwright"),
        "opencv": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(),
        "numpy": version("numpy"),
        "settings": settings(),
        "options": OPTIONS,
        "schedule": schedule(),
    }


def valid(current):
    require(
        len(current) == 6
        and all(isfinite(x) and x >= 0 for x in current)
        and current[1] <= 100,
        "invalid board telemetry",
    )


def sample(board):
    require(board.samples and not board.error, "board telemetry unavailable")
    current = board.samples[-1]
    valid(current)
    age = now() - current[0]
    require(
        0 <= age <= 3 and not board.under_pressure(current),
        "lost board admission",
    )
    return {"age_ms": round(age * 1000, 6), "sample": list(current[1:])}


async def admit(board, start):
    """Bound the cold wait even though only Edge may use the graphics device."""
    since = None
    cursor = 0
    while now() - start < 180:
        sample(board)
        end = len(board.samples)
        while cursor < end:
            valid(board.samples[cursor])
            at, busy, _, free, *_ = board.samples[cursor]
            gap = at - board.samples[cursor - 1][0] if cursor else 0
            require(gap >= 0 and at >= start, "reversed board clock")
            if busy > 15 or free < 20480 or gap > 3:
                since = None
            elif since is None:
                since = at
            cursor += 1
        if (
            since is not None
            and board.samples[cursor - 1][0] - since >= 30
            and now() - start < 180
        ):
            return cursor
        await asyncio.sleep(0.1)
    raise TimeoutError("no cold admission within 180 seconds")


async def observe(item, desk, cdp, version_info, folder):
    centers, urls, *_ = materials(item["seed"])
    await desk.reset(item["seed"])
    j = Journal()
    windows = []
    timed = item["kind"] in ("timed", "pulse")
    grab = TimedGrab(cdp, BOUND) if timed else browser_feed(cdp).acquire
    source = BrowserLatest(grab, j)
    background = None
    try:
        async with source:
            if item["kind"] == "pulse":
                await source.get()
                background = await stimulate(
                    desk, urls, j, windows, item["duration_ms"]
                )
                await hold(0.050, "wall")
            else:
                await source.get(seq=3 if item["kind"] == "warm" else 11)
            stop = j.at()
        require(
            source.worker.done()
            and not source.worker.cancelled()
            and not desk.log
            and not desk.opens
            and not desk.saves,
            "missing capture drain or unexpected action",
        )
        row = {
            **item,
            **version_info,
            "expected_centers": centers,
            "windows": windows,
            "background_at": background,
            "stop": stop,
            "drained": j.at(),
            "spans": grab.evidence(j, folder) if timed else [],
            "captures": j.dump(folder)["captures"],
        }
        durations(row["captures"], row["spans"], timed=timed)
        write(folder / (item["run"] + ".json"), row)
        return len(j.frames)
    except BaseException as exc:
        write(
            folder / (item["run"] + ".error.json"),
            {
                **item,
                **version_info,
                "error_type": type(exc).__name__,
                "windows": windows,
                "captures": j.dump(folder)["captures"],
            },
        )
        raise


async def collect(folder, board, checks):
    async with asyncio.timeout(55):
        for block, arm in enumerate(ORDER):
            cpu_only()
            sample(board)
            async with page(arm) as (desk, cdp, info):
                for item in (j for j in schedule() if j["block"] == block):
                    check = sample(board)
                    n = await observe(item, desk, cdp, info, folder)
                    checks.append({"run": item["run"], **check})
                    print(item["run"], n, flush=True)
            sample(board)


async def run():
    require(not run_path(NAME).exists(), "occupied probe ID")
    config = preflight()
    folder = new_run(NAME)
    write(folder / "manifest.json", config)
    checks = []
    started = now()
    initial = datetime.now(UTC).isoformat()
    board = Board()
    try:
        with board:
            admitted = await admit(board, started)
            write(
                folder / "admitted.json",
                {"time": datetime.now(UTC).isoformat(), "at": admitted},
            )
            await collect(folder, board, checks)
        require(config == preflight(), "runtime changed")
    finally:
        write(
            folder / "telemetry.json",
            {
                "start": initial,
                "end": datetime.now(UTC).isoformat(),
                "checks": checks,
                "samples": [
                    [round(t - started, 9), *values] for t, *values in board.samples
                ],
            },
        )
    files = {p.name: digest(p) for p in folder.glob("*.json")}
    require(
        files.keys()
        == {
            "manifest.json",
            "admitted.json",
            "telemetry.json",
            *(item["run"] + ".json" for item in schedule()),
        }
        and len(checks) == len(schedule()),
        "incomplete probe",
    )
    write(folder / "complete.json", {"files": files, "imports": imported()})
    print(NAME, "complete", fingerprint(files), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect", action="store_true")
    if cli.parse_args().collect:
        asyncio.run(run())
    else:
        print(fingerprint(preflight()))
