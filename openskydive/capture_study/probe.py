"""snap04: finite, no-model development measurements on our headless page only."""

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
from .page import AUTOMATION, FLAGS, page

NAME = "snap04"
BASE = "d10ab7143a93e348a42f72ed37632330ce3d0b15"
FROZEN = "97ef2b11d0bf4c09e49815c93843b084196bead0987833ab0d3e589f191b14c1"
PLAN = {
    "research/CAPTURE_PROBE_PLAN.md": "e32b6ed4ab4b9843df8232d0d60136310297ebc606ac4bdb46da4f2f905ce09b",
    "research/CAPTURE_PROBE_PLAN.en.md": "4045e0c584f0bec20d6eca882ff8aa8bdfcae959faeee21b10a9985a57d6265b",
    "research/CAPTURE_PROBE_RETRY.md": "439c4bcd801e50e1f6fd7c7e3701eb1b86695c0d08a92fc141754ea366207227",
    "research/CAPTURE_PROBE_RETRY.en.md": "9c3b0e73ab1393f255ca3d064c21f8ef298d46d0edad9298a157cad7fb42c6c4",
    "research/capture/snap01.failure.json": "b35dc734ac8602ecf2114acad1b98010d088a6d179dd127770b934f814c76798",
    "research/capture/snap02.failure.json": "b49996f6eb723fb1546b588d9b0cd27a8957df50c2b943f20badaa9bb7206b3b",
    "research/CAPTURE_ADMISSION.md": "cf8489109e72c5e0c257088fbc7da29fb1c74631a1973118b358d5a5638a3f70",
    "research/CAPTURE_ADMISSION.en.md": "1dcc0de264e4a7fb931b9db56ca4f5d8312ce6b7695a2d13f9b2d73dfe9df42e",
    "research/capture/snap03.failure.json": "c7f68e3230c42ce237aeddb412706e3cb69d077ab59bc38c3fc8fe40af8bd4ac",
    "research/capture/snap03.admission.jsonl.gz": "33739415cc8a79e5e068a33729252c7bbb7cce1867c576a1ef9b92d1ae3e1cdf",
    "research/CAPTURE_TIMEOUT.md": "2b9933295db4d94fc924ceaef1944fb567e7e92a49beea46fc5aa89bf7047b74",
    "research/CAPTURE_TIMEOUT.en.md": "6945bdd456e58038d3ab8787a66213efb0d3c1a7610af49f2cb5b26082ea8719",
    "research/CAPTURE_STAGES_PROTOCOL.md": "87bb7e5fe24e857378e5f2848232be6cb7edeb4ab8f23efa38a64c0a6f36be1f",
    "research/CAPTURE_STAGES_PROTOCOL.en.md": "1d95f5f71221bae635f46d5e3e758f634aba94adf5341a0eee6afdd10428f6b6",
}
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
    new = {"openskydive/capture_study/probe.py"}
    base = {k: v for k, v in files.items() if k not in new}
    require(
        new <= files.keys()
        and fingerprint(base) == FROZEN
        and git_digests(revision, PLAN) == git_digests(BASE, PLAN) == PLAN
        and git_digests(BASE, base) == base
        and git_digests(revision, files) == files
        and set(imported()) <= files.keys(),
        "unexpected sources for snap04",
    )
    return {
        "name": NAME,
        "scope": "development_headless_relay_no_models_no_inputs",
        "revision": revision,
        "plan": PLAN,
        "common": AUTOMATION,
        "requested": {k: list(v) for k, v in FLAGS.items()},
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
    active_ms = None
    try:
        with board:
            admitted = await admit(board, started)
            write(
                folder / "admitted.json",
                {"time": datetime.now(UTC).isoformat(), "at": admitted},
            )
            active = now()
            await collect(folder, board, checks)
            active_ms = round((now() - active) * 1000, 6)
            require(active_ms <= 55000, "active time exceeded")
        require(config == preflight(), "runtime changed")
    finally:
        write(
            folder / "telemetry.json",
            {
                "start": initial,
                "end": datetime.now(UTC).isoformat(),
                "checks": checks,
                "active_ms": active_ms,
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
