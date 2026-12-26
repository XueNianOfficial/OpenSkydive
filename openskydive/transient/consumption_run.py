"""Directly supervised pulse05 workload on the isolated headless Relay page."""

import argparse
import asyncio
import os
import re
import sys
from datetime import UTC, datetime
from time import perf_counter as now

import torch

from ..duplex.streams import Mode
from ..online.supervise import head
from ..overlap.disclosure import fingerprint, manifest_fields
from ..overlap.proof import bind_cuda, private
from ..paired.bridge import MeasuredPipeline
from ..paired.evidence import digest, require, run_path, write
from ..paired.hardware import Board
from ..paired.pulse import COMMAND, hold, materials, measure
from ..paired.record import BrowserLatest, Journal, Passive, RecordedVision
from ..paired.run import Models, prepare
from ..relay.environment import desktop
from ..relay.runtime import MODES, Request
from ..studio.capture import browser_feed, drain_worker
from .consumer import SubscribedEyes
from .consumption_plan import (
    ARGS,
    NAME,
    PROTOCOL,
    RETRY,
    SCOPE,
    SUITE,
    TOKEN,
    design,
    evidence_names,
    imported,
    inventory,
    warmups,
)
from .process import authenticate, creation_ticks, runtime_identity


def scheduled(item, source, vision, j):
    require(item["mode"] in ("paced", "priority"), "unknown pulse mode")
    mode = Mode(
        priority_vision=item["mode"] == "priority",
        use_fast_planner=False,
        lookahead=False,
    )
    return SubscribedEyes(
        Passive(source), RecordedVision(vision, j), mode, journal=j, role=item["role"]
    )


async def stimulate(desk, urls, j, windows, duration):
    await hold(0.110, "wall")
    await desk.page.evaluate("s => window.show(s)", urls[0])
    background = j.at()
    await hold(0.080, "wall")
    for k in range(8):
        state = 1 - k % 2
        begin = j.at()
        if windows:
            windows[-1]["until"] = begin
        await desk.page.evaluate("s => window.show(s)", urls[state])
        windows.append({"state": state, "begin": begin, "ack": j.at()})
        await hold(duration / 1000, "wall")
    windows[-1]["until"] = j.at()
    return background


async def observe(item, models, board, desk, cdp, folder):
    centers, urls, tile, templates = materials(item["seed"])
    await desk.reset(item["seed"])
    j = Journal()
    source = BrowserLatest(browser_feed(cdp).acquire, j)
    windows = []
    torch.cuda.reset_peak_memory_stats()
    try:
        async with source:
            eyes = scheduled(item, source, models.vision, j)
            async with eyes:
                await eyes.get(0)
                pipe = MeasuredPipeline(models.qwen, eyes, None, MODES["parallel"])
                req, tokens = Request(1, COMMAND), asyncio.Queue()
                task = asyncio.create_task(pipe.language(req, COMMAND, tokens))
                try:
                    goal = await asyncio.wait_for(tokens.get(), timeout=8)
                    eyes.demand(req.version, goal)
                    eyes.subscribe()
                    background = await stimulate(
                        desk, urls, j, windows, item["duration_ms"]
                    )
                finally:
                    await drain_worker(task)
                eyes.stop()
                end = now()
        require(
            not req.error
            and goal == "A"
            and not desk.log
            and not desk.opens
            and not desk.saves,
            "unexpected decode or input",
        )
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
        write(folder / (item["run"] + ".json"), row)
        return row
    except BaseException as exc:
        write(
            folder / (item["run"] + ".error.json"),
            {
                **item,
                "error_type": type(exc).__name__,
                "windows": windows,
                **j.dump(folder),
            },
        )
        raise


async def collect(folder, board, models):
    async with desktop(show=False) as (desk, cdp):
        write(
            folder / "warmup.json",
            {
                **models.warmup,
                "edge": desk.page.context.browser.version,
            },
        )
        checks = []
        for item in [*warmups(), *design()]:
            board.check()
            sample = board.samples[-1]
            age = round((now() - sample[0]) * 1000, 6)
            require(
                0 <= age <= 3000 and not board.under_pressure(sample),
                "lost admission before request",
            )
            checks.append(
                {"run": item["run"], "age_ms": age, "sample": list(sample[1:])}
            )
            row = await observe(item, models, board, desk, cdp, folder)
            print(
                item["run"],
                len(row["publications"]),
                len(row["subscription"]["wakes"]),
                flush=True,
            )
        return checks


def settings():
    return {
        "torch_threads": torch.get_num_threads(),
        "omp_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_threads": os.environ.get("MKL_NUM_THREADS"),
        "offline": os.environ.get("HF_HUB_OFFLINE"),
    }


def admission_in_slot(start, current):
    """If idle admission takes too long, never start a late GPU workload."""
    elapsed = (current - datetime.fromisoformat(start)).total_seconds()
    require(0 <= elapsed <= 180, "missed GPU admission slot; preserve the attempt")


def run():
    logs = run_path("trace-raw-" + NAME)
    launch = private(logs / "launch.json")
    pre = launch["preflight"]
    session = os.environ.get(TOKEN, "")
    require(
        re.fullmatch("[0-9a-f]{32}", session)
        and session == launch["session"]
        and launch["args"] == ARGS
        and not (logs / "exit.json").exists()
        and not (logs / "started.json").exists()
        and pre["protocol"] == PROTOCOL
        and pre["retry"] == RETRY
        and pre["direct_process_test"] is True
        and pre["head"] == head()
        and pre["sources"] == fingerprint(inventory())
        and not torch.cuda.is_initialized(),
        "use the frozen parent supervisor",
    )
    identity = authenticate(launch, sys.stdin.buffer)
    write(
        logs / "started.json",
        {
            **identity,
            "runtime": runtime_identity(),
            "verified_utc": datetime.now(UTC).isoformat(),
        },
    )
    admission_in_slot(launch["start"], datetime.now(UTC))
    folder = prepare(NAME, SUITE, design(), scope=SCOPE)
    manifest = private(folder / "manifest.json")
    manifest_fields(manifest, pre["paired_sources"])
    require(
        settings()
        == {"torch_threads": 1, "omp_threads": "1", "mkl_threads": "1", "offline": "1"}
        and not torch.cuda.is_initialized(),
        "invalid CPU settings or unexpected CUDA before admission",
    )
    admission_in_slot(launch["start"], datetime.now(UTC))
    device = bind_cuda(launch, torch.cuda)
    start = datetime.now(UTC).isoformat()
    with Board() as board:
        models = Models()
        try:
            require(
                not models.qwen.net.training
                and not models.vision.reader.training
                and not any(p.requires_grad for p in models.qwen.net.parameters())
                and next(models.qwen._head.parameters()).dtype == torch.bfloat16
                and next(models.qwen._head.parameters()).device
                == torch.device("cuda:0")
                and next(models.vision.reader.parameters()).device
                == torch.device("cuda:0")
                and models.qwen.net.config.text_config._attn_implementation == "sdpa"
                and models.qwen._eos_ids == {248044, 248046},
                "wrong language or visual configuration",
            )
            checks = asyncio.run(collect(folder, board, models))
            board.check()
        finally:
            models.close()
    modules = imported()
    files = inventory()
    require(
        set(modules) <= files.keys()
        and fingerprint(files) == pre["sources"]
        and head() == pre["head"]
        and bind_cuda(launch, torch.cuda) == device,
        "unlisted or changed runtime",
    )
    write(
        folder / "postflight.json",
        {
            "bound_utc": start,
            "ended_utc": datetime.now(UTC).isoformat(),
            "imports": modules,
            "inventory": files,
            "settings": settings(),
            "net": {"dtype": "bfloat16", "attention": "sdpa", "devices": 1},
            "before_request": checks,
        },
    )
    completed = {p.name: digest(p) for p in sorted(folder.glob("*.json"))}
    require(completed.keys() == evidence_names(), "incomplete supervised batch")
    write(
        logs / "child.json",
        {
            "session": session,
            "pid": os.getpid(),
            "parent_pid": os.getppid(),
            "created": creation_ticks(),
            "runtime": runtime_identity(),
            "device": device,
            "files": completed,
            "postflight": digest(folder / "postflight.json"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", choices=[NAME])
    parser.parse_args()
    run()
