"""Real localization only in the owned Relay page. Run via the supervisor."""

import _thread
import argparse
import asyncio
import os
import sys
from datetime import UTC, datetime
from math import isfinite
from threading import Timer
from time import perf_counter as now

import torch

from ..duplex.device_overlap_audit import typed_equal
from ..online.supervise import head
from ..overlap.disclosure import fingerprint, manifest_fields
from ..overlap.proof import bind_cuda, private
from ..paired.bridge import MeasuredPipeline
from ..paired.evidence import digest, require, run_path, write
from ..paired.hardware import Board
from ..paired.pulse import COMMAND, materials, measure
from ..paired.record import BrowserLatest, Journal
from ..paired.run import Models, prepare
from ..relay.environment import desktop
from ..relay.runtime import MODES, Request
from ..studio.capture import browser_feed, drain_worker
from ..transient.consumption_plan import imported, inventory
from ..transient.consumption_run import admission_in_slot, settings, stimulate
from ..transient.process import TOKEN, authenticate, creation_ticks, runtime_identity
from . import plan
from .launch import check_slot, declaration
from .policy import BoundedEyes


async def observe(item, models, board, desk, cdp, folder):
    centers, urls, tile, templates = materials(item["seed"])
    await desk.reset(item["seed"])
    j = Journal()
    source = BrowserLatest(browser_feed(cdp).acquire, j)
    windows = []
    torch.cuda.reset_peak_memory_stats()
    try:
        async with source:
            eyes = BoundedEyes(source, models.vision, j, item["arm"])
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


def before_request(board, name):
    check_slot(datetime.now(UTC))
    # The baseline monitor may wait up to ten minutes for another allocation.
    # Abort on pressure here so that a wait cannot eat the shared GPU slot.
    require(board.samples and not board.error, "missing GPU telemetry")
    sample = board.samples[-1]
    age = round((now() - sample[0]) * 1000, 6)
    require(
        len(sample) == 6
        and all(isfinite(x) and x >= 0 for x in sample)
        and sample[1] <= 100
        and 0 <= age <= 3000
        and not board.under_pressure(sample),
        "lost admission before request",
    )
    return {"run": name, "age_ms": age, "sample": list(sample[1:])}


async def collect(folder, board, models):
    async with desktop(show=False) as (desk, cdp):
        write(
            folder / "warmup.json",
            {**models.warmup, "edge": desk.page.context.browser.version},
        )
        checks = []
        for item in plan.jobs():
            checks.append(before_request(board, item["run"]))
            row = await observe(item, models, board, desk, cdp, folder)
            print(
                item["run"],
                len(row["publications"]),
                len(row["timings"]["reader"]),
                flush=True,
            )
        return checks


def verify_model(models):
    q = models.qwen
    require(
        not q.net.training
        and not models.vision.reader.training
        and not any(p.requires_grad for p in q.net.parameters())
        and next(q._head.parameters()).dtype == torch.bfloat16
        and next(q._head.parameters()).device == torch.device("cuda:0")
        and next(models.vision.reader.parameters()).device == torch.device("cuda:0")
        and q.net.config.text_config._attn_implementation == "sdpa"
        and q._eos_ids == {248044, 248046},
        "wrong language or visual configuration",
    )


def admit(start):
    """Bound the original idle loop, which would otherwise wait indefinitely."""
    current = datetime.now(UTC)
    check_slot(current)
    admission_in_slot(start, current)
    remaining = 180 - (current - datetime.fromisoformat(start)).total_seconds()
    timer = Timer(remaining, _thread.interrupt_main)
    timer.start()
    try:
        result = prepare(plan.NAME, plan.SUITE, plan.design(), scope=plan.SCOPE)
    finally:
        timer.cancel()
        timer.join()
    admission_in_slot(start, datetime.now(UTC))
    return result


def run():
    logs = run_path("trace-raw-" + plan.NAME)
    launch = private(logs / "launch.json")
    pre = launch["preflight"]
    require(
        os.environ.get(TOKEN) == launch["session"]
        and launch["args"] == plan.ARGS
        and not any(
            (logs / (k + ".json")).exists() for k in ("started", "exit", "accepted")
        )
        and typed_equal(pre, declaration(head(), inventory()))
        and not torch.cuda.is_initialized(),
        "expected the frozen direct supervisor",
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
    folder = admit(launch["start"])
    manifest = private(folder / "manifest.json")
    manifest_fields(manifest, pre["paired_sources"])
    require(
        settings()
        == {"torch_threads": 1, "omp_threads": "1", "mkl_threads": "1", "offline": "1"}
        and not torch.cuda.is_initialized(),
        "invalid CPU settings or unexpected CUDA before admission",
    )
    check_slot(datetime.now(UTC))
    admission_in_slot(launch["start"], datetime.now(UTC))
    device = bind_cuda(launch, torch.cuda)
    start = datetime.now(UTC).isoformat()
    with Board() as board:
        admission_in_slot(launch["start"], datetime.now(UTC))
        models = Models()
        try:
            verify_model(models)
            checks = asyncio.run(collect(folder, board, models))
            require(
                not board.error and now() - board.samples[-1][0] <= 3,
                "lost GPU telemetry",
            )
        finally:
            models.close()
    modules, files = imported(), inventory()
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
    require(completed.keys() == plan.evidence_names(), "incomplete supervised batch")
    write(
        logs / "child.json",
        {
            "session": launch["session"],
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
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("id", choices=[plan.NAME])
    cli.parse_args()
    run()
