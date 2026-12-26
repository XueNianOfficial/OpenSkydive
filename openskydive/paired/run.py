"""Real local models, isolated browser only. Example: python -m openskydive.paired.run smoke"""

import argparse
import asyncio
import os
import subprocess
from contextlib import AsyncExitStack
from dataclasses import asdict
from datetime import UTC, datetime
from time import perf_counter as now

import torch

from ..atlas.semantic import Qwen
from ..fastdecode.live import Decoders
from ..relay.environment import desktop
from ..relay.evaluate import Case, score, timeline
from ..relay.model import Vision
from ..relay.runtime import ms
from ..studio.capture import browser_feed
from . import ROOT
from .bridge import MeasuredPipeline, components, submit_case
from .cases import ORDER_SEED, SUITES, arms_for, design, spec
from .evidence import digest, identify, new_run, write
from .hardware import Board, DeviceSpans, smi, wait_idle
from .protocol import PROTOCOLS, WARM_PLAN
from .record import BrowserLatest, Journal, save_rgb

WARM = Case("先进入日历，再打开邮件，记录「预热」", "ED", "预热")


def sources():
    paths = list((ROOT / "openskydive/paired").glob("*.py"))
    for group in ("relay", "duplex", "studio", "atlas", "fastdecode"):
        paths.extend((ROOT / "openskydive" / group).glob("*.py"))
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths)}


class Models:
    def __init__(self, accelerated=False, *, prefix_board=None):
        start = now()
        self.vision = Vision()
        reader = now()
        self.qwen = Qwen()
        torch.cuda.synchronize()
        ready = now()
        first = self.qwen.generate(["先打开相机再去主页"])
        self.warmup = {
            "vision_load_ms": ms(reader - start),
            "qwen_load_ms": ms(ready - reader),
            "cold_generate_ms": ms(now() - ready),
            "raw": first,
        }
        self.visual = DeviceSpans(self.vision.reader, self.vision.reader)
        if accelerated:
            self.qwen = Decoders(self.qwen, prefix_board=prefix_board)
            self.warmup["graph"] = self.qwen.graph.startup
            self.language = self.qwen
        else:
            self.language = DeviceSpans(self.qwen._lm, self.qwen._head)

    def timings(self, journal, board, end):
        language = self.language.take(journal.origin)
        return {
            "reader": self.visual.take(journal.origin),
            **(language if isinstance(language, dict) else {"qwen": language}),
            "board": board.during(journal.origin, end),
            "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2**20, 3),
        }

    def close(self):
        self.visual.close()
        self.language.close()


async def trial(folder, item, models, board, desk, cdp):
    """Measure from first submission through last request completion, before I/O."""
    warm = WARM_PLAN if item["mode"] in PROTOCOLS else WARM
    case = warm if item["round"] == 0 else spec(item["case"])[0]
    if isinstance(models.qwen, Decoders):
        models.qwen.arm = item["mode"]
    await desk.reset(item["seed"], item["flipped"], case.fault)
    j = Journal()
    source = BrowserLatest(browser_feed(cdp).acquire, j)
    torch.cuda.reset_peak_memory_stats()
    try:
        async with AsyncExitStack() as stack:
            if item["mode"] != "serial":
                await stack.enter_async_context(source)
            mode, eyes = components(item["mode"], source, models.vision, j)
            await stack.enter_async_context(eyes)
            pipe = MeasuredPipeline(models.qwen, eyes, desk.dispatch, mode)
            await submit_case(pipe, case)
            end = pipe.requests[-1].end
            settled = desk.timer is None or desk.timer.done()
            stats = timeline(pipe)
            for out, req in zip(stats["requests"], pipe.requests, strict=True):
                out.update(
                    version=req.version,
                    submitted_at=j.at(req.start),
                    invalidated_at=j.at(req.invalidated) if req.invalidated else None,
                )
            finished = settled and pipe.requests[-1].status in ("complete", "stopped")
        await desk.settle()
        success, strict = score(
            desk, case, stats["obsolete_inputs"], finished, len(pipe.requests) == 2
        )
        # This extra capture is for playback only. The actor and scorer never see it.
        final_rgb = await source.acquire()
        row = {
            **item,
            "success": success,
            "strict": strict,
            "opened": "".join(desk.opens),
            "saved": desk.saves,
            "received": desk.log,
            "notes": desk.notes,
            "last_window": desk.scene.window,
            "settled_at_end": settled,
            "revision": case.revision,
            "faults": case.fault,
            **stats,
            "final_rgb": save_rgb(folder, final_rgb),
            "timings": models.timings(j, board, end),
            "producer": {
                "paced_waits": getattr(eyes, "paced_waits", 0),
                "priority_feed_wakes": getattr(eyes, "priority_feed_wakes", 0),
                "target_roi": getattr(eyes, "priority_roi_encodes", 0),
                "watchdog": getattr(eyes, "priority_watchdog_encodes", 0),
            },
            **j.dump(folder),
        }
    except Exception as exc:
        write(
            folder / f"{item['run']}.error.json",
            {
                **item,
                "exception": f"{type(exc).__name__}: {exc}",
                "received": desk.log,
                **j.dump(folder),
            },
        )
        raise
    write(folder / f"{item['run']}.json", row)
    return row


def prepare(
    name,
    suite,
    order,
    *,
    scope="isolated_headless_edge_live_qwen_cuda_reader_cpu_effect_receipt",
    order_seed=ORDER_SEED,
):
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    torch.set_num_threads(1)
    folder = new_run(name)
    metadata = identify()
    metadata.update(
        {
            "scope": scope,
            "sources": sources(),
            "suite": suite,
            "order_seed": order_seed,
            "order": order,
            "board_fields": [
                "ms",
                "gpu_util_pct",
                "used_mib",
                "free_mib",
                "temp_c",
                "power_w",
            ],
            "gpu_driver": subprocess.check_output(
                smi("name,driver_version"), text=True
            ).strip(),
            "idle_fields": [
                "seconds_relative_to_admission",
                "gpu_util_pct",
                "free_mib",
            ],
        }
    )
    if suite.startswith("speed-"):
        metadata["final_checks"] = True
    print("Waiting for 30 seconds of GPU idle", flush=True)
    metadata["idle"] = wait_idle()
    metadata["admitted_utc"] = datetime.now(UTC).isoformat()
    write(folder / "manifest.json", metadata)
    return folder


async def run(name, suite, rounds):
    order = design(suite, rounds)
    folder = prepare(name, suite, order)
    with Board() as board:
        prefix = suite.startswith("speed-header-")
        models = Models(
            accelerated=suite.startswith("speed-"),
            prefix_board=board if prefix else None,
        )
        try:
            async with desktop(show=False) as (desk, cdp):
                warmup = []
                for arm in arms_for(suite):
                    board.check()
                    item = {
                        "run": f"warm-{arm}",
                        "round": 0,
                        "case": -1,
                        "seed": 71003,
                        "mode": arm,
                        "flipped": True,
                        "task": asdict(WARM_PLAN if arm in PROTOCOLS else WARM),
                    }
                    row = await trial(folder, item, models, board, desk, cdp)
                    warmup.append([arm, row["success"], row["e2e_ms"]])
                write(
                    folder / "warmup.json",
                    {
                        **models.warmup,
                        "edge": desk.page.context.browser.version,
                        "trials": warmup,
                    },
                )
                for k, item in enumerate(order, 1):
                    board.check()
                    row = await trial(folder, item, models, board, desk, cdp)
                    if (
                        suite.endswith("pilot")
                        or not row["success"]
                        or k % 16 == 0
                        or k == len(order)
                    ):
                        print(
                            k,
                            len(order),
                            row["run"],
                            row["success"],
                            row["strict"],
                            row["e2e_ms"],
                            row["vision_frames"],
                            row["producer"],
                            flush=True,
                        )
            if prefix:
                write(folder / "postflight.json", models.qwen.finish())
        finally:
            models.close()
    print(folder, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("id", help="unused directory name below artifacts/paired/")
    p.add_argument("--suite", choices=SUITES, default="pilot")
    p.add_argument("--rounds", type=int)
    args = p.parse_args()
    n = (
        args.rounds
        if args.rounds is not None
        else (1 if args.suite.endswith("pilot") else 4)
    )
    asyncio.run(run(args.id, args.suite, n))
