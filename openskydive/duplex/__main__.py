"""Interactive and single-prompt real Windows desktop CLI with live stdin preemption."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import threading
from collections.abc import AsyncIterator
from uuid import uuid4

import torch

from . import MODE_NAMES, OUT
from .evaluate import _maybe_await, normalize_snapshot, timeline


async def read_stdin_lines(prompt_label: str = "Duplex> ") -> AsyncIterator[str]:
    """Non-blocking background stdin reader enabling mid-action 改口 and 急停."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[str] = asyncio.Queue()

    def _reader() -> None:
        while True:
            try:
                line = input(prompt_label).strip()
            except EOFError:
                line = ""
            loop.call_soon_threadsafe(queue.put_nowait, line)
            if not line:
                break

    threading.Thread(target=_reader, daemon=True).start()
    while True:
        line = await queue.get()
        if not line:
            break
        yield line


async def run_cli(
    opts: argparse.Namespace,
    line_source: AsyncIterator[str] | None = None,
    components: dict | None = None,
    runs_dir: object | None = None,
) -> dict:
    """Run DuplexPipeline on the real Windows desktop arena (or injected test components)."""
    if components is None:
        torch.set_num_threads(1)
        from ..atlas.semantic import Qwen
        from .desktop_env import RealDesktopEnv
        from .fast_planner import FastSpeculativePlanner
        from .model import DuplexVision
        from .runtime import MODES, DuplexPipeline
        from .streams import DuplexEyes
        from .win32_driver import MssArenaFeed, Win32Driver
        if getattr(opts,"input_backend","sendinput")=="targeted_native":
            from .targeted_driver import TargetedNativeDriver
            Win32Driver = TargetedNativeDriver

        vision = DuplexVision.load(getattr(opts, "vision_checkpoint", None))
        fast_planner = (
            FastSpeculativePlanner.load()
            if hasattr(FastSpeculativePlanner, "load")
            else FastSpeculativePlanner()
        )
        qwen = Qwen()
    else:
        RealDesktopEnv = components["RealDesktopEnv"]
        MssArenaFeed = components["MssArenaFeed"]
        Win32Driver = components["Win32Driver"]
        DuplexEyes = components["DuplexEyes"]
        DuplexPipeline = components["DuplexPipeline"]
        MODES = components["MODES"]
        vision = components["vision"]
        fast_planner = components.get("fast_planner")
        qwen = components["qwen"]

    mode = MODES[opts.mode]
    continuous = getattr(mode, "continuous", opts.mode != "serial_ondemand")
    faults = ((opts.fault_stage, opts.fault),) if opts.fault else ()

    env_cm = (RealDesktopEnv(input_backend=getattr(opts,"input_backend","sendinput"))
              if components is None else RealDesktopEnv())
    async with env_cm as env:
        await _maybe_await(env.reset(seed=opts.seed, faults=faults))
        driver = Win32Driver(allowed_pids=env.allowed_pids)
        if hasattr(env, "attach_driver"):
            env.attach_driver(driver)
        feed_cm = (
            MssArenaFeed(continuous=continuous)
            if "continuous" in inspect.signature(MssArenaFeed).parameters
            else MssArenaFeed()
        )
        if hasattr(env, "attach_feed"):
            env.attach_feed(feed_cm)
        async with feed_cm as feed:
            eyes_kw = {}
            sig_eyes = inspect.signature(DuplexEyes).parameters
            if "mode" in sig_eyes:
                eyes_kw["mode"] = mode
            elif "continuous" in sig_eyes:
                eyes_kw["continuous"] = continuous

            async with DuplexEyes(feed, vision, **eyes_kw) as eyes:
                pipe_kw = {}
                if "fast_planner" in inspect.signature(DuplexPipeline).parameters:
                    pipe_kw["fast_planner"] = fast_planner
                pipe = DuplexPipeline(qwen, eyes, driver, mode, **pipe_kw)
                watchers: list[asyncio.Task] = []

                async def report_when_done(req) -> None:
                    await req.done.wait()
                    elapsed = (req.end - req.start) * 1000.0
                    route = getattr(req, "planner_route", "plan")
                    err = getattr(req, "error", "")
                    raw = getattr(req, "raw", "")
                    print(
                        f"[#{req.version}] status={req.status} route={route} "
                        f"plan={raw!r} err={err!r} ({elapsed:.1f} ms)",
                        flush=True,
                    )

                try:
                    if opts.interactive:
                        print(
                            "Stage 15 Duplex 真实桌面全双工交互已启动。\n"
                            "示例：打开记事本，输入「周五复盘纪要」并保存\n"
                            "执行途中可随时输入改口指令或“停”立即抢占，空行退出。",
                            flush=True,
                        )
                        stream = line_source or read_stdin_lines()
                        async for line in stream:
                            req = pipe.submit(line)
                            watchers.append(asyncio.create_task(report_when_done(req)))
                        await pipe.finish()
                    else:
                        prompt_text = opts.prompt or opts.task
                        req = pipe.submit(prompt_text)
                        watchers.append(asyncio.create_task(report_when_done(req)))
                        if opts.revision:
                            if opts.preempt_after_ms > 0:
                                await asyncio.sleep(opts.preempt_after_ms / 1000.0)
                            else:
                                ev = getattr(req, "first_action", None) or getattr(
                                    req, "first_open", None
                                )
                                if ev is not None:
                                    waits = [asyncio.create_task(ev.wait()),
                                             asyncio.create_task(req.done.wait())]
                                    _, pending = await asyncio.wait(
                                        waits, return_when=asyncio.FIRST_COMPLETED)
                                    for pending_task in pending:
                                        pending_task.cancel()
                                    await asyncio.gather(*waits, return_exceptions=True)
                            req2 = pipe.submit(opts.revision)
                            watchers.append(asyncio.create_task(report_when_done(req2)))
                        await pipe.finish()

                    if watchers:
                        await asyncio.gather(*watchers, return_exceptions=True)
                finally:
                    await _maybe_await(driver.cancel_active())
                    if hasattr(driver, "close"):
                        driver.close()

                await _maybe_await(env.settle())
                result = timeline(pipe) if pipe.requests else {"requests": [], "actions": []}
                if hasattr(env, "evaluator"):
                    result["desktop_state"] = normalize_snapshot(
                        env.evaluator.snapshot(), driver=driver
                    )

    from pathlib import Path

    target_runs_dir = Path(runs_dir) if runs_dir is not None else (OUT / "runs")
    target_runs_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_runs_dir / f"{uuid4().hex[:12]}.json"
    out_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(out_path, flush=True)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=61501)
    p.add_argument("--mode", choices=list(MODE_NAMES), default="duplex_full")
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--vision-checkpoint", help="Explicit trained vision candidate for scoped CLI")
    p.add_argument("--input-backend",choices=("sendinput","targeted_native"),default="sendinput")
    p.add_argument(
        "--prompt",
        default="",
        help="Chinese instruction to execute on the real desktop arena",
    )
    p.add_argument(
        "--task",
        default="打开记事本，输入「阶段十五实时交互测试」并保存",
        help="Alias for --prompt when --prompt is omitted",
    )
    p.add_argument("--revision", default="", help="Optional mid-flight preemption utterance")
    p.add_argument(
        "--preempt-after-ms",
        type=int,
        default=0,
        help="If >0 with --revision, inject preemption after N ms; else after first action",
    )
    p.add_argument(
        "--fault",
        choices=("busy_delay", "modal", "drop_click", "wrong_focus", "truncate_text"),
    )
    p.add_argument("--fault-stage", default="open")
    return p.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(run_cli(parse_args()))
