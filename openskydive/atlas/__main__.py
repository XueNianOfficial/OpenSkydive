"""Use the local Qwen model on new requests, never consult benchmark plan files."""

import argparse
import asyncio
import json
import threading
from time import perf_counter
from uuid import uuid4

import torch

from . import MEMORIZE, OUT
from .actions import FastInterrupt
from .agent import Eye, Unresolved, describe
from .environment import panel
from .runtime import Session
from .semantic import Qwen, parse, split_instruction


async def read_lines():
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()

    def reader():
        while True:
            try:
                line = input("输入任务（随时可输入“停/算了”打断，空行退出）> ").strip()
            except EOFError:
                line = ""
            loop.call_soon_threadsafe(queue.put_nowait, line)
            if not line:
                break

    threading.Thread(target=reader, daemon=True).start()
    while line := await queue.get():
        yield line
    yield ""


async def run_commands(run, q, lines, *, interactive=False, show=False):
    """Keep reading during planning. Only one worker may use Qwen/Eye at a time."""
    times = []

    async def process(previous, text, epoch, started):
        if previous is not None:
            # Cancelling asyncio.to_thread would leave its GPU work running.
            await previous
        if run.agent.epoch != epoch:
            return
        request = run.request_id
        try:
            command, note = split_instruction(text)
            language_start = perf_counter()
            if command:
                raw = (
                    await asyncio.to_thread(
                        q.generate,
                        [command],
                        cancel_check=lambda: run.agent.epoch != epoch,
                    )
                )[0]
                if run.agent.epoch != epoch:
                    return
                plan = parse(raw)
                if MEMORIZE in plan:
                    raise ValueError("规划器不能自行写入记忆")
                if not run.install(text, raw, epoch=epoch):
                    return
                print("计划", describe(plan) or "停止", flush=True)
                if not plan:
                    note = None
            planned = perf_counter()
            memory_ms = 0.0
            while run.request_id == request and run.agent.pending:
                await run.one()
                if show:
                    await asyncio.sleep(0.25)
            if run.request_id != request:
                return
            if note is not None:
                if run.agent.last is None:
                    raise Unresolved("先选择一个工具")
                version = run.agent.epoch
                memory_start = perf_counter()
                vec = (await asyncio.to_thread(q.text, [note]))[0]
                if run.agent.epoch != version:
                    return
                probability = run.update(note, vec)
                memory_ms = (perf_counter() - memory_start) * 1000
                print("记忆写入权重", round(probability, 4), flush=True)
            times.append(
                {
                    "prompt": text,
                    "language_ms": (planned - language_start) * 1000
                    if command
                    else 0.0,
                    "memory_ms": memory_ms,
                    "wall_ms": (perf_counter() - started) * 1000,
                }
            )
        except (ValueError, LookupError, Unresolved) as exc:
            if run.request_id != request:
                return
            run.agent.interrupt()
            run.events.append({"type": "pause", "text": text, "error": str(exc)})
            print("暂停", exc, flush=True)

    worker = None
    async for text in lines:
        started = perf_counter()
        epoch, ms = await run.preempt(text or "退出")
        if not text:
            break
        if FastInterrupt.is_hard_stop(text):
            print(f"已急停 ({ms:.2f} ms)", flush=True)
            times.append({"prompt": text, "preempt_ms": ms, "wall_ms": ms})
            continue
        worker = asyncio.create_task(process(worker, text, epoch, started))
        if not interactive:
            await worker
            worker = None
    if worker is not None:
        await worker
    return times


async def main(opts):
    torch.set_num_threads(1)
    q = Qwen()
    eye = Eye()
    folder = OUT / "runs" / uuid4().hex[:10]
    folder.mkdir(exist_ok=True, parents=True)
    async with panel(opts.show) as env:
        await env.reset(opts.seed, opts.layout)
        run = Session(env, eye, teacher=q, verify=opts.verify)
        if opts.interactive:
            lines = read_lines()
        else:

            async def batch():
                for line in opts.task or [
                    "先打开相机",
                    "请记住刚才打开的工具，以后设为常用。",
                    "先去主页，再打开常用项。",
                ]:
                    yield line

            lines = batch()
        times = await run_commands(
            run, q, lines, interactive=opts.interactive, show=opts.show
        )
        report = {
            "latency": times,
            "trace": run.history,
            "events": run.events,
            "received": env.actions,
        }
        (folder / "run.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
        )
        print(folder, env.actions, times)
        if opts.show:
            await asyncio.sleep(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--show", action="store_true")
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--seed", type=int, default=16203)
    p.add_argument(
        "--layout", choices=["rail", "bar", "orbit", "grid"], default="orbit"
    )
    p.add_argument("--task", action="append")
    asyncio.run(main(p.parse_args()))
