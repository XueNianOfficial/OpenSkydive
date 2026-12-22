"""Use the local Qwen model on new requests, never consult benchmark plan files."""

import argparse
import asyncio
import json
import threading
from time import perf_counter
from uuid import uuid4

import torch

from . import OUT
from .actions import FastInterrupt
from .agent import Eye, Unresolved, describe
from .environment import panel
from .runtime import Session
from .semantic import Qwen, is_memory_instruction


async def main(opts):
    torch.set_num_threads(1)
    q = Qwen()
    eye = Eye()
    folder = OUT / "runs" / uuid4().hex[:10]
    folder.mkdir(exist_ok=True, parents=True)
    async with panel(opts.show) as env:
        await env.reset(opts.seed, opts.layout)
        run = Session(env, eye, teacher=q, verify=opts.verify)
        times = []

        async def execute_pending(started, planned, s):
            try:
                while run.agent.pending:
                    await run.one()
                    if opts.show:
                        await asyncio.sleep(0.25)
                times.append(
                    {
                        "prompt": s,
                        "language_ms": (planned - started) * 1000,
                        "wall_ms": (perf_counter() - started) * 1000,
                    }
                )
            except asyncio.CancelledError:
                raise
            except (ValueError, LookupError, Unresolved) as exc:
                run.agent.interrupt()
                print("暂停", exc, flush=True)

        async def accept(s, wait=True):
            note = is_memory_instruction(s)
            body = s[1:] if s.startswith("@") else s
            started = perf_counter()
            if note and (s.startswith("@") or not any(n in body for n in ("打开", "去", "进入", "查看", "回到", "返回"))):
                if run.agent.last is None:
                    raise Unresolved("先选择一个工具")
                z = await asyncio.to_thread(q.text, [body])
                probability = run.update(body, z[0])
                print("记忆写入权重", round(probability, 4), flush=True)
                return None
            if FastInterrupt.is_hard_stop(s):
                _, ms = await run.preempt(s)
                print(f"已急停 ({ms:.2f} ms)", flush=True)
                times.append({"prompt": s, "preempt_ms": ms, "wall_ms": ms})
                return None
            epoch, preempt_ms = await run.preempt(s)
            raw = (await asyncio.to_thread(q.generate, [s]))[0]
            if note and run.agent.epoch == epoch:
                # Joint action + memory utterance (e.g., "打开相机并设为常用").
                raw = raw.strip() + "|记住"
            if not run.agent.install(epoch, raw):
                return None
            run.raw = raw
            run.prompt = s
            print(
                f"计划 {describe(run.agent.pending) or '停止'} (急停 {preempt_ms:.2f} ms)",
                flush=True,
            )
            planned = perf_counter()
            if wait:
                await execute_pending(started, planned, s)
                return None
            return asyncio.create_task(execute_pending(started, planned, s))

        if opts.interactive:
            loop = asyncio.get_running_loop()
            queue = asyncio.Queue()

            def reader():
                while True:
                    try:
                        line = input("输入任务（随时可输入“停/算了”打断，空行退出）> ")
                    except EOFError:
                        line = ""
                    loop.call_soon_threadsafe(queue.put_nowait, line.strip())
                    if not line.strip():
                        break

            threading.Thread(target=reader, daemon=True).start()
            worker = None
            while True:
                s = await queue.get()
                if not s:
                    if worker and not worker.done():
                        await run.preempt("退出")
                        worker.cancel()
                        await asyncio.gather(worker, return_exceptions=True)
                    break
                if worker and not worker.done():
                    await run.preempt(s)
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                try:
                    worker = await accept(s, wait=False)
                except (ValueError, LookupError, Unresolved) as exc:
                    run.agent.interrupt()
                    print("暂停", exc, flush=True)
        else:
            for line in opts.task or [
                "先打开相机",
                "请记住刚才打开的工具，以后设为常用。",
                "先去主页，再打开常用项。",
            ]:
                await accept(line, wait=True)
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
