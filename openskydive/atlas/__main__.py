"""Use the local Qwen model on new requests, never consult benchmark plan files."""

import argparse
import asyncio
import json
from time import perf_counter
from uuid import uuid4

import torch

from . import OUT
from .agent import Eye, Unresolved, describe
from .environment import panel
from .runtime import Session
from .semantic import Qwen


async def main(opts):
    torch.set_num_threads(1)
    q = Qwen()
    eye = Eye()
    folder = OUT / "runs" / uuid4().hex[:10]
    folder.mkdir(exist_ok=True, parents=True)
    async with panel(opts.show) as env:
        await env.reset(opts.seed, opts.layout)
        run = Session(env, eye, teacher=q)
        times = []

        async def accept(s):
            note = s.startswith("@")
            started = perf_counter()
            if note:
                if run.agent.last is None:
                    raise Unresolved("先选择一个工具")
                z = await asyncio.to_thread(q.text, [s[1:]])
                probability = run.update(s[1:], z[0])
                print("记忆写入权重", round(probability, 4))
            else:
                epoch = run.agent.interrupt()
                raw = (await asyncio.to_thread(q.generate, [s]))[0]
                if not run.agent.install(epoch, raw):
                    return
                run.raw = raw
                run.prompt = s
                print("计划", describe(run.agent.pending) or "停止")
            planned = perf_counter()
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

        if opts.interactive:
            while s := (
                await asyncio.to_thread(input, "输入任务，@ 表示记忆指令，空行退出 > ")
            ).strip():
                try:
                    await accept(s)
                except (ValueError, LookupError, Unresolved) as exc:
                    run.agent.interrupt()
                    print("暂停", exc)
        else:
            for line in opts.task or [
                "先打开相机",
                "@请记住刚才打开的工具，以后设为常用。",
                "先去主页，再打开常用项。",
            ]:
                await accept(line)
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
    p.add_argument("--seed", type=int, default=16203)
    p.add_argument(
        "--layout", choices=["rail", "bar", "orbit", "grid"], default="orbit"
    )
    p.add_argument("--task", action="append")
    asyncio.run(main(p.parse_args()))
