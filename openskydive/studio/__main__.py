"""Run custom Chinese commands against the local board, never the OS desktop."""

import argparse
import asyncio
import json
from time import perf_counter
from uuid import uuid4

import torch

from . import OUT, VARIANTS
from .agent import Agent, Unresolved
from .arena import Device, board, reset, scene


async def run(args):
    torch.set_num_threads(1)
    agent = Agent(args.model)
    folder = OUT / "runs" / uuid4().hex[:10]
    folder.mkdir(parents=True)
    async with board(visible=args.show) as (page, feed):
        items = scene(args.seed)
        await reset(page, items, "STUDIO 12")
        marker = perf_counter()
        frame = await feed.get(after=marker)
        objects, _ = agent.eye(frame.rgb)
        print("可见对象", "  ".join(r.label for r in objects))
        device = Device(page)
        trace = []
        commands = args.prompt or ["请在画板上画线连接US、F7、UA3"]

        async def perform(text):
            try:
                marker = perf_counter()
                for i in range(28):
                    frame = await feed.get(after=marker)
                    step = await asyncio.to_thread(
                        agent.act, frame.rgb, text if not i else None
                    )
                    trace.append(
                        {
                            **step,
                            "instruction": text,
                            "seq": frame.seq,
                            "capture": frame.ms,
                        }
                    )
                    await device.send(step["cmd"])
                    marker = perf_counter()
                    print(step["cmd"], round(step["ms"], 2), "ms")
                    if step["op"] == "done":
                        return
                    if args.show:
                        await asyncio.sleep(0.20)
                raise RuntimeError("action budget exhausted")
            finally:
                if device.down:
                    await page.keyboard.press("Escape")
                await device.release()

        try:
            if args.interactive:
                while text := (
                    await asyncio.to_thread(input, "输入指令，回车退出 > ")
                ).strip():
                    try:
                        await perform(text)
                    except (Unresolved, ValueError) as exc:
                        print(exc)
            else:
                for text in commands:
                    await perform(text)
        finally:
            await page.screenshot(path=str(folder / "board.png"))
            (folder / "actions.json").write_text(
                json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf8"
            )
            print(folder)
            if args.show:
                await asyncio.sleep(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=VARIANTS, default="transformer")
    p.add_argument("--seed", type=int, default=3281)
    p.add_argument("--show", action="store_true")
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--prompt", action="append")
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
