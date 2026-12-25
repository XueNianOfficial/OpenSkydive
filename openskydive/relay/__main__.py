"""Local interactive Relay test desktop. All input stays inside the isolated page."""

import argparse
import asyncio
import json
from uuid import uuid4

import torch

from ..atlas.__main__ import read_lines
from ..atlas.semantic import Qwen
from . import OUT
from .environment import desktop, feed
from .evaluate import timeline
from .model import Vision
from .runtime import MODES, Pipeline
from .streams import Eyes


async def main(opts):
    torch.set_num_threads(1)
    vision = Vision()
    q = Qwen()
    mode = MODES["parallel"]
    async with desktop(opts.show) as (desk, cdp):
        await desk.reset(
            opts.seed, opts.flip, [("open", opts.fault)] if opts.fault else []
        )
        async with feed(cdp, True) as camera, Eyes(camera, vision, True) as eyes:
            pipe = Pipeline(q, eyes, desk.dispatch, mode)

            async def status(req):
                await req.done.wait()
                print(
                    f"#{req.version}  {req.status}  {req.raw}  {req.error}  {(req.end - req.start) * 1000:.1f} ms",
                    flush=True,
                )

            if opts.interactive:
                print("例：先打开相机，再打开邮件，记录「周五开会」。输入“停”可打断。")
                async with asyncio.TaskGroup() as jobs:
                    async for line in read_lines():
                        req = pipe.submit(line or "停")
                        jobs.create_task(status(req))
                    await pipe.finish()
            else:
                req = pipe.submit(opts.task)
                await pipe.finish()
                await status(req)
            result = timeline(pipe)
            result["received"] = desk.log
            if opts.show and not opts.interactive:
                await asyncio.sleep(1)
    folder = OUT / "runs"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (uuid4().hex[:12] + ".json")
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
    print(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=60571)
    p.add_argument("--show", action="store_true")
    p.add_argument("--flip", action="store_true")
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--task", default="先打开相机，再打开邮件，记录「周五开会」")
    p.add_argument("--fault", choices=("delay", "refuse", "wrong"))
    asyncio.run(main(p.parse_args()))
