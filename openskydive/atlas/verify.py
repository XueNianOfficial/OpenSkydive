"""End-to-end, uncached instructions. Keep the inputs independent of training or prompt tuning."""

import asyncio
import json
from time import perf_counter as now

import torch

from . import ROOT
from .agent import Eye, Unresolved
from .environment import panel
from .runtime import Session
from .semantic import Qwen

FRESH = [
    ("收件箱里的事等会儿再说，先去看一下收藏。", "C"),
    ("打开搜索，再打开播放，然后回到搜索。", "AGA"),
    ("去一下首页，我还要接着查看日历。", "BE"),
    ("麻烦打开两次相机，再切回首页。", "FFB"),
    ("我想看回收站，接下来进入云盘。", "LI"),
    ("先下载，等一下，改成打开邮件，不下载了。", "D"),
    ("锁定以前先把喜欢点一下。", "KJ"),
    ("先按收藏键，再按喜欢，最后开始播放。", "CKG"),
    ("刚才说要去首页，现在不用去了，帮我搜索。", "A"),
    ("能把云盘打开吗？再帮我点下载。", "IH"),
    ("现在先不要做操作。", "-"),
    ("请帮忙打开地图找路。", "-"),
]


async def main():
    torch.set_num_threads(1)
    q = Qwen()
    eye = Eye()
    q.generate(["打开搜索"])
    tests = []
    async with panel() as env:
        for i, (text, target) in enumerate(FRESH):
            style = ("rail", "bar", "orbit")[i % 3]
            await env.reset(90122 + 311 * i, style)
            session = Session(env, eye)
            error = None
            code = None
            start = now()
            raw = (await asyncio.to_thread(q.generate, [text]))[0]
            planned = now()
            try:
                session.install(text, raw)
                code = session.agent.pending or "-"
                await session.finish()
            except (ValueError, LookupError, Unresolved) as exc:
                error = str(exc)
            end = now()
            executed = "".join(env.hits) or "-"
            ok = (
                not error
                and env.misses == 0
                and executed == target
                and (target != "-" or not env.actions)
            )
            tests.append(
                {
                    "instruction": text,
                    "style": style,
                    "target": target,
                    "raw": raw,
                    "code": code,
                    "plan_exact": code == target,
                    "success": ok,
                    "error": error,
                    "clicked": env.actions,
                    "language_ms": (planned - start) * 1000,
                    "wall_ms": (end - start) * 1000,
                }
            )
            print(i, target, code, executed, ok)
    (ROOT / "research" / "atlas_fresh.json").write_text(
        json.dumps(tests, indent=2, ensure_ascii=False), encoding="utf8"
    )


if __name__ == "__main__":
    asyncio.run(main())
