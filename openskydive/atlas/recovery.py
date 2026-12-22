"""Recheck only earlier failed trials, separate from the original blind test."""

import asyncio
import json

import torch

from . import ROOT
from .agent import Eye, Unresolved
from .environment import panel
from .runtime import Session
from .semantic import Qwen


async def main():
    torch.set_num_threads(1)
    eye = Eye()
    teacher = Qwen()
    targets = []
    base = ROOT / "research"
    failed = [
        r
        for r in json.loads((base / "atlas_results.json").read_text(encoding="utf8"))[
            "tasks"
        ]
        if not r["success"]
    ]
    for r in failed:
        e = r["events"][0]
        targets.append((r["seed"], r["style"], e["text"], e["raw"], r["expected"]))
    for i, r in enumerate(
        json.loads((base / "atlas_fresh.json").read_text(encoding="utf8"))
    ):
        if not r["success"]:
            targets.append(
                (90122 + 311 * i, r["style"], r["instruction"], r["raw"], r["target"])
            )
    rows = []
    async with panel() as env:
        for seed, style, prompt, raw, target in targets:
            await env.reset(seed, style)
            run = Session(env, eye, teacher=teacher)
            run.install(prompt, raw)
            error = None
            try:
                await run.finish()
            except Unresolved as exc:
                error = str(exc)
            success = not error and "".join(env.hits) == target and not env.misses
            times = [s["dispatch"] for s in run.history if s["teacher"]]
            rows.append(
                {
                    "seed": seed,
                    "success": success,
                    "actions": env.actions,
                    "error": error,
                    "teacher_ms": times,
                    "trace": run.history,
                }
            )
            print(seed, success, env.actions, error, times)
    (base / "atlas_recovery.json").write_text(
        json.dumps(rows, ensure_ascii=False), encoding="utf8"
    )


if __name__ == "__main__":
    asyncio.run(main())
