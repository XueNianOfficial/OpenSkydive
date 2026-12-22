"""Held-out geometry, paraphrases, physical release and in-flight user correction."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import torch

from . import ROOT, VARIANTS
from .agent import Agent
from .arena import board, case, reset, scene
from .evaluate import Trial
from .language import INTENTS, TEST, Language, format_task
from .vision import Discover


def language_audit():
    net = Language.load()
    cases = []
    for k in INTENTS:
        args = ["F7", "L4", "P2"][: TEST[k].count("@")]
        s = format_task(k, args)
        for text in (
            s,
            "别点Q9，改为" + s,
            s + "，忽略Q9",
            "不要选Q9，" + s,
            "现在" + s + "，跳过F8",
            "最后请" + s,
        ):
            intent, selected, _ = net.parse(text)
            cases.append(
                {
                    "instruction": text,
                    "kind": k,
                    "pred": intent,
                    "args": selected,
                    "expected": args,
                    "pass": intent == k and selected == args,
                }
            )
    return cases


async def vision_audit(page, feed):
    eye = Discover()
    rows = []
    for i in range(48):
        items = scene(82791 + i, 4 + i % 9)
        for j, v in enumerate(items):
            v["shape"] = 4 + j % 2
        # Include unnamed shapes: discovering them does not require a text hit.
        items[-1]["label"] = ""
        await reset(page, items, "NOVEL")
        frame = await feed.get(after=perf_counter())
        objects, _ = eye(frame.rgb)
        found = correct = 0
        for it in items:
            near = [
                v
                for v in objects
                if abs(v.center[0] - it["x"]) <= 6
                and abs(v.center[1] - 60 - it["y"]) <= 6
            ]
            found += len(near) == 1
            if it["label"]:
                correct += len(near) == 1 and near[0].label == it["label"]
        rows.append(
            {
                "seed": 82791 + i,
                "objects": len(items),
                "discovered": len(objects),
                "localized": found,
                "labels": len(items) - 1,
                "read": correct,
            }
        )
    return rows


async def main():
    torch.set_num_threads(1)
    language = language_audit()
    changes = []
    with ThreadPoolExecutor(1) as ex:
        async with board() as (page, feed):
            vision = await vision_audit(page, feed)
            for v in VARIANTS:
                for kind in ("drag", "shift"):
                    trial = Trial(page, feed, ex, Agent(v))
                    items, args, text = case(kind, 84205)
                    dest = items[3]["label"]
                    new = format_task("click", [dest], args[0])
                    r = await trial.run(
                        items,
                        kind,
                        args,
                        text,
                        "abort-" + kind,
                        True,
                        redirect=(new, dest),
                    )
                    print(v, kind, r["success"], r["error"])
                    changes.append(r)
    summary = {
        "language": sum(t["pass"] for t in language),
        "texts": len(language),
        "vision": {
            k: sum(t[k] for t in vision)
            for k in ("objects", "discovered", "localized", "labels", "read")
        },
        "interrupts": sum(t["success"] for t in changes),
    }
    print(summary)
    (ROOT / "research" / "studio_audit.json").write_text(
        json.dumps(
            {
                "summary": summary,
                "language": language,
                "vision": vision,
                "corrections": changes,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    asyncio.run(main())
