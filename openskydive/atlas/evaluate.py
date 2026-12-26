"""Unmodified planner outputs, held-out layouts, update and preemption tests."""

import argparse
import asyncio
import json

import cv2
import numpy as np
import torch

from . import OUT, ROOT
from .agent import Eye, Unresolved
from .environment import panel
from .holdout import HELDOUT, NEW
from .runtime import Session
from .scenarios import PLANS, UPDATES

LIVE = OUT / "live"
STYLES = ("rail", "bar", "orbit")


def records(session, expected, tag, error):
    env = session.env
    trace = session.history
    row = {
        "name": tag,
        "style": env.style,
        "seed": env.seed,
        "expected": expected,
        "actual": "".join(env.hits),
        "actions": env.actions,
        "success": not error
        and env.misses == 0
        and expected == "".join(env.hits)
        and (bool(expected) or not env.actions),
        "error": error,
        "events": session.events,
    }
    if session.save and trace:
        folder = LIVE / tag
        folder.mkdir(parents=True, exist_ok=True)
        for i, rgb in enumerate(session.frames):
            cv2.imwrite(
                str(folder / f"{i:03d}.png"),
                rgb[:, :, ::-1],
                [cv2.IMWRITE_PNG_COMPRESSION, 1],
            )
        (folder / "run.json").write_text(
            json.dumps({**row, "trace": trace}, ensure_ascii=False), encoding="utf8"
        )
    row["steps"] = [
        {
            k: s[k]
            for k in (
                "target",
                "next_page",
                "point",
                "ms",
                "dispatch",
                "capture",
                "cycle",
                "execute",
                "stages",
            )
        }
        for s in trace
    ]
    return row


def metrics(rows):
    steps = [s for r in rows for s in r["steps"]]
    return {
        "success": sum(r["success"] for r in rows),
        "tasks": len(rows),
        "clicks": len(steps),
        "over30": sum(s["ms"] >= 30 for s in steps),
        **{
            k: np.percentile([s[k] for s in steps], [50, 95, 99, 100]).round(3).tolist()
            for k in ("ms", "dispatch", "cycle")
        },
    }


async def evaluate(checkpoint="pointer.pt", *, save=True):
    torch.set_num_threads(1)
    eye = Eye(checkpoint)
    initial = json.loads((OUT / "plans.json").read_text(encoding="utf8"))
    final = json.loads((OUT / "holdout.json").read_text(encoding="utf8"))
    embeddings = torch.load(OUT / "eval_text.pt", weights_only=True)

    def old(i):
        s = PLANS[i][0]
        return s, initial[s]

    rows = []
    extras = []
    async with panel() as env:
        await env.reset(720, "grid")
        session = Session(env, eye)
        session.install(*old(14))
        await session.finish()
        for j, style in enumerate(STYLES):
            for i, (text, answer) in enumerate(HELDOUT + NEW):
                await env.reset(8500 + 37 * i + 271 * j, style)
                session = Session(env, eye, save=save)
                err = None
                expected = answer.replace("-", "").replace("X", "F")
                if "X" in answer:
                    expected = "F" + expected
                try:
                    if "X" in answer:
                        session.install(*old(14))
                        await session.finish()
                        session.update(UPDATES[0][0], embeddings[0])
                    session.install(text, final[text])
                    await session.finish()
                except (Unresolved, LookupError, ValueError) as exc:
                    err = str(exc)
                row = records(session, expected, f"{style}-{i:02d}", err)
                rows.append(row)
                if not row["success"]:
                    print("fail", row["name"], expected, row["actual"], err, flush=True)
            print(style, metrics(rows[-len(HELDOUT + NEW) :]), flush=True)
            for test in ("redirect", "memory"):
                await env.reset(4310 + 371 * j, style)
                session = Session(env, eye, save=save)
                err = None
                expected = "LDB" if test == "redirect" else "FDBD"
                try:
                    if test == "redirect":
                        session.install(*old(5))
                        while session.agent.pending == "LAF":
                            await session.one()
                        expected = "LDB"
                        await session.one(replace=old(11))
                        await session.finish()
                    else:
                        for cmd, note in [(14, 0), (15, 1), (16, 5)]:
                            session.install(*old(cmd))
                            await session.finish()
                            session.update(UPDATES[note][0], embeddings[note])
                        session.install(*old(17))
                        await session.finish()
                except (Unresolved, LookupError, ValueError) as exc:
                    err = str(exc)
                extras.append(records(session, expected, f"{style}-{test}", err))
    report = {
        "summary": metrics(rows),
        "extras": metrics(extras),
        "tasks": rows,
        "checks": extras,
    }
    print(report["summary"], report["extras"])
    return report


async def main(ablate=False):
    if ablate:
        filename = "atlas_distill_tasks.json"
        report = {}
        for key, name in (("no_distill", "control"), ("with_distill", "distilled")):
            result = await evaluate(f"ablation_{name}.pt", save=False)
            report[key] = {
                "summary": result["summary"],
                "extras": result["extras"],
                "failed": [
                    r["name"]
                    for r in result["tasks"] + result["checks"]
                    if not r["success"]
                ],
            }
    else:
        filename = "atlas_results.json"
        report = await evaluate()
    (ROOT / "research" / filename).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablate-distill", action="store_true")
    asyncio.run(main(parser.parse_args().ablate_distill))
