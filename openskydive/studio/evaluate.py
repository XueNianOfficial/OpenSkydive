"""Independent closed-loop browser tasks, including an extended live binding test."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as now

import cv2
import numpy as np
import torch

from . import OUT, ROOT, VARIANTS
from .agent import Agent, Unresolved
from .arena import Device, board, case, grade, reset, scene
from .language import format_task

TASKS = ("hover", "click", "shift", "drag", "type", "draw")
SEEDS = (3281, 8712, 12639, 61059, 27084, 94827, 56231, 45160)
LIVE = OUT / "live"


def stats(rows):
    steps = [s for row in rows for s in row["steps"]]

    def summary(v):
        return np.percentile(v, [50, 95, 99, 100]).round(3).tolist() if v else []

    return {
        "success": sum(r["success"] for r in rows),
        "trials": len(rows),
        "steps": len(steps),
        "over30": sum(s["ms"] >= 30 for s in steps),
        "decisions": summary([s["ms"] for s in steps]),
        "capture": summary([s["capture"] for s in steps]),
        "age": summary([s["age"] for s in steps]),
        "cycle": summary([s["cycle"] for s in steps]),
        "total": summary([s["loop"] for s in steps]),
        "skipped": sum(s["skipped"] for s in steps),
        "overlap": sum(s["overlap"] for s in steps),
    }


class Trial:
    def __init__(self, page, feed, executor, agent):
        self.page = page
        self.feed = feed
        self.executor = executor
        self.agent = agent
        self.device = Device(page)

    async def run(self, items, kind, args, text, tag, save=False, redirect=None):
        await reset(self.page, items, tag)
        boundary = now()
        seq = None
        steps = []
        trace = []
        error = None
        prompt = text
        changes = []
        frames = []
        folder = LIVE / f"{tag}-{self.agent.kind}"
        if save:
            folder.mkdir(exist_ok=True, parents=True)
        try:
            for index in range(28):
                previous = boundary
                frame = await self.feed.get(after=boundary)
                received = now()
                row = await asyncio.get_running_loop().run_in_executor(
                    self.executor, self.agent.act, frame.rgb, prompt
                )
                prompt = None
                issued = now()
                await self.device.send(row["cmd"])
                if redirect and not changes and (self.device.down or self.device.keys):
                    # The evaluator delivers a new utterance while an input is held.
                    if self.device.down:
                        await self.page.keyboard.press("Escape")
                    await self.device.release()
                    prompt, _expected = redirect
                    changes.append({"after": index, "text": prompt})
                    row["interrupt"] = prompt
                boundary = now()
                row.update(
                    cycle=(boundary - previous) * 1000,
                    wait=(received - previous) * 1000,
                    capture=frame.ms,
                    seq=frame.seq,
                    age=(received - frame.end) * 1000,
                    skipped=frame.seq - seq - 1 if seq is not None else 0,
                    execute=(boundary - issued) * 1000,
                    loop=(boundary - frame.start) * 1000,
                    overlap=self.feed.count > frame.seq,
                )
                seq = frame.seq
                trace.append(row)
                steps.append({k: v for k, v in row.items() if k != "raw"})
                if save:
                    frames.append(frame.rgb)
                if row["op"] == "done":
                    break
            else:
                error = "action budget"
        except (ValueError, Unresolved) as exc:
            error = str(exc)
        finally:
            # Score before cleanup so an omitted key-up never passes.
            try:
                result = await self.page.evaluate("window.result()")
            finally:
                await self.device.release()
        if redirect:
            ok = bool(
                changes
                and grade("click", [redirect[1]], result)
                and not result["drops"][:-1]
            )
        elif kind == "store":
            ok = bool(
                trace
                and trace[0]["op"] == "remember"
                and trace[0]["raw"]["arguments"] == args
            )
        else:
            ok = grade(kind, args, result)
        row = {
            "tag": tag,
            "variant": self.agent.kind,
            "task": kind,
            "instruction": text,
            "success": bool(ok and not error),
            "steps": steps,
            "error": error,
            "events": result["events"],
            "changes": changes,
        }
        if save:
            for index, frame in enumerate(frames):
                path = folder / f"{index:03d}.png"
                if not cv2.imwrite(
                    str(path),
                    cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_PNG_COMPRESSION, 1],
                ):
                    raise OSError(path)
            (folder / "run.json").write_text(
                json.dumps({**row, "steps": trace}, ensure_ascii=False), encoding="utf8"
            )
        return row


async def standard(page, feed, ex):
    rows = []
    for j, seed in enumerate(SEEDS):
        for variant in VARIANTS[j % 3 :] + VARIANTS[: j % 3]:
            trial = Trial(page, feed, ex, Agent(variant))
            for i, k in enumerate(TASKS):
                items, args, text = case(k, seed + i * 101)
                row = await trial.run(items, k, args, text, f"{k}-{seed}", not j)
                rows.append(row)
                if not row["success"]:
                    print(
                        "FAIL",
                        seed,
                        variant,
                        k,
                        row["error"],
                        [s["op"] for s in row["steps"]],
                    )
            print(seed, variant, sum(x["success"] for x in rows[-6:]), flush=True)
        (OUT / "progress.json").write_text(json.dumps(rows))
    results = {k: stats([r for r in rows if r["variant"] == k]) for k in VARIANTS}
    (ROOT / "research" / "studio_results.json").write_text(
        json.dumps({"summary": results, "trials": rows}, indent=2)
    )
    print(results)


async def horizon(page, feed, ex):
    results = []
    for kind in VARIANTS:
        trial = Trial(page, feed, ex, Agent(kind))
        history = []

        def remember_scene(i):
            a = scene(60001 + i)
            a[0]["label"] = "KL" if i in (0, 2) else "P" + str(i)
            a[0]["hue"] = [45, 0, 225, 90][i]
            return a

        for i in range(4):
            a = remember_scene(i)
            label = a[0]["label"]
            history.append(
                await trial.run(
                    a,
                    "store",
                    [label],
                    format_task("store", [label]),
                    f"store-{i}",
                    True,
                )
            )
        # Independent instructions are executed on fresh screens. The original
        # labelled object is absent when the final instruction is presented.
        for i in range(42):
            k = TASKS[i % 6]
            items, args, text = case(k, 77200 + i)
            history.append(await trial.run(items, k, args, text, f"interlude-{i}"))
        a = scene(39170)
        for j, v in enumerate(a):
            v["hue"] = j * 45
        assert all(v["label"] != "KL" for v in a)
        row = await trial.run(
            a,
            "recall",
            [a[5]["label"]],
            format_task("recall", ["KL"]),
            "recall-final",
            True,
        )
        history.append(row)
        report = {
            "kind": kind,
            "stats": stats(history),
            "intervening_steps": sum(len(v["steps"]) for v in history[3:-1]),
            "recall": row["success"],
            "trials": history,
        }
        results.append(report)
        print(
            kind,
            report["intervening_steps"],
            row["success"],
            report["stats"],
            flush=True,
        )
    (ROOT / "research" / "studio_long.json").write_text(json.dumps(results, indent=2))


async def main(mode="standard"):
    torch.set_num_threads(1)
    LIVE.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=1) as ex:
        async with board() as (page, feed):
            # Warm backend and thread-local inference before timing.
            await Trial(page, feed, ex, Agent("hybrid")).run(*warmup(), "warmup")
            await (standard if mode == "standard" else horizon)(page, feed, ex)


def warmup():
    items, args, text = case("click", 313)
    return items, "click", args, text


if __name__ == "__main__":
    import sys

    asyncio.run(main(*sys.argv[1:]))
