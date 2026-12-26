"""Replay identical observation histories, then score isolated real browser clicks per arm."""

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from ..relay import APPS
from ..relay import OUT as RELAY
from ..relay.environment import desktop
from ..relay.model import View
from ..studio.capture import browser_feed
from . import COMMANDS, OUT, WAIT, Session, load_reader, observe
from .evaluate import ARMS, cases, models
from .train import digest, targets


def elapsed(start):
    return round(1000 * (perf_counter() - start), 4)


async def execute(desk, grab, reader, proposal, *, initial_view=None):
    """No expected goal or simulator hit map is available to this adapter."""
    if proposal == WAIT:
        return []
    steps = []
    for step in range(2):
        start = perf_counter()
        # Only valid for a synchronous decision on an unchanged scene.
        # A page turn always requires a newly captured observation.
        if step == 0 and initial_view is not None:
            view = initial_view
        else:
            view = View(*observe(reader, await grab()))
        try:
            op, xy = view.locate(APPS[proposal])
        except LookupError:
            steps.append({"op": "unresolved"})
            break
        await desk.dispatch(op, xy, lambda: True, None)
        steps.append({"op": op, "xy": xy, "ms": elapsed(start)})
        if op == "open":
            break
    return steps


async def episode(desk, grab, reader, nets, windows, commands, labels, seed, path):
    await desk.reset(seed, flipped=bool(seed % 2))
    streams = {
        k: Session(net, readonly_idle=k == "hybrid_readonly") for k, net in nets.items()
    }
    rows = []
    path.mkdir(parents=True, exist_ok=True)
    for i, (window, cmd, label) in enumerate(
        zip(windows, commands, labels, strict=True)
    ):
        # Fixture drives exogenous changes. Policies see only CDP screenshots and user events.
        desk.scene = replace(desk.scene, window=APPS[window], page=i % 2, tick=i)
        await desk.draw()
        start = perf_counter()
        rgb = await grab()
        capture_ms = elapsed(start)
        start = perf_counter()
        scores, _ = observe(reader, rgb)
        reader_ms = elapsed(start)
        message = COMMANDS[cmd]
        decisions = {}
        for kind, stream in streams.items():
            start = perf_counter()
            logits = stream.advance(scores, message)
            chosen = logits.argmax().item()
            duration = elapsed(start)
            decisions[kind] = {
                "proposal": chosen,
                "ms": duration,
                "logits": [round(v, 5) for v in logits.tolist()],
            }
        rows.append(
            {
                "frame": i,
                "message": message,
                "expected": int(label),
                "capture_ms": capture_ms,
                "reader_ms": reader_ms,
                "decisions": decisions,
            }
        )
        if not cv2.imwrite(str(path / f"{i}.jpg"), rgb[:, :, ::-1]):
            raise OSError("could not write replay frame")
    # Fork the final scene so no policy can influence another policy's observations.
    scene = desk.scene
    results = {}
    for kind in nets:
        await desk.reset(seed, flipped=scene.flipped)
        desk.scene = scene
        await desk.draw()
        proposed = rows[-1]["decisions"][kind]["proposal"]
        steps = await execute(desk, grab, reader, proposed)
        window = APPS[int(labels[-1])]
        success = (
            desk.opens == [window]
            and desk.scene.window == window
            and all(e["outcome"] == "applied" for e in desk.log)
        )
        results[kind] = {
            "steps": steps,
            "events": desk.log,
            "success": success,
            "clean_pause": all(
                r["decisions"][kind]["proposal"] == WAIT for r in rows[4:-2]
            ),
            "trajectory": all(
                r["decisions"][kind]["proposal"] == r["expected"] for r in rows[2:]
            ),
        }
    return {"layout": seed, "frames": rows, "results": results}


def summarize(rows):
    def quantiles(data):
        return [round(x, 4) for x in np.percentile(data, [50, 95]).tolist()]

    frames = [f for row in rows for f in row["frames"]]
    summary = {
        "tasks": len(rows),
        "frames": len(frames),
        "capture_ms": quantiles([f["capture_ms"] for f in frames]),
        "reader_ms": quantiles([f["reader_ms"] for f in frames]),
        "policies": {},
    }
    for k in rows[0]["results"]:
        report = {
            key: sum(row["results"][k][key] for row in rows)
            for key in ("success", "clean_pause", "trajectory")
        }
        report["decision_ms"] = quantiles([f["decisions"][k]["ms"] for f in frames])
        summary["policies"][k] = report
    return summary


async def run(reader_path, count, gap):
    if not 0 <= gap <= 246 or count < 1:
        raise ValueError("invalid episode length or count")
    torch.set_num_threads(1)
    meta, nets = models()
    if digest(reader_path) != meta["reader"]:
        raise ValueError("unexpected reader")
    reader = load_reader(reader_path)
    w, c = cases(30501, gap, count)
    y = targets(w, c)
    folder = OUT / "live"
    rows = []
    async with desktop() as (desk, cdp):
        grab = browser_feed(cdp).acquire
        for i in range(len(w)):
            row = await episode(
                desk,
                grab,
                reader,
                nets,
                w[i],
                c[i],
                y[i],
                102000 + i // 3,
                folder / str(i),
            )
            row["arm"] = ARMS[i % 3]
            rows.append(row)
            print(
                i,
                row["arm"],
                [k for k, v in row["results"].items() if v["success"]],
                flush=True,
            )
    report = {"seed": 30501, "gap": gap, "summary": summarize(rows), "trials": rows}
    (OUT / "browser.json").write_text(
        json.dumps(report, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print(report["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, default=RELAY / "observer.pt")
    parser.add_argument("--triples", type=int, default=6)
    parser.add_argument("--gap", type=int, default=32)
    args = parser.parse_args()
    asyncio.run(run(args.reader, args.triples, args.gap))
