"""Export an independent replay using only captured frames and the agent's beliefs."""

import base64
import io
import json
from pathlib import Path

import torch
from PIL import Image

from .agent import load_models
from .evaluate import run, words
from .net import OUT, ROOT


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def main():
    torch.set_num_threads(1)
    snapshots = []

    def capture(rgb, agent):
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        snapshots.append(
            {
                "image": base64.b64encode(buf.getvalue()).decode("ascii"),
                "pos": agent.pos,
                "cargo": agent.cargo,
                "goal": agent.desired,
                "cells": [
                    [x, y, kind, *ports]
                    for (x, y), (kind, ports) in agent.cells.items()
                ],
            }
        )

    pair = read("online.json")[1]
    replay = run(pair["seed"], 1, load_models(), words(), trace=True, inspect=capture)
    assert json.loads(json.dumps(replay)) == pair
    assert len(snapshots) == len(replay["trace"]) + 1
    for snap, action in zip(snapshots, replay["trace"]):
        snap.update(action)
    report = read("results.json")
    report.update(
        live=read("live.json")["summary"], training=read("training.json"), example=pair
    )
    (ROOT / "research/pixel_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    template = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
    (ROOT / "research/pixel_replay.html").write_text(
        template.replace("/*FRAMES*/[]", json.dumps(snapshots, separators=(",", ":"))),
        encoding="utf-8",
    )
    print(len(snapshots), "snapshots, exact evaluation trace match")


if __name__ == "__main__":
    main()
