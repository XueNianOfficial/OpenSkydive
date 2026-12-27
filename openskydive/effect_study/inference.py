"""CPU-only inference on frozen RGB. No page, action callback or latency clock."""

from hashlib import sha256

import torch

from ..paired.evidence import digest, require
from ..relay import BUTTONS
from ..relay.model import KINDS, RESULTS, Effect, Reader, read_grid, shrink
from ..stripe_study import downstream
from ..stripe_study.run import cpu_only, grid_bytes
from . import inputs


def models():
    cpu_only()
    require(digest(inputs.CHECKPOINT) == inputs.WEIGHT, "unexpected observer")
    ckpt = torch.load(inputs.CHECKPOINT, map_location="cpu", weights_only=True)
    reader = Reader()
    reader.load_state_dict(ckpt["reader"])
    reader.to("cpu", memory_format=torch.channels_last).eval()
    judge = Effect()
    judge.load_state_dict(ckpt["effect"])
    judge.eval()
    require(
        all(
            p.dtype == torch.float32 and p.device.type == "cpu"
            for m in (reader, judge)
            for p in m.parameters()
        ),
        "model is not on FP32 CPU",
    )
    return reader, judge


@torch.inference_mode()
def predict(reader, rgb):
    x = torch.from_numpy(shrink(rgb)).unsqueeze(0)
    logits = reader(x)
    raw = grid_bytes(logits)
    scores, cells = read_grid(logits)
    return {
        "grid": sha256(raw).hexdigest(),
        "scores": scores[0].tolist(),
        "cells": cells[0].tolist(),
    }, raw


@torch.inference_mode()
def decision(judge, views, a, role, before, after):
    goal, kind = a["goal"], a["kind"]
    left, right = views[before["rgb"]], views[after["rgb"]]
    features = []

    def record(module, args):
        (x,) = args
        require(
            x.dtype == torch.float32 and x.device.type == "cpu" and x.shape == (1, 15),
            "unexpected affine layer input",
        )
        features.append(x[0].tolist())

    with judge.net[0].register_forward_pre_hook(record):
        logits = judge(
            left.scores[None],
            right.scores[None],
            torch.tensor([BUTTONS.index(goal)]),
            torch.tensor([KINDS.index(kind)]),
        )[0]
    require(
        len(features) == 1
        and logits.dtype == torch.float32
        and logits.device.type == "cpu"
        and logits.shape == (3,)
        and torch.isfinite(logits).all().item(),
        "invalid Effect logits",
    )
    return {
        "pair": role,
        "seq": [before["seq"], after["seq"]],
        "features": features[0],
        "logits": logits.tolist(),
        "probabilities": logits.softmax(0).tolist(),
        "verdict": RESULTS[int(logits.argmax())],
        "locate": downstream.locate(left, goal),
    }


def outputs(reader, judge, rows, on_call=None):
    """Yield each result immediately; the writer can preserve a partial run."""
    views = {}
    for key, names in inputs.gallery(rows).items():
        record, grid = predict(reader, inputs.pixels(names[0], key))
        views[key] = downstream.view(record)
        yield {"rgb": key, **record}, grid
    for a in rows:
        calls = []
        for case in inputs.cases(a):
            call = decision(judge, views, a, *case)
            if on_call is not None:
                on_call(inputs.identity(a), call)
            calls.append(call)
        yield {"identity": inputs.identity(a), "calls": calls}, None
