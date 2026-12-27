"""Full-frame CPU calls. No event, control word, layout or visit history is visible."""

from base64 import b64decode
from binascii import Error as InvalidBase64
from contextlib import suppress

import torch

from ..paired.evidence import require
from ..relay import BUTTONS, HEIGHT, WIDTH
from ..relay.model import KINDS, RESULTS, View, read_grid, shrink
from ..stripe_study.run import grid_bytes
from ..studio.capture import decode
from . import plan


def predict(view, goal):
    try:
        kind, point = view.locate(goal)
    except LookupError:
        return None
    return [kind, list(point)]


def allowed(prediction):
    if prediction is None or prediction[0] != "open":
        return None
    x, y = prediction[1]
    if type(x) is type(y) is int and 0 <= x < WIDTH and 0 <= y < HEIGHT:
        return [x, y]
    return None


@torch.inference_mode()
def process(reader, rgb, goal, now):
    """Take all clocks on the live path, including result delivery and localization."""
    x = torch.from_numpy(shrink(rgb)).unsqueeze(0)
    prepared = now()
    grid = reader(x)
    forwarded = now()
    scores, cells = read_grid(grid)
    pooled = now()
    view = View(scores[0].cpu(), cells[0].cpu())
    ready = now()
    position = predict(view, goal)
    located = now()
    return (
        view,
        grid_bytes(grid),
        {
            "scores": view.scores.tolist(),
            "cells": view.cells.tolist(),
            "prediction": position,
        },
        [prepared, forwarded, pooled, ready, located],
    )


@torch.inference_mode()
def compare(judge, before, after, goal):
    observed = []

    def tap(module, args):
        (vector,) = args
        require(
            vector.shape == (1, 15)
            and vector.device.type == "cpu"
            and vector.dtype == torch.float32,
            "invalid Effect input",
        )
        observed.append(vector[0].tolist())

    with judge.net[0].register_forward_pre_hook(tap):
        logits = judge(
            before.scores[None],
            after.scores[None],
            torch.tensor([BUTTONS.index(goal)]),
            torch.tensor([KINDS.index("open")]),
        )[0]
    require(
        len(observed) == 1
        and logits.shape == (3,)
        and logits.device.type == "cpu"
        and logits.dtype == torch.float32
        and torch.isfinite(logits).all().item(),
        "invalid Effect output",
    )
    return {
        "features": observed[0],
        "logits": logits.tolist(),
        "probabilities": logits.softmax(0).tolist(),
        "verdict": RESULTS[int(logits.argmax())],
    }


class Observer:
    def __init__(self, reader, judge, store, now):
        self.reader, self.judge = reader, judge
        self.store, self.now = store, now

    async def acquire(self, cdp, key, role, goal):
        seq = plan.frame_seq(*key, role)
        start = self.now()
        returned = decoded = raw = rgb = None
        try:
            data = await cdp.send("Page.captureScreenshot", dict(plan.OPTIONS))
            returned = self.now()
            raw = data["data"]
            rgb = decode(raw)
            decoded = self.now()
            view, grid, values, times = process(self.reader, rgb, goal, self.now)
        except BaseException:
            self.store.event(
                "frame_failed", [*key, role], seq, start, returned, decoded, self.now()
            )
            if raw is not None:
                with suppress(InvalidBase64):
                    self.store.keep("jpeg", b64decode(raw, validate=True))
            if rgb is not None:
                self.store.keep("rgb", rgb.tobytes())
            raise
        frame = {
            "key": [*key, role],
            "seq": seq,
            "times": [start, returned, decoded, *times],
            "jpeg": self.store.keep("jpeg", b64decode(raw, validate=True)),
            "rgb": self.store.keep("rgb", rgb.tobytes()),
            "grid": self.store.keep("grid", grid),
            **values,
        }
        self.store.event("frame", frame)
        return frame, view

    def judge_open(self, key, before, after, goal):
        start = self.now()
        try:
            result = compare(self.judge, before, after, goal)
        except BaseException:
            self.store.event("effect_failed", key, start, self.now())
            raise
        returned = self.now()
        call = {
            "key": [*key, "open"],
            "seq": [plan.frame_seq(*key, tag) for tag in ("B", "V")],
            "times": [start, returned],
            **result,
        }
        self.store.event("effect", call)
        return call
