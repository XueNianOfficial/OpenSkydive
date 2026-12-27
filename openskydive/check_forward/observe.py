"""Observe actual CPU calls and the serial CDP acquisition path. No extra forwards."""

import asyncio
from base64 import b64decode
from contextlib import ExitStack, contextmanager
from copy import copy

import torch

from ..online.affinity import Schedule
from ..online.placement import Placement
from ..paired.record import BrowserLatest
from ..stripe_study.workers import Cycles
from ..studio.capture import decode
from . import require


class Captures:
    """The original Latest loop owns the frame number and both frame endpoints."""

    def __init__(self, cdp, journal, now):
        self.cdp, self.j, self.now = cdp, journal, now
        self.rows = []
        self.source = BrowserLatest(self.acquire, journal)

    async def acquire(self):
        row = {"seq": len(self.rows) + 1, "start": self.now()}
        self.rows.append(row)
        try:
            data = await self.cdp.send(
                "Page.captureScreenshot",
                {"format": "jpeg", "quality": 92, "optimizeForSpeed": True},
            )
            row.update(cdp_end=self.now(), data=data["data"])
            rgb = await asyncio.to_thread(self.decode, row)
            row["returned"] = self.now()
            return rgb
        except BaseException as exc:
            row.update(error=type(exc).__name__, aborted=self.now())
            raise

    def decode(self, row):
        row["decode_start"] = self.now()
        rgb = decode(row["data"])
        row["decode_end"] = self.now()
        return rgb

    def save(self, store):
        captures = []
        for source in self.rows:
            row = source.copy()
            if "data" in row:
                row["jpeg"] = store.keep(
                    "jpeg", b64decode(row.pop("data"), validate=True)
                )
            seq = row["seq"]
            if seq <= len(self.j.frames):
                f = self.j.frames[seq - 1]
                require(f.seq == seq, "different frame order")
                row.update(
                    rgb=store.keep("rgb", f.rgb.tobytes()),
                    frame_start=self.j.at(f.start),
                    frame_end=self.j.at(f.end),
                    start_ns=round(f.start * 1_000_000_000),
                    end_ns=round(f.end * 1_000_000_000),
                )
            captures.append(row)
        return captures


class Hooks:
    """Retain untouched raw outputs until the session drains. No image I/O during T0."""

    def __init__(self, models, ledger, journal):
        self.models, self.now = models, ledger.now
        self.frames = journal.frames
        self.inference = None
        self.entered = None
        self.placement = Placement()
        self.schedule = Schedule(self.placement, "H")
        self.cycles = Cycles()
        self.settings = {
            "affinity": self.schedule.manifest(),
            "placement": self.placement.manifest(),
        }
        self.records = {
            key: [] for key in ("reader", "effect", "receipt", "delta", "gate")
        }

    def reader(self, x):
        traces = []
        require(self.inference is not None, "unbound reader")
        row = {
            "worker": self.now(),
            "affinity": traces,
            "seq": self.inference,
            "see_start": self.entered,
        }
        self.records["reader"].append(row)

        def forward(value):
            processor = self.placement.current()
            row["start"] = self.now()
            grid = self.models.vision.reader(value)
            row["end"] = self.now()
            row.update(self.placement.endpoints(processor))
            row["tensor"] = grid
            return grid

        initial = self.cycles()
        try:
            grid = self.schedule.call(forward, x, self.now, traces)
        finally:
            row.update(cycles=self.cycles() - initial, returned=self.now())
        require(
            row["before_class"] == row["after_class"] == 1 and row["cycles"] > 0,
            "wrong Reader class or no cycles",
        )
        return grid

    def capture(self, name, model, stack):
        records = self.records[name]

        def start(module, args):
            row = {"start": self.now()}
            records.append(row)
            if name == "receipt":
                row["tensor"] = args[0]
            elif name == "effect":
                row.update(goal=int(args[2][0]), kind=int(args[3][0]))
            elif name == "delta":
                row["input"] = args[0][0, 0].tolist()
            else:
                row["input"] = args[0].tolist()

        def finish(module, args, output):
            row = records[-1]
            row["end"] = self.now()
            if name == "delta":
                output = output[0][0, 0]
            elif name == "effect":
                output = output[0]
            row["logits"] = output.tolist()

        def features(module, args):
            records[-1]["features"] = args[0][0].tolist()

        stack.enter_context(model.register_forward_pre_hook(start))
        stack.enter_context(model.register_forward_hook(finish))
        if name == "effect":
            stack.enter_context(model.net[0].register_forward_pre_hook(features))

    @contextmanager
    def installed(self):
        vision = copy(self.models.vision)
        vision.reader = self.reader
        original = vision.see

        def see(rgb):
            entered = self.now()
            require(self.inference is None, "parallel reader")
            self.inference = next(f.seq for f in reversed(self.frames) if f.rgb is rgb)
            self.entered = entered
            try:
                return original(rgb)
            finally:
                self.inference = None
                self.entered = None

        vision.see = see
        with ExitStack() as stack:
            self.capture("effect", vision.effect, stack)
            self.capture("receipt", vision.receipt, stack)
            for name in ("delta", "gate"):
                self.capture(name, self.models.nets[name], stack)
            yield vision

    def save(self, store):
        result = {}
        for name, records in self.records.items():
            result[name] = []
            for source in records:
                row = source.copy()
                if "tensor" in row:
                    tensor = row.pop("tensor")
                    kind = "grid" if name == "reader" else "gray"
                    shape = (1, 30, 18, 30) if name == "reader" else (1, 2, 144, 240)
                    dtype = torch.float32 if name == "reader" else torch.uint8
                    require(
                        tensor.device.type == "cpu"
                        and tensor.dtype == dtype
                        and tuple(tensor.shape) == shape,
                        "unexpected raw model output",
                    )
                    row[kind] = store.keep(
                        kind, tensor.detach().numpy().tobytes(order="C")
                    )
                result[name].append(row)
        return result


def drawings(desk, store):
    result = []
    for source in desk.draws:
        row = source.copy()
        if "data" in row:
            prefix, data = row.pop("data").split(",", 1)
            require(prefix == "data:image/png;base64", "unexpected page content")
            row["png"] = store.keep("png", b64decode(data, validate=True))
        result.append(row)
    return result
