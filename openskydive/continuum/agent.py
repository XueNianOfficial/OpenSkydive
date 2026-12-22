"""One GPU visual frontend, immutable weights and isolated task-local recurrent state."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..grounding.net import ROLES, Grounder, assign_stations
from ..motor import ACTIONS
from ..motor import OUT as MOTOR
from ..motor.agent import POINTERS, WRITERS
from ..motor.objects import (
    ALPHABET,
    ObjectNet,
    decode,
    document_boxes,
    mail_boxes,
    pad_slot,
    stock_boxes,
)
from ..pilot.vision import Unreadable
from . import OUT, VARIANTS
from .policy import Policy, address
from .vision import NAMES, Retina


@dataclass
class Record:
    step: int
    key: torch.Tensor
    value: torch.Tensor
    center: tuple
    evidence: torch.Tensor | None = None


class Memory:
    def __init__(self, capacity=24):
        self.entries = []
        self.capacity = capacity

    def add(self, record):
        self.entries.append(record)
        if len(self.entries) > self.capacity:
            self.entries.pop(0)

    def read(self, q, step):
        if not self.entries:
            return None, []
        keys = torch.stack([r.key for r in self.entries])
        score = address(q, keys, torch.tensor([step - r.step for r in self.entries]))
        return self.entries[int(score.argmax())], score.tolist()


class Engine:
    """The captured frontend is serialized. Copy its outputs before another replay."""

    @torch.inference_mode()
    def __init__(self):
        torch.set_num_threads(1)
        self.models = {kind: Policy.load(kind) for kind in VARIANTS}
        self.reader = ObjectNet()
        self.reader.load_state_dict(
            torch.load(MOTOR / "joint.pt", map_location="cpu", weights_only=True)[
                "objects"
            ]
        )
        self.reader.eval()
        self.pointer = Grounder.load()
        self.eye = (
            Retina(torch.load(OUT / "queries.pt", weights_only=True)).cuda().eval()
        )
        self.buffer = torch.zeros(1, 900, 1440, 3, dtype=torch.uint8, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.eye(self.buffer)
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = self.eye(self.buffer)
        self.graphs = {}
        for w, h in ((1440, 116), (856, 632), (808, 676), (796, 672), (640, 460)):
            buf = torch.zeros(1, h, w, 3, dtype=torch.uint8, device="cuda")
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.pointer(buf)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                maps = self.pointer(buf)
            self.graphs[(w, h)] = (buf, graph, maps)

    def point_maps(self, crop, panel):
        h, w = crop.shape[:2]
        ph = 116 if panel == "dock" else h + (-h % 4)
        pw = w + (-w % 4)
        buf, graph, maps = self.graphs[pw, ph]
        data = torch.full((ph, pw, 3), 245, dtype=torch.uint8)
        data[:h, :w].copy_(torch.from_numpy(crop))
        buf[0].copy_(data)
        graph.replay()
        return maps[0]

    def see(self, frame):
        if frame.shape != (900, 1440, 3) or frame.dtype != np.uint8:
            raise ValueError("Expected 1440x900 RGB8")
        self.buffer[0].copy_(torch.from_numpy(frame))
        self.graph.replay()
        return [v[0].cpu() for v in self.outputs]


def patch(frame, x, y, w, h):
    if min(x, y) < 0 or x + w > frame.shape[1] or y + h > frame.shape[0]:
        raise Unreadable(f"off-screen region {(x, y, w, h)}")
    return frame[y : y + h, x : x + w]


class Agent:
    def __init__(self, engine, kind="hybrid", capacity=24):
        self.engine = engine
        self.model = engine.models[kind]
        self.state = None
        self.previous = len(ACTIONS)
        self.memory = Memory(capacity)
        self.trace = []

    def register(self, panel):
        x, y = self.xy[panel]
        if self.p[panel] < 0.5:
            raise Unreadable(f"lost {panel} at {x},{y}")
        return x - 34, y - 27

    def evidence(self, frame, write, qty):
        if write == 1:
            x, y = self.register("mail")
            boxes, start = mail_boxes(patch(frame, x, y, 470, 665)), 0
        elif write == 2:
            x, y = self.register("stock")
            boxes, start = stock_boxes(patch(frame, x + 420, y + 260, 390, 235)), 6
        else:
            x, y = self.xy["ticket"]
            boxes, start = document_boxes(patch(frame, x - 7, y + 125, 160, 115)), 4
        net = self.engine.reader
        enc = net.read(
            [torch.from_numpy(b[..., 0])[None].float() / 255 for b in boxes], start
        )
        raw = {"fields": [e[0].tolist() for e in enc], "field_start": start}
        parts = [x.softmax(-1) for x in enc]
        if write == 2:
            values, rows, amount = net.inventory(*parts, qty[None])
            raw.update(rows=rows[0].tolist(), amount=amount[0].tolist())
        else:
            values = pad_slot(torch.cat(parts, 1))
        return values[0], raw

    def crop(self, frame, panel):
        if panel == "dock":
            x, y = 0, self.xy["dock"][1] - 54
            w, h = 1440, min(115, 900 - y)
        elif panel == "modal":
            key = max(("ticket", "review"), key=self.p.get)
            u, v = self.xy[key]
            x, y = u - 107, v - (85 if key == "ticket" else 164)
            w, h = 640, 460
        else:
            x, y = self.register(panel)
            w, h = {"stock": (855, 630), "files": (806, 675), "desk": (795, 672)}[panel]
        return x, y, patch(frame, x, y, w, h)

    def click(self, frame, name, value, source):
        panel, role = POINTERS[name]
        x, y, crop = self.crop(frame, panel)
        h, w = crop.shape[:2]
        maps = self.engine.point_maps(crop, panel)
        fused = []
        if role == "site":
            first = ROLES.index("site0")
            scores = maps[first : first + 4].clone()
            # Station selection hides some labels. Merge only within this task
            # in panel-relative coordinates, never re-use an old click.
            for r in self.memory.entries:
                if r.evidence is not None:
                    scores = torch.maximum(scores, r.evidence)
                    fused.append(r.step)
            if source is not None:
                source.evidence = scores
            maps[first : first + 4] = assign_stations(scores)
            role += str(int(value[4, :4].argmax()))
        plane = maps[ROLES.index(role)]
        if role == "lot":
            line = plane.amax(1)
            peaks = F.max_pool1d(line[None, None], 15, 1, 7).flatten()
            centers = (
                line.masked_fill(line != peaks, -torch.inf)
                .topk(4)
                .indices.sort()
                .values
            )
            row = centers[int(value[0, :4].argmax())]
            plane = plane.masked_fill(
                (torch.arange(len(line), device=line.device) - row).abs()[:, None] > 6,
                -torch.inf,
            )
        score, index = plane.flatten().max(0)
        r, c = divmod(int(index), plane.shape[1])
        u, v = c * 4 + 2, r * 4 + 2
        if float(score) < 7 or u >= w or v >= h:
            raise Unreadable(f"unreliable {role} ({float(score)})")
        return ["click", [x + u, y + v]], {
            "role": role,
            "peak_logit": float(score),
            "cell": [c, r],
            "region": [x, y, w, h],
            "fused": fused,
        }

    @torch.inference_mode()
    def act(self, frame):
        start = perf_counter()
        tokens, centers, salience = self.engine.see(frame)
        self.xy = dict(zip(NAMES, centers.tolist()))
        self.p = dict(zip(NAMES, salience.tolist()))
        seen = perf_counter()
        logits, writes, q, k, attn, state = self.model(
            tokens[None, None], torch.tensor([[self.previous]]), self.state
        )
        index = int(logits.argmax())
        name = ACTIONS[index]
        write = int(writes.argmax())
        core = perf_counter()
        step = len(self.trace)
        item, scores = self.memory.read(q[0, 0], step)
        value = item.value if item else torch.zeros(7, 19)
        raw = {
            "action": logits.flatten().tolist(),
            "write": writes.flatten().tolist(),
            "attention": attn.flatten().tolist(),
            "candidates": [r.step for r in self.memory.entries],
            "read": scores,
            "selected": item.step if item else None,
        }
        if write:
            value, raw["object"] = self.evidence(frame, write, value[6])
            anchor = ("mail", "stock", "ticket")[write - 1]
            record = Record(
                step, k[0, 0].clone(), value.clone(), tuple(self.xy[anchor])
            )
        memory = perf_counter()
        if name in POINTERS:
            action, raw["point"] = self.click(frame, name, value, item)
        elif name in WRITERS:
            head = self.engine.reader.writers[WRITERS.index(name)]
            chars = head(value.flatten()).reshape(11, len(ALPHABET))
            action = ["type_text", decode(chars.argmax(-1).tolist())]
            raw["characters"] = chars.tolist()
        elif name.startswith("wait."):
            action = ["wait", int(name.split(".")[1])]
        elif name.startswith("key."):
            action = ["key", name.split(".")[1]]
        elif name == "stop":
            action = ["stop"]
        else:
            raise ValueError(name)
        if write:
            self.memory.add(record)
        self.state = state
        self.previous = index
        row = {
            "op": name,
            "action": action,
            "raw": raw,
            "centers": self.xy,
            "confidence": self.p,
            "records": [r.step for r in self.memory.entries],
        }
        self.trace.append(row)
        end = perf_counter()
        row["ms"] = (end - start) * 1000
        row["timing"] = {
            label: (b - a) * 1000
            for label, a, b in zip(
                ("vision", "core", "memory", "decode"),
                (start, seen, core, memory),
                (seen, core, memory, end),
            )
        }
        return action
