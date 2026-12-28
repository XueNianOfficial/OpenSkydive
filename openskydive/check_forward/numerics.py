"""Local, post-seal verification. Offline calls never count as online throughput."""

from base64 import b64encode
from collections import Counter
from copy import copy
from functools import lru_cache
from math import exp
from struct import pack

import cv2
import numpy as np
import torch

from ..recall import COMMANDS, Session
from ..recall.verified import ONLINE_PUBLICATION, Rejected, Ticket, _validate
from ..relay.desk import Scene, render
from ..relay.model import RESULTS, read_grid, shrink
from ..relay.receipt import gray
from ..studio.capture import decode
from . import require
from .policy import argmax
from .store import blob, sha, verify_files
from .truth import buttons
from .visible import snapshot


def difference(previous, current):
    """Independent gate: subsampling, inclusive amplitude, exclusive count and full recheck."""
    sparse = np.abs(previous[::4, ::4].astype(np.int16) - current[::4, ::4])
    mean = float(sparse.sum()) / sparse.size
    if mean >= 0.20 or np.count_nonzero(sparse >= 12) > 4:
        return True, mean
    if not np.array_equal(previous, current):
        full = np.abs(previous.astype(np.int16) - current)
        if np.count_nonzero(full >= 12) > 4:
            return True, float(full.sum()) / full.size
    return False, mean


def compare(expected, actual, *, logits=False):
    left = np.asarray(expected, dtype=np.float64)
    right = np.asarray(actual, dtype=np.float64)
    require(left.shape == right.shape and left.size, "wrong vector shape")
    error = np.abs(left - right)
    limit = 1e-4 if logits else 1e-5 + 1e-5 * np.abs(left)
    require(
        np.all(np.isfinite(error))
        and np.all(error <= limit)
        and (logits or np.array_equal(left >= 0.5, right >= 0.5)),
        "different threshold or numerical tolerance exceeded",
    )
    return float(error.max())


def same(expected, actual):
    require(
        len(expected) == len(actual)
        and pack(f"<{len(expected)}f", *expected) == pack(f"<{len(actual)}f", *actual)
        and expected == actual,
        "different original FP32 result",
    )


def normalized(x, axis):
    z = np.exp(x - x.max(axis, keepdims=True))
    return z / z.sum(axis, keepdims=True)


def features(before, after, target, kind):
    take = (target, target + 13, 25, 26, 27, 28)
    return [p[k] for p in (before, after) for k in take] + [
        float(kind == index) for index in range(3)
    ]


def validate_consumers(tl, vision):
    """Re-check the original contract at the recorded clocks, without shutdown evidence."""
    journal = tl.j
    captures = [
        {"seq": f["seq"], "start": f["frame_start"], "end": f["frame_end"]}
        for f in vision.frames.values()
    ]
    for tx in tl.j["transactions"]:
        d = tx["delivery"]
        if d is None:
            continue
        k = tx["ordinal"]
        ticket = Ticket(journal["run"], tx["version"], k, tx["goal"])
        row = tl.by_version[tx["version"]]
        i, t = row["request"], row["times"]
        events = [e for e in tl.group(i, "validation") if e["action"] == k]
        admissions = tl.guards(i, "delivery", action=k)
        require(len(admissions) <= 1, "duplicate consumption")
        if not events:
            require(
                d["result"] == "obsolete"
                and "gate_logits" not in d
                and (
                    (admissions and admissions[0]["permission"]["reasons"])
                    or t["invalidated"] <= tl.clock(d["start"])
                ),
                "unexplained missing validation",
            )
            continue
        require(
            admissions and not admissions[0]["permission"]["reasons"],
            "candidate bypass",
        )
        prior = None
        for idx, event in enumerate(events):
            visible = snapshot(journal, captures, tx, event)
            try:
                scores, proof, lifecycle = _validate(
                    visible,
                    ticket,
                    event["journal_at"],
                    ONLINE_PUBLICATION,
                )
            except Rejected as exc:
                require(
                    idx == len(events) - 1
                    and str(exc) == d["result"]
                    and (idx == 1 or "gate_logits" not in d),
                    "different rejected evidence",
                )
                break
            if prior is not None:
                require(
                    torch.equal(scores, prior[0]) and (proof, lifecycle) == prior[1:],
                    "receipt publication proof changed between checks",
                )
            prior = (scores, proof, lifecycle)
            final = journal["actions"][k]["checks"][-1]
            observation = vision.observations[final["seq"]]
            same(vision.observations[observation["source"]]["scores"], scores.tolist())
        else:
            if d["result"] == "obsolete":
                require(
                    "candidate_logits" in d
                    and (
                        t["invalidated"] <= tl.clock(d["end"])
                        or tl.group(i, "discard_candidate")
                    ),
                    "unexplained candidate discard",
                )
            elif d["result"] == "visual_gate":
                require(
                    len(events) == 1 and argmax(d["gate_logits"], 2) == 0,
                    "wrong rejected gate",
                )
            else:
                require(
                    len(events) == 2 and d["result"] == "committed",
                    "unexpected consumer outcome",
                )


class Local:
    def __init__(self, folder, tl, vision, policy, evidence, models):
        self.tl, self.vision, self.policy = tl, vision, policy
        self.evidence, self.models = evidence, models
        self.counts, self.errors = Counter(), Counter()
        self.folder = folder
        self.used = {kind: set() for kind in evidence["inventory"]}
        self.draw_changes, self.changed = set(), set()
        self.draw_rgb = []
        self.rgb = lru_cache(maxsize=6)(self._rgb)

    def get(self, kind, key):
        self.used[kind].add(key)
        return blob(self.folder, kind, key)

    def _rgb(self, seq):
        frame = self.vision.frames[seq]
        jpeg = self.get("jpeg", frame["jpeg"])
        require(
            jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9"), "invalid JPEG"
        )
        rgb = decode(b64encode(jpeg).decode("ascii"))
        require(
            rgb.shape == (576, 960, 3)
            and rgb.dtype == np.uint8
            and rgb.tobytes() == self.get("rgb", frame["rgb"]),
            "different original RGB",
        )
        return rgb

    def images(self):
        last = None
        for d in self.evidence["draws"]:
            png = self.get("png", d["png"])
            pixels = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
            expected, hit, _ = render(Scene(**d["scene"]))
            require(
                pixels is not None
                and np.array_equal(pixels[:, :, ::-1], expected)
                and {k: list(v) for k, v in hit.items()} == buttons(d["scene"]),
                "different scene pixels or hit regions",
            )
            if last is not None and not np.array_equal(last, pixels):
                self.draw_changes.add(d["id"])
            self.draw_rgb.append(sha(pixels[:, :, ::-1].tobytes(order="C")))
            last = pixels
            self.counts["paints"] += 1
        entries = {e["entry_seq"]: e["cache"] for e in self.tl.data["entries"]}
        last = None
        for seq in self.vision.frames:
            rgb = self.rgb(seq)
            if last is not None and not np.array_equal(last, rgb):
                self.changed.add(seq)
            last = rgb
            cache = entries.get(seq)
            if cache and cache["changed"] is not None:
                require(
                    difference(self.rgb(cache["source"]), rgb)
                    == (cache["changed"], cache["delta_l1"]),
                    "different pixel gate",
                )
                self.counts["gates"] += 1
            self.counts["captures"] += 1

    def error(self, key, expected, result, *, logits=False):
        self.errors[key] = max(
            self.errors[key], compare(expected, result, logits=logits)
        )

    def reader(self):
        reads = self.policy.models["reader"]
        real = [o for o in self.vision.observations.values() if o["reason"] == "normal"]
        for record, o in zip(reads, real, strict=True):
            raw = self.get("grid", record["grid"])
            x = torch.from_numpy(shrink(self.rgb(o["seq"])))[None]
            grid = self.models.vision.reader(x)
            require(
                grid.shape == (1, 30, 18, 30)
                and grid.dtype == torch.float32
                and grid.numpy().tobytes(order="C") == raw,
                "different original grid",
            )
            scores, cells = read_grid(grid)
            same(o["scores"], scores[0].tolist())
            require(o["cells"] == cells[0].tolist(), "changed original pooling")
            logits = np.frombuffer(raw, "<f4").reshape(30, 540).astype(np.float64)
            probabilities = normalized(logits, 0)[1:]
            self.error("pooled", o["scores"], probabilities.max(1))
            require(
                o["cells"] == probabilities.argmax(1).tolist(), "changed FP64 cells"
            )
            self.counts["reader"] += 1

    def effects(self):
        net = self.models.vision.effect
        layers = [
            (
                m.weight.numpy(force=True).astype(np.float64),
                m.bias.numpy(force=True).astype(np.float64),
            )
            for m in net.net[::2]
        ]
        for check in self.policy.checks:
            idx = check["effect"]
            record = self.policy.models["effect"][idx]
            before, after = (
                self.policy.source(check[k])["scores"] for k in ("before", "after")
            )
            target, kind = record["goal"], record["kind"]
            vector = features(before, after, target, kind)
            same(record["features"], vector)
            original = net(
                torch.tensor([before]),
                torch.tensor([after]),
                torch.tensor([target]),
                torch.tensor([kind]),
            )[0]
            effect = self.tl.j["effects"][idx]
            same(record["logits"], original.tolist())
            same(effect["raw"], original.softmax(0).tolist())
            x = np.array(vector, dtype=np.float64)
            for i, (weight, bias) in enumerate(layers):
                x = weight @ x + bias
                if i != 2:
                    x = x / (1 + np.exp(-x))
            self.error("effect_logits", record["logits"], x, logits=True)
            self.error("effect_probability", effect["raw"], normalized(x, 0))
            require(RESULTS[int(x.argmax())] == effect["verdict"], "changed Effect")
            self.counts["effect"] += 1
            if check["receipt"] is not None:
                self.receipt(check)

    def receipt(self, check):
        idx = check["receipt"]
        record = self.policy.models["receipt"][idx]
        pixels = np.stack([gray(self.rgb(check[k])) for k in ("before", "after")])
        require(
            pixels.tobytes() == self.get("gray", record["gray"]),
            "different compared pixels",
        )
        logits = self.models.vision.receipt(torch.from_numpy(pixels[None]))
        same(record["logits"], logits.tolist())
        mismatch = self.tl.j["receipts"][idx]["mismatch"]
        same([mismatch], logits.sigmoid().tolist())
        self.error("mismatch", mismatch, 1 / (1 + exp(-float(logits[0]))))
        require(
            check["verdict"]
            == (
                ("retry" if mismatch >= 0.5 else "accept")
                if check["recorded"]
                else None
            ),
            "changed mismatch override",
        )
        self.counts["receipt"] += 1

    def memory(self):
        session = Session(self.models.nets["delta"], readonly_idle=True)
        for step in self.policy.steps:
            staged = copy(session)
            scores = torch.tensor(self.policy.source(step["seq"])["scores"])
            result = staged.advance(scores, COMMANDS[step["event"]])
            same(step["logits"], result.tolist())
            require(
                result.argmax().item() == step["proposal"], "changed Delta proposal"
            )
            if step["advance"]:
                session = staged
            self.counts["delta"] += 1
        for gate in self.policy.models["gate"]:
            out = self.models.nets["gate"](torch.tensor(gate["input"]))
            same(gate["logits"], out.tolist())
            self.counts["gate"] += 1
        validate_consumers(self.tl, self.vision)

    @torch.inference_mode()
    def verify(self):
        verify_files(self.folder, self.evidence["inventory"])
        self.images()
        self.reader()
        self.effects()
        self.memory()
        self.rgb.cache_clear()
        require(
            all(
                set(index) == self.used[kind]
                for kind, index in self.evidence["inventory"].items()
            )
            and not torch.cuda.is_initialized(),
            "orphan blobs or device initialization",
        )
        return {
            "counts": dict(self.counts),
            "errors": dict(self.errors),
            "draw_changes": sorted(self.draw_changes),
            "draw_rgb": self.draw_rgb,
            "changed": sorted(self.changed),
        }
