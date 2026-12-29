"""Record real model decisions in a synthetic CPU editor, without desktop I/O."""
from __future__ import annotations

import base64
from dataclasses import asdict
import hashlib
import json
import struct
from time import perf_counter_ns
import zlib

import numpy as np
import torch

from .control import load_controller
from .memory import load_memory, SEEDS
from .memory_episode import make_episode
from .memory_shared import load_shared, MIXED_SEEDS
from .scenario import HORIZON, TICK_MS, WAIT, Episode, make_prefix
from .train_memory import OUT, ROOT

DEV_SEEDS = range(32, 64)
EDITS = (2, 10)
CONTROL_SEEDS = (731229, 731230, 731231)
WRITERS = ("learned", "additive")


def example(seed, history, variant):
    if seed not in DEV_SEEDS or history not in range(4):
        raise ValueError("Replay uses only new dev examples 32 to 63")
    if variant == "mixed":
        return make_episode(seed, history, "dev")
    if variant not in ("single", "repeat"):
        raise ValueError("Unknown memory environment")
    return make_prefix(seed, history, "dev", repeat=variant == "repeat")


def png_bytes(chw):
    if chw.shape != (3, 48, 80) or chw.dtype != np.uint8:
        raise ValueError("Expected the original RGB raster")
    def chunk(kind, payload):
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind+payload))
    header = struct.pack(">2I5B", 80, 48, 8, 2, 0, 0, 0)
    raw = b"".join(b"\0"+row.tobytes() for row in chw.transpose(1, 2, 0))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b""))


class Archive:
    """Out-of-band recorder. These tables are never supplied to the writer or controller."""
    def __init__(self):
        self.rasters = []
        self.indices = {}
        self.outputs = []
        self.output_ids = {}

    def image(self, rgb):
        hexd = hashlib.sha256(rgb.tobytes()).digest()
        if hexd not in self.indices:
            self.indices[hexd] = len(self.rasters)
            self.rasters.append(base64.b64encode(png_bytes(rgb)).decode("ascii"))
        return self.indices[hexd]

    def output(self, actor):
        batch = actor.batch
        logits, sensors = batch.last_scores[0], batch.last_sensors[0]
        state = batch.state[0, 0].detach().cpu().numpy()
        key = tuple(x.tobytes() for x in (logits, sensors, state))
        if key not in self.output_ids:
            self.output_ids[key] = len(self.outputs)
            self.outputs.append({"scores": logits.tolist(), "sensors": sensors.tolist(),
                                 "hidden": state.tolist()})
        return self.output_ids[key]


def micros(ns):
    return round(ns/1000, 2)


class Models:
    def __init__(self, variant, pair):
        if pair not in range(3) or variant not in ("mixed", "single", "repeat"):
            raise ValueError("Unknown experiment")
        self.variant, self.pair = variant, pair
        seed = (MIXED_SEEDS if variant == "mixed" else SEEDS)[pair]
        memory_file = OUT/variant/f"{seed}.pt"
        control_file = ROOT/"artifacts"/"control"/f"locked_{CONTROL_SEEDS[pair]}"/"full.pt"
        manifest = OUT/"mixed" if variant == "mixed" else OUT
        expected = json.loads((manifest/"trained.json").read_bytes())["weights"]
        control = json.loads(control_file.with_name("train.json").read_bytes())
        digests = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (memory_file, control_file)]
        checks = [expected[memory_file.relative_to(manifest).as_posix()],
                  next(x["sha256"] for x in control["arms"] if x["variant"] == "full")]
        if digests != checks:
            raise ValueError("Replay checkpoints do not match their training manifests")
        self.reader = (load_shared if variant == "mixed" else load_memory)(memory_file)
        self.factory = load_controller(control_file, memory=self.reader, mode="neural")
        self.info = {"memory": seed, "variant": variant, "controller": CONTROL_SEEDS[pair],
                     "sha256": digests}


@torch.inference_mode()
def record_memory(p, models, method):
    if p.split != "dev" or method not in WRITERS:
        raise ValueError("Only independent development replays are available")
    writer = models.reader.new_writer(method)
    times = p.elapsed_ms
    timeline = []
    old = []
    for i, (frame, timestamp) in enumerate(zip(p.frames, times)):
        batch, now = frame[None], np.array([timestamp])
        before = perf_counter_ns()
        writer.push(batch, now)
        spent = perf_counter_ns()-before
        keep = [int(v) for v in writer.indices[0] if int(v) >= 0]
        assert all(np.array_equal(writer.images[0, j].numpy(), p.frames[k]) for j, k in enumerate(keep))
        scores = None
        if i >= 2:
            # Re-evaluate only the three visible candidates to record scores off the clock.
            candidates = [*old, i]
            slots = torch.tensor([candidates])
            pixels = torch.from_numpy(p.frames[candidates][None])
            scores = writer._rank(pixels, slots)[0].tolist()
            a, b = ((0, 1), (0, 2), (1, 2))[int(np.argmax(scores))]
            assert keep == [candidates[a], candidates[b]]
        timeline.append({"keep": keep, "scores": scores, "us": micros(spent)})
        old = keep
    before = perf_counter_ns()
    cache, elapsed, ids = writer.snapshot()
    copied = perf_counter_ns()
    # At the fork its time is now known. Convert from the already observed elapsed times.
    relative = elapsed[0] + int(p.times_ms[0])
    assert np.array_equal(relative, p.times_ms[ids[0]])
    logits = models.reader.read(cache[0], relative, p.current)
    read = perf_counter_ns()
    covered = all(any(int(i) in group for i in ids[0]) for group in p.evidence)
    return ({"stream": timeline, "logits": logits.tolist(), "covered": covered,
             "stateBytes": writer.state_bytes(), "copyUs": micros(copied-before),
             "readUs": micros(read-copied)}, logits)


def live_snapshot(env):
    effect = env.effects[-1] if env.effects and env.effects[-1][1] == env.t else None
    return {"offset": env.offset, "held": env.held, "location": env.location,
            "effect": None if effect is None else [int(effect[0]), int(effect[2])]}


class RecordingEpisode(Episode):
    """Observe the real terminal drain without reading the hidden queue into the policy."""
    def __init__(self, *args):
        super().__init__(*args)
        self.tail = []

    def _apply(self):
        super()._apply()
        if self.t >= HORIZON:
            self.tail.append((self.rgb(), live_snapshot(self)))


def record_branch(p, factory, logits, archive, request, swap, target=-1, tick=-1):
    if p.split != "dev":
        raise ValueError("No formal split in replay")
    if (target, tick) != (-1, -1) and (target == request or target not in range(4) or tick not in EDITS):
        raise ValueError("Unexpected revision")
    episode = RecordingEpisode(p, request, swap)
    assert np.array_equal(p.current, episode.rgb())
    controller = factory.from_logits(logits, request)
    boundaries = []
    pre = factory.model.register_forward_pre_hook(lambda *_: boundaries.append(perf_counter_ns()))
    post = factory.model.register_forward_hook(lambda *_: boundaries.append(perf_counter_ns()))
    frames, previous = [], WAIT
    try:
        for t in range(HORIZON):
            if t == tick:
                controller.revise(target)
                episode.revise(target)
            point = live_snapshot(episode)
            boundaries.clear()
            start = perf_counter_ns()
            rgb = episode.rgb()
            ready = perf_counter_ns()
            action = controller(rgb, t*TICK_MS, previous)
            returned = perf_counter_ns()
            assert len(boundaries) == 2
            head = (int(np.argmax(logits[controller.request]))
                    if controller.request < 2 else controller.request)
            assert np.argmax(controller.batch.last_scores[0, head]) == controller.last_proposal
            before = perf_counter_ns()
            episode.advance(action)
            advanced = perf_counter_ns()
            # All clock samples are local CPU microseconds. No wait for the simulated tick.
            parts = [ready-start, boundaries[0]-ready, boundaries[1]-boundaries[0],
                     returned-boundaries[1], advanced-before]
            point.update(image=archive.image(rgb), request=controller.request, head=head,
                         result=archive.output(controller), sent=action, proposal=controller.last_proposal,
                         guard=controller.last_guard, issued=int(controller.batch.issued.offset[0]),
                         us=[micros(x) for x in parts])
            frames.append(point)
            previous = action
        result = episode.finish()
    finally:
        pre.remove()
        post.remove()
    for rgb, point in episode.tail:
        point.update(image=archive.image(rgb), request=controller.request)
        frames.append(point)
    assert len(frames) == HORIZON+p.lag
    assert [x["sent"] for x in frames[:HORIZON]] == episode.actions
    for t, frame in enumerate(frames):
        expected = None if t < p.lag else [t-p.lag, episode.actions[t-p.lag]]
        assert frame["effect"] == expected
    return {"request": request, "swap": bool(swap), "target": target, "tick": tick,
            "frames": frames, "verdict": asdict(result)}


def choices():
    for request in range(4):
        for swap in (False, True):
            yield request, swap, -1, -1
            for target in range(4):
                if target != request:
                    for tick in EDITS:
                        yield request, swap, target, tick


def build_replay(models, cases):
    archive = Archive()
    episodes = []
    for seed, history in cases:
        p = example(seed, history, models.variant)
        record = {"seed": seed, "history": history, "lag": p.lag,
                  "swapTick": p.swap_tick, "gateTick": p.gate_tick, "truth": p.sides,
                  "evidence": p.evidence, "stamps": p.times_ms.tolist(),
                  "images": [archive.image(x) for x in p.frames], "commands": p.commands,
                  "writers": {}}
        for key in WRITERS:
            memory, logits = record_memory(p, models, key)
            memory["branches"] = [record_branch(p, models.factory, logits, archive, *c) for c in choices()]
            record["writers"][key] = memory
        episodes.append(record)
    return {"schema": 1, "models": models.info, "stepMs": TICK_MS, "horizon": HORIZON,
            "cases": episodes, "outputs": archive.outputs, "images": archive.rasters}
