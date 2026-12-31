"""Causal T2/T3 harness for Tempo. No text, answer keys or score logic here."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import groupby
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import torch

from ..revision_memory.control import guard, load_controller, visual_features
from ..revision_memory.memory_robust import load_robust
from ..revision_memory.onset_memory import OnsetMemory
from ..revision_memory.scenario import Episode, FIRST, HORIZON, TICK_MS, WAIT
from ..revision_memory.time_worker import LABELS
from .pace import Pace, history_estimate
from .scene import BRANCHES, STREAMS, make_scene, past_images

ROOT = Path(__file__).resolve().parents[2]
VISUAL = ROOT / "artifacts/memory/robust/79501.pt"
CONTROL = ROOT / "artifacts/control/locked_731229/full.pt"
HASHES = {
    VISUAL: "b13dce37816237df320b2da6601604b49ba57a4ecfb4fcada3e1d9000d3a4418",
    CONTROL: "4022393b7daedb4579a2acf65664bf9e6e4a8d8602b328334a25667e4ebd8568",
}
WIDTH = len(BRANCHES)
TIME, UNSURE = LABELS.index("time"), LABELS.index("unsure")


@dataclass(frozen=True)
class Bank:
    scenes: tuple
    images: np.ndarray
    stamps: np.ndarray
    onsets: np.ndarray
    seen: np.ndarray
    history_ns: int
    write_ns: int


@dataclass(frozen=True)
class Group:
    policy: str
    band: int
    arm: str


class Runtime:
    def __init__(self):
        for path, expected in HASHES.items():
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Baseline changed at {path.name}")
        self.memory = OnsetMemory(load_robust(VISUAL, "full_aug"))
        self.factory = load_controller(CONTROL)

    def prepare(self, i, split="dev"):
        scenes = tuple(make_scene(i, h, c, split) for h, c in STREAMS)
        before, after = (np.stack(x) for x in zip(*(past_images(i, k, split) for k in range(3))))
        start = perf_counter_ns()
        seen = history_estimate(self.factory, before, after)
        history_ns = perf_counter_ns() - start
        start = perf_counter_ns()
        writer = self.memory.new_writer(batch=len(scenes))
        for ticks, images in zip(zip(*(p.elapsed_ms for p in scenes), strict=True),
                                 zip(*(p.frames for p in scenes), strict=True), strict=True):
            writer.push(np.stack(images), np.asarray(ticks))
        data, stamps, onsets = writer.snapshot()
        # The retrospective origin becomes available only at the fork.
        origin = np.asarray([int(p.times_ms[0]) for p in scenes])[:, None]
        stamps += origin
        onsets += origin
        write_ns = perf_counter_ns() - start
        if (not (stamps[:, 0] < stamps[:, 1]).all() or (stamps >= 0).any()
                or (onsets > stamps).any() or (onsets < origin).any()):
            raise ValueError("Invalid retained timestamps")
        for a in (data, stamps, onsets, seen):
            a.flags.writeable = False
        return Bank(scenes, data, stamps, onsets, seen, history_ns, write_ns)


class PixelMemo:
    """Offline only. Cache a deterministic fixed transform by exact public RGB bytes."""

    def __init__(self):
        self.rows = {}

    @torch.inference_mode()
    def encode(self, rgb):
        keys = [v.tobytes() for v in rgb]
        new = {key: i for i, key in enumerate(keys) if key not in self.rows}
        if new:
            encoded = visual_features(torch.from_numpy(rgb[list(new.values())]))
            self.rows.update(zip(new, encoded.unbind(), strict=True))
        return torch.stack([self.rows[key] for key in keys])

    @torch.inference_mode()
    def step(self, motor, rgb, times, previous):
        # Same state transition as BatchController. Only the pooling is memoized.
        if motor.factory.mode != "neural" or str(motor.factory.device) != "cpu":
            raise ValueError("Offline replay requires a frozen CPU neural controller")
        cmd = motor.issued.observe(previous, times)
        scores, sensors, motor.reference, motor.state = motor.factory.model(
            self.encode(rgb)[:, None], torch.from_numpy(cmd)[:, None], motor.reference, motor.state
        )
        motor.last_scores = scores[:, 0].numpy()
        motor.last_sensors = sensors[:, 0].numpy()
        rows = np.arange(motor.n)
        desired = motor.logits[rows, np.minimum(1, motor.request)].argmax(-1)
        head = np.where(motor.request < 2, desired, motor.request)
        motor.last_proposal = motor.last_scores[rows, head].argmax(-1)
        motor.last_action = guard(motor.last_proposal, motor.request, motor.issued.committed)
        motor.last_guard = motor.last_action != motor.last_proposal
        return motor.last_action.copy()


class Actor:
    """Only observations, old acknowledgements, current receipts and adopted labels."""

    def __init__(self, factory, direction, onsets, policies, seen, bundle):
        n = len(policies) * WIDTH
        directions = np.tile(np.repeat(direction, 2, axis=0), (len(policies), 1, 1))
        self.motor = factory.batch_from_logits(directions, np.full(n, FIRST))
        self.onsets = np.tile(np.repeat(onsets, 2, axis=0), (len(policies), 1))
        self.gates = []
        start = 0
        for name, group in groupby(policies):
            end = start + len(list(group)) * WIDTH
            gate = Pace(name, seen[start:end], n=end-start, bundle=bundle)
            self.gates.append((slice(start, end), gate))
            start = end
        self.previous = np.full(n, WAIT, dtype=np.int64)
        self.receipt = np.full(n, -1, dtype=np.int64)
        self.ready = self.receipt.copy()
        self.answer = self.receipt.copy()
        self.goal = np.full(n, FIRST, dtype=np.int64)
        self.log = np.zeros((HORIZON, 4, n), dtype=np.int8)
        self.tick = 0

    def step(self, rgb, arrivals, replies, memo=None):
        t = self.tick
        if (t >= HORIZON or np.any(arrivals & (self.receipt != -1))
                or np.any((replies < -1) | (replies >= len(LABELS)))):
            raise ValueError("Invalid step")
        self.receipt[arrivals] = t
        self.goal[arrivals] = -1
        adopt = replies >= 0
        if np.any(adopt & ((self.receipt < 0) | (self.ready >= 0))):
            raise ValueError("Answer without a unique past receipt")
        self.ready[adopt] = t
        self.answer[adopt] = replies[adopt]
        commit = adopt & (replies != UNSURE)
        if np.any(commit):
            self.goal[commit] = replies[commit]
            choose = replies == TIME
            # Never route a time query before receipt or before adoption.
            if np.any(choose):
                age = self.onsets[choose] + 1000 - TICK_MS * self.receipt[choose, None]
                self.goal[choose] = np.abs(age).argmin(1)
            self.motor.revise(np.where(commit, self.goal, self.motor.request))
        times = np.full(self.motor.n, t * TICK_MS, dtype=np.int64)
        guarded = (self.motor(rgb, times, self.previous) if memo is None else
                   memo.step(self.motor, rgb, times, self.previous))
        sent = guarded.copy()
        for block, gate in self.gates:
            visible = SimpleNamespace(logits=self.motor.logits[block],
                                      last_sensors=self.motor.last_sensors[block],
                                      issued=SimpleNamespace(offset=self.motor.issued.offset[block]))
            sent[block] = gate.step(t, visible, guarded[block], arrivals[block])
            self.log[t, 3, block] = gate.feedback.veto
        sent[(self.receipt >= 0) & ((self.ready < 0) | (self.answer == UNSURE))] = WAIT
        self.log[t, :3] = (self.motor.last_proposal, guarded, sent)
        self.previous = sent
        self.tick += 1
        return sent


def _digits(columns):
    return (np.ascontiguousarray(columns.T, np.uint8) + np.uint8(48)).view(
        f"S{len(columns)}").ravel().astype(str).tolist()


class Batch:
    """Owns environment state. Actor never receives a Prefix, band index or schedule."""

    def __init__(self, runtime, bank, groups, bundle=None, *, memo=None):
        self.runtime = runtime
        self.bank, self.groups, self.bundle = bank, groups, bundle
        self.memo = memo
        self.envs = [Episode(bank.scenes[j//2], FIRST, swap)
                     for _ in groups for j, (_, _, swap) in enumerate(BRANCHES)]
        self.actor = None

    def step(self, arrived, replies, *, details=False):
        start = perf_counter_ns()
        rgb = np.stack([env.rgb() for env in self.envs])
        captured = perf_counter_ns()
        if self.actor is None:
            self.direction = self.runtime.memory.batch_read(
                self.bank.images, self.bank.stamps, rgb[:WIDTH:2])
            observations = np.repeat(self.bank.seen[[g.band for g in self.groups]], WIDTH, axis=0)
            self.actor = Actor(self.runtime.factory, self.direction, self.bank.onsets,
                               [g.policy for g in self.groups], observations, self.bundle)
        read = perf_counter_ns()
        sent = self.actor.step(rgb, np.repeat(arrived, WIDTH), np.repeat(replies, WIDTH), self.memo)
        decision = perf_counter_ns()
        for env, command in zip(self.envs, sent, strict=True):
            env.advance(int(command))
        advanced = perf_counter_ns()
        if details:
            motor = self.actor.motor
            return dict(stamps=[start, captured, read, decision, advanced],
                        scores=motor.last_scores.tolist(), sensors=motor.last_sensors.tolist(),
                        estimates=[None if (v := gate.feedback.estimates) is None else v.tolist()
                                   for _, gate in self.actor.gates])

    def records(self, rank):
        act = self.actor
        if act is None or act.tick != HORIZON:
            raise ValueError("Incomplete run")
        cols = [_digits(act.log[:, k]) for k in range(4)]
        for i, env in enumerate(self.envs):
            g, j = divmod(i, WIDTH)
            group, (h, c, swap) = self.groups[g], BRANCHES[j]
            raw, guarded, actions, veto = (col[i] for col in cols)
            if actions != "".join(map(str, env.actions)):
                raise AssertionError("A dispatched action changed before the queue")
            yield dict(rank=rank, policy=group.policy, band=group.band, arm=group.arm,
                       h=h, c=c, swap=int(swap), receipt=int(act.receipt[i]), ready=int(act.ready[i]),
                       answer="none" if act.answer[i] < 0 else LABELS[act.answer[i]],
                       goal=int(act.goal[i]), proposals=raw, guarded=guarded, actions=actions, veto=veto)


def replay(runtime, bank, rank, groups, receipts, ready, answers, bundle=None, memo=None):
    """Schedules belong to the offline simulator. Deliver only events due now."""
    receipts, ready = np.asarray(receipts), np.asarray(ready)
    replies = np.array([LABELS.index(v) if v != "none" else -1 for v in answers])
    if (len(groups) != len(receipts) or receipts.shape != ready.shape or replies.shape != ready.shape
            or np.any((ready >= 0) & (ready < receipts))):
        raise ValueError("Invalid parallel schedule")
    batch = Batch(runtime, bank, groups, bundle, memo=memo)
    for tick in range(HORIZON):
        batch.step(receipts == tick, np.where(ready == tick, replies, -1))
    return list(batch.records(rank))
