"""Fit counterfactual motor heads from TRAIN rollouts, on CPU. Never load a holdout."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .control import ControlNet, Issued, FORMAT, VARIANTS, visual_features, ESC, WAIT, UP
from .scenario import Episode, HORIZON, TICK_MS, make_prefix


DEFAULT_SEED = 731229


@dataclass
class Data:
    inputs: torch.Tensor
    recorded: torch.Tensor
    actions: torch.Tensor
    labels: torch.Tensor
    stats: dict


def _rollout(prefix, swap, variant, seed, rng, counts):
    episode = Episode(prefix, seed % 2 if variant != 1 else 0, swap=swap)
    issued = Issued.empty(1)
    images, commands, targets, perception = [], [], [], []
    prev = WAIT
    for tick in range(HORIZON):
        if variant == 1 and tick == 2 + seed % 3:
            # Deterministic mixture: change reference, hold and cancel.
            episode.revise((1, 1, 2, 3)[(seed // 4) % 4])
        motion = issued.observe(np.array([prev]), np.array([tick * TICK_MS]))
        images.append(episode.rgb())
        commands.append(motion[0])
        # Labels are sampled AFTER observing the state and never used as model features.
        targets.append((episode.teacher_for(0), episode.teacher_for(1), WAIT,
                        WAIT if issued.committed[0] else ESC))
        perception.append(episode.labels())
        action = episode.teacher_action()
        if variant == 2 and tick < 8 and not issued.committed[0]:
            if action == UP or rng.random() < .5:
                action = int(rng.integers(0, 3))
                counts["exploratory_sends"] += 1
        counts["sends"] += 1
        counts["terminal_sends"] += int(action in (UP, ESC))
        episode.step(action)
        prev = action
    # One common image translation per sequence, never derived from scenario coordinates.
    rgb = np.stack(images)
    if variant != 0:
        dx, dy = int(rng.integers(-3, 4)), int(rng.integers(-2, 3))
        rgb = np.pad(rgb, ((0, 0), (0, 0), (2, 2), (3, 3)), mode="edge")
        rgb = rgb[:, :, 2 + dy:50 + dy, 3 + dx:83 + dx].copy()
    return (rgb, np.stack(commands), np.asarray(targets, np.int64), np.asarray(perception, np.float32))


def build_training_data(families=192):
    rng = np.random.default_rng(DEFAULT_SEED)
    counts = Counter()
    batches = []
    image_batch = []
    other = []
    for seed in range(families):
        prefix = make_prefix(seed, seed % 4, split="train")
        for swap in (False, True):
            for variant in range(3):
                rgb, *rest = _rollout(prefix, swap, variant, seed, rng, counts)
                image_batch.append(rgb)
                other.append(rest)
                if len(image_batch) == 12:
                    x = torch.from_numpy(np.concatenate(image_batch))
                    batches.append(visual_features(x).view(len(image_batch), HORIZON, -1))
                    image_batch.clear()
    if image_batch:
        x = torch.from_numpy(np.concatenate(image_batch))
        batches.append(visual_features(x).view(len(image_batch), HORIZON, -1))
    features = torch.cat(batches, dim=0)
    commands, actions, labels = [torch.from_numpy(np.stack(column)) for column in zip(*other)]
    counts["families"] = families
    counts["rollouts"] = len(other)
    counts["frames"] = len(other) * HORIZON
    counts["action_labels"] = torch.bincount(actions.flatten(), minlength=5).tolist()
    return Data(features, commands, actions, labels, dict(counts))


def objective(scores, sensors, actions, labels):
    weight = scores.new_tensor([.6, 1., 1., 3.5, .8])
    move = F.cross_entropy(scores[..., :2, :].reshape(-1, 5), actions[..., :2].reshape(-1), weight)
    stop = F.cross_entropy(scores[..., 2:, :].reshape(-1, 5), actions[..., 2:].reshape(-1), weight)
    status = F.binary_cross_entropy_with_logits(sensors[..., :2], labels[..., :2])
    hand = F.cross_entropy(sensors[..., 2:].reshape(-1, 11), (labels[..., 2].long() + 5).flatten())
    return move + .5 * stop + status + .15 * hand


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(data, seed, variant, destination, steps=800, batch=40):
    start = time.perf_counter()
    torch.manual_seed(seed)
    model = ControlNet(variant)
    rng = torch.Generator().manual_seed(seed)
    order = torch.randint(len(data.inputs), (steps, batch), generator=rng)
    optim = torch.optim.AdamW(model.parameters(), lr=.002)
    losses = []
    for i, ids in enumerate(order, 1):
        optim.zero_grad(set_to_none=True)
        scores, sensors, _, _ = model(data.inputs[ids], data.recorded[ids])
        loss = objective(scores, sensors, data.actions[ids], data.labels[ids])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        losses.append(float(loss.detach()))
        if i % 200 == 0:
            print(seed, variant, "updates", i, "mean loss", round(float(np.mean(losses[-100:])), 6),
                  "seconds", round(time.perf_counter() - start, 2), flush=True)
    path = destination / f"{variant}.pt"
    torch.save(dict(format=FORMAT, variant=variant, seed=seed, state_dict=model.eval().state_dict()), path)
    return dict(variant=variant, state_bytes=path.stat().st_size, sha256=digest(path),
                seconds=time.perf_counter() - start, parameters=sum(p.numel() for p in model.parameters()),
                loss_first_40=float(np.mean(losses[:40])), loss_last_40=float(np.mean(losses[-40:])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=5, choices=range(1, 6))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent
    sources = {n: digest(source / n) for n in ("control.py", "train_control.py", "scenario.py")}
    data = build_training_data()
    elapsed = time.perf_counter() - start
    print("Simulation data ready", data.stats, "seconds", round(elapsed, 2), flush=True)
    report = dict(torch=str(torch.__version__), numpy=np.__version__, device="cpu", threads=args.threads,
                  sources=sources, seed=args.seed, data_seed=DEFAULT_SEED, data=data.stats,
                  data_seconds=elapsed, steps=800, batch=40, arms=[])
    for variant in VARIANTS:
        report["arms"].append(train(data, args.seed, variant, args.out))
        report["total_seconds"] = time.perf_counter() - start
        (args.out / "train.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Completed", round(report["total_seconds"], 2), "seconds", flush=True)


if __name__ == "__main__":
    main()
