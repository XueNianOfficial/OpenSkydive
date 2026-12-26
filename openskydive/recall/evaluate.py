"""Matched counterfactual streams. No target labels, step indices or IDs in model inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..relay import BUTTONS
from ..relay import OUT as RELAY
from . import COMMANDS, KINDS, OUT, READONLY, WAIT, Policy, load_reader, vector
from .train import bank, digest, targets

DELAYS = (0, 16, 64, 192)
ARMS = ("updated", "visual_twin", "instruction_twin")


def cases(seed, delay, n):
    """Three variants share all distractors. Vary one past observation or one user message."""
    rng = np.random.default_rng(seed)
    ids = np.arange(n)
    # Reuse the same underlying tasks at each delay.
    roles = rng.integers(2, size=n)
    first = rng.integers(2, size=n)
    unique = np.array([rng.choice(WAIT, 5, replace=False) for _ in ids])
    prefix = rng.integers(WAIT, size=(n, 8))
    prefix[:, :2] = unique[:, :2]
    prefix[:, 5] = unique[:, 2]
    w = np.column_stack(
        (prefix, rng.integers(WAIT, size=(n, delay)), unique[:, 4], unique[:, 4])
    )
    c = np.zeros_like(w)
    c[:, 0] = 1 + first
    c[:, 1] = 2 - first
    c[:, 2] = 3 + roles
    c[:, 3] = 4 - roles
    c[:, 4] = 5
    c[:, 5] = 1 + roles
    c[:, 6] = 3 + roles
    c[:, -2] = 6
    # At the last checkpoint the current foreground is never a valid answer.
    ws = np.repeat(w[:, None], 3, axis=1)
    cs = np.repeat(c[:, None], 3, axis=1)
    ws[:, 1, 5] = unique[:, 3]
    cs[:, 2, 6] = 4 - roles
    return ws.reshape(3 * n, -1), cs.reshape(3 * n, -1)


def models():
    meta = json.loads((OUT / "train.json").read_text(encoding="utf8"))
    nets = {}
    for kind in KINDS:
        path = OUT / f"{kind}.pt"
        if digest(path) != meta["variants"][kind]["sha256"]:
            raise ValueError(f"checkpoint mismatch: {kind}")
        net = Policy(kind)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        nets[kind] = net.eval()
    nets[READONLY] = nets["hybrid"]
    return meta, nets


def readonly_stream(net, x):
    """Forward all frames. Only commands may commit the tentative recurrent state."""
    state = None
    out = []
    for tick in x.split(1, dim=1):
        blank = tick[:, 0, WAIT].bool()
        if not (blank.all() or not blank.any()):
            raise ValueError("matched schedules required for this batch")
        logits, new = net(tick, state)
        if not blank.all():
            state = new
        out.append(logits)
    return torch.cat(out, dim=1)


def score(y, p, w):
    correct = p == y
    final = correct[:, -1].reshape(-1, 3)
    paused = y == WAIT
    assert paused[:, 4:-2].all()
    return {
        "trials": len(p),
        "final": int(final.sum()),
        "visual_pair": int(final[:, :2].all(1).sum()),
        "instruction_pair": int(final[:, [0, 2]].all(1).sum()),
        "all_three": int(final.all(1).sum()),
        "first_switch": int(correct[:, 3].sum()),
        "pause_clean": int(correct[:, 4:-2].all(1).sum()),
        "resume": int(correct[:, -2].sum()),
        "all_checkpoints": int(correct[:, 2:].all(1).sum()),
        "wrong_role_after_revision": int((p[2::3, -1] == w[2::3, 5]).sum()),
        "wait_at_end": int((p[:, -1] == WAIT).sum()),
    }


@torch.inference_mode()
def evaluate(reader_path, n, seed):
    meta, nets = models()
    for kind in ("gru", "transformer"):
        nets[kind + "_readonly"] = nets[kind]
    if digest(reader_path) != meta["reader"]:
        raise ValueError("reader differs from training")
    features = bank(load_reader(reader_path), 99000, 12)
    accuracy = features[..., len(BUTTONS) : len(BUTTONS) + WAIT].argmax(-1)
    result = {
        "train": meta,
        "commands": COMMANDS,
        "order": ARMS,
        "seed": seed,
        "triples": n,
        "reader_correct": int((accuracy == torch.arange(WAIT)).sum()),
        "reader_frames": features.shape[0] * WAIT,
        "delays": {},
    }
    for gap in DELAYS:
        w, c = cases(result["seed"], gap, n)
        y = targets(w, c)
        layout = np.repeat(np.arange(n) % len(features), 3)[:, None]
        x = vector(features[layout, w], torch.from_numpy(c))
        group = {
            "summary": {},
            "final_expected": y[:, -1].tolist(),
            "final_predictions": {},
        }
        for kind, net in nets.items():
            if kind.endswith("_readonly"):
                p = readonly_stream(net, x).argmax(-1).numpy()
            else:
                p = torch.cat([net(part)[0].argmax(-1) for part in x.split(16)]).numpy()
            group["summary"][kind] = score(y, p, w)
            group["final_predictions"][kind] = p[:, -1].tolist()
            print(gap, kind, group["summary"][kind], flush=True)
        result["delays"][gap] = group
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reader", type=Path, default=RELAY / "observer.pt")
    p.add_argument("--triples", type=int, default=96)
    p.add_argument("--seed", type=int, default=20402)
    args = p.parse_args()
    torch.set_num_threads(1)
    r = evaluate(args.reader, args.triples, args.seed)
    (OUT / f"paired-{args.seed}.json").write_text(
        json.dumps(r, ensure_ascii=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
