"""A standing instruction: remember the last successfully saved window as work.

The adapter learns when to write using supervision from the Relay renderer.
The destination role of this standing instruction is fixed for this experiment.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..relay import APPS, STATES
from ..relay import OUT as RELAY
from ..relay.desk import render, sample
from . import OUT, WAIT, load_reader, observe, vector, visual_command
from .evaluate import models, readonly_stream
from .train import digest, targets


def status_bank(reader, start, count):
    rows = []
    for i in range(start, start + count):
        scene = sample(i)
        rows.append(
            torch.stack(
                [
                    torch.stack(
                        [
                            observe(
                                reader, render(replace(scene, window=app, status=s))[0]
                            )[0]
                            for s in STATES
                        ]
                    )
                    for app in APPS
                ]
            )
        )
    return torch.stack(rows)


def train_gate(scores):
    torch.manual_seed(418)
    gate = nn.Linear(scores.size(-1), 2)
    labels = (
        (torch.arange(len(STATES)) == STATES.index("saved"))
        .long()
        .expand(scores.shape[:-1])
        .reshape(-1)
    )
    opt = torch.optim.AdamW(gate.parameters(), lr=0.05)
    for _ in range(200):
        loss = nn.functional.cross_entropy(gate(scores.flatten(0, 2)), labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return gate.eval()


def pairs(n, delay, seed):
    # Change just one rendered badge during pause. No prompt at that time.
    rng = np.random.default_rng(seed)
    t = delay + 8
    w = rng.integers(WAIT, size=(n, t))
    unique = np.array([rng.choice(WAIT, 4, replace=False) for _ in range(n)])
    positions = rng.integers(6, t - 2, size=n)
    w[:, 0:2] = unique[:, :2]
    w[np.arange(n), positions] = unique[:, 2]
    w[:, -2:] = unique[:, 3:4]
    w = w.repeat(2, 0)
    commands = np.zeros_like(w)
    commands[:, :6] = [1, 2, 3, 4, 5, 3]
    commands[:, -2] = 6
    states = rng.integers(3, size=(n, t)).repeat(2, 0)
    states[::2, :][np.arange(n), positions] = STATES.index("refused")
    states[1::2, :][np.arange(n), positions] = STATES.index("saved")
    expected = commands.copy()
    expected[1::2, :][np.arange(n), positions] = 1
    return w, commands, states, targets(w, expected)


@torch.inference_mode()
def compare(net, gate, bank, n, delay, seed):
    w, c, s, y = pairs(n, delay, seed)
    x = bank[(np.arange(n) % len(bank)).repeat(2)[:, None], w, s]
    cmd = torch.from_numpy(c)
    event = visual_command(gate, x, cmd)
    writes = event != cmd
    truth = torch.from_numpy(s == STATES.index("saved"))
    data = {
        "tp": int((writes & truth).sum()),
        "fp": int((writes & ~truth).sum()),
        "fn": int((~writes & truth).sum()),
        "expected": y[:, -1].tolist(),
        "modes": {},
    }
    for mode, steps in (("command_only", cmd), ("visual_write", event)):
        # Event positions vary by example. Group only by *predicted* write schedule.
        patterns, groups = torch.unique(steps != 0, dim=0, return_inverse=True)
        p = torch.empty_like(steps)
        for i in range(len(patterns)):
            idx = groups == i
            p[idx] = readonly_stream(net, vector(x[idx], steps[idx])).argmax(-1)
        final = p[:, -1].numpy()
        ok = final == y[:, -1]
        data["modes"][mode] = {
            "refused": int(ok[::2].sum()),
            "saved": int(ok[1::2].sum()),
            "paired": int(ok.reshape(-1, 2).all(1).sum()),
            "pause_clean": int((p[:, 4:-2] == WAIT).all(1).sum()),
            "predicted": final.tolist(),
        }
    return data


def main(reader_path):
    torch.set_num_threads(1)
    meta, nets = models()
    if digest(reader_path) != meta["reader"]:
        raise ValueError("unexpected reader")
    reader = load_reader(reader_path)
    gate = train_gate(status_bank(reader, 112000, 6))
    torch.save(gate.state_dict(), OUT / "gate.pt")
    bank = status_bank(reader, 113000, 6)
    result = {"pairs": 96, "seed": 4141, "gate": digest(OUT / "gate.pt"), "gaps": {}}
    for d in (16, 64, 192):
        report = compare(nets["hybrid"], gate, bank, 96, d, result["seed"])
        result["gaps"][d] = report
        print(
            d,
            report["tp"],
            report["fp"],
            report["fn"],
            [m["paired"] for m in report["modes"].values()],
        )
    (OUT / "silent.json").write_text(json.dumps(result) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reader", type=Path, default=RELAY / "observer.pt")
    main(p.parse_args().reader)
