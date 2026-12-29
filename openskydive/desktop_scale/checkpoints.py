"""Verify the completed cohort before opening any development pixels or loading a checkpoint."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from openskydive.desktop_policy.loss import class_weights
from openskydive.desktop_policy.train import learning_rate
from . import schedule, train
from .data import open_split
from .evidence import parse_time
from .model import ScalePolicy
from .protocol import (CLASSES, HALF, LR, PARAMETERS, PILOT_ARMS, PILOT_SEED, REPORT, RUNS, SCHEMA,
                       STEPS, WARMUP, read_verified, require, run_name)
from .train import verify_matching


def verify_curve(path, steps, pilot):
    with path.open(encoding="utf8") as stream:
        lines = [json.loads(line) for line in stream]
    expected = {1, steps, *range(REPORT, steps+1, REPORT)}
    if pilot:
        expected.add(train.PILOT_WARMUP)
    require([x["step"] for x in lines] == sorted(expected), "missing update evidence")
    prior = 0
    for line in lines:
        step = line["step"]
        require(line["interval_updates"] == step - prior and line["interval_seconds"] > 0
                and line["lr"] == learning_rate(step, STEPS, WARMUP, LR)
                and np.isfinite([line["loss"], line["grad_norm"]]).all(), "invalid update evidence")
        prior = step


def verify_training(path: Path, record, *, pilot=False):
    """An externally pinned stage receipt and its entire file inventory were checked at entry."""
    summary = record["summary"]
    rows = summary["arms"]
    sequence = [(PILOT_SEED, a) for a in PILOT_ARMS] if pilot else RUNS
    steps = train.PILOT_STEPS if pilot else STEPS
    saves = () if pilot else (HALF, STEPS)
    require(record["stage"] == ("pilot" if pilot else "train") and record["status"] == "complete"
            and summary["sequence"] == [run_name(*r) for r in sequence]
            and set(rows) == set(summary["sequence"]), "incomplete training cohort")
    if pilot:
        require(summary["projection"] == train.projection(
            rows, summary["projection_populations"], summary["setup_seconds"]), "altered pilot estimate")
    expected = {}
    previous_time = parse_time(record["started_utc"])
    for seed, arm in sequence:
        name = run_name(seed, arm)
        run = rows[name]
        files = record["files"]
        finished = read_verified(path / name / "complete.json", files[name + "/complete.json"]["sha256"])
        require(run == finished and run["updates"] == steps and bool(run["probes"]) == pilot
                and set(run["checkpoints"]) == {str(s) for s in saves}
                and run["parameters"]["with_grad_every_update"] == PARAMETERS[arm[0]]
                and run["curve"] == files[name + "/curve.jsonl"]["sha256"], "bad arm completion")
        settings = read_verified(path / name / "settings.json", run["manifest"])
        require(settings["plan"] == record["plan"] and settings["seed"] == seed
                and settings["arm"] == arm and settings["pilot"] is pilot
                and settings["steps"] == steps, "wrong model association")
        require(previous_time <= parse_time(settings["started_utc"]) <= parse_time(run["finished_utc"])
                <= parse_time(record["finished_utc"]), "inconsistent arm windows")
        previous_time = parse_time(run["finished_utc"])
        check = settings["exposure"]
        require(check["action_observations"] == steps * schedule.BATCH
                and check["video_triples"] == (0 if arm == "X0" else steps * schedule.VIDEO_BATCH)
                and check["expected_frame_reads"] ==
                {k: v["frames"] for k, v in run["training_io"].items()}, "exposure mismatch")
        require(settings["weights"] == class_weights(torch.tensor(settings["counts"])).tolist(),
                "class weights changed")
        verify_curve(path / name / "curve.jsonl", steps, pilot)
        verify_matching(expected, seed, arm, settings["initial"], settings["exposure"], settings["counts"])
        for step in saves:
            info = run["checkpoints"][str(step)]
            target = f"step-{step}.pt"
            require(info["file"] == target and info["step"] == step
                    and files[name + "/" + target] == {"sha256": info["sha256"], "bytes": info["bytes"]},
                    "checkpoint metadata mismatch")
    require(expected == record["summary"]["matches"], "arm matching mismatch")


def development(root, train_path, record, *, timing=False):
    file = train_path / "isolation.npy"
    payload = file.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == record["files"][file.name]["sha256"],
            "changed overlap proof")
    proof = np.load(io.BytesIO(payload), allow_pickle=False)
    require(proof.ndim == 1 and proof.dtype == np.dtype("S64") and len(proof), "invalid overlap proof")
    return open_split(root, "dev", proof.astype("U64").tolist(), timing=timing)[0]


def load_model(path, record, seed, arm, step, device):
    require((seed, arm) in RUNS and step in (HALF, STEPS), "unsupported evaluation checkpoint")
    key = run_name(seed, arm)
    entry = record["summary"]["arms"][key]
    metadata = entry["checkpoints"][str(step)]
    payload = (path / key / f"step-{step}.pt").read_bytes()
    require(hashlib.sha256(payload).hexdigest() == metadata["sha256"], "changed model")
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    require(state["schema"] == SCHEMA and tuple(state["classes"]) == CLASSES
            and state["seed"] == seed and state["arm"] == arm and state["step"] == step
            and state["manifest"] == entry["manifest"], "incompatible model")
    net = ScalePolicy(arm[0])
    net.load_state_dict(state["model"], strict=True)
    return net.to(device, memory_format=torch.channels_last).eval()
