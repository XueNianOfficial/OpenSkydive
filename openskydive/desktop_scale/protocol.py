"""Immutable experiment choices. Planning, hashing and inspection need no corpus or GPU."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from openskydive.desktop_data.actions import CLASSES, HISTORY
from openskydive.desktop_data.common import SHAPE, file_digest
from openskydive.desktop_policy.model import SIZES, LENGTH
from openskydive.desktop_policy.train import PROOFS, TRAIN_HASHES, DEV_HASHES

SCHEMA = "desktop-scale/1"
BASE_COMMIT = "2742fa78f1b2d28c16ecb0615582af7f0e682be1"
DESIGN = {
    "SCALE.zh-CN.md": "4efbf428fb6a15f990879675e96a9ce18cfd7ef344e96a45237fb5df3c477ade",
    "SCALE-REVIEW.zh-CN.md": "0b18e9fa3046cdfd8a7940acef91c8c4a5e92ad0a3496fc5b9745db777f6fbda",
}
AUDITS = {
    "v1": PROOFS,
    "v2": {
        "audit.json": "8209fe1ac0413827b945552a1bfa14accdebb666d8c8bb4b845c42aa1db746ee",
        "published.json": "081e76748ba235882319a58c40d96f84ab644ae6aaed36f99f17e7d61511f666",
    },
}
PINS = {
    "v1": {
        "train": TRAIN_HASHES["agentnet"], "dev": DEV_HASHES["agentnet"],
        "rgb": "7c7e1e3e2c94bad98a0ee8f2c5ca0441b5a31bce6f72cfc0c007a9a21cca7c27",
    },
    "v2": {
        "train": "e8a0dfd6cd58d0de93c0f5e6f278a504e9025bcad36d12b9c2b9254ccd8c7c17",
        "dev": "0c3a26a58de555eeacb37d17890c2e020a38d90d0a457e5055faa1f54bd10b03",
        "rgb": "b0c843212ce2617f3043252aaf446a461c2a6066b496872f4a29c77eb41472e3",
    },
    "video": {
        "train": TRAIN_HASHES["video"], "dev": DEV_HASHES["video"],
        "rgb": "ad61bd171239e67f0ae6b7b1067c15c02a056e658455a7ba74574c99b6cc8269",
    },
}

TRAIN_ROWS = {"v1": 47_685, "v2": 34_439}
WIDTHS = {"L": SIZES["large"], "X": (144, 384, 512, (2, 4, 4))}
PARAMETERS = {"L": 24_655_647, "X": 98_484_015}
SEEDS = (51271, 51272)
ARMS = ("LV", "XU", "X0", "LU", "XV")
RUNS = tuple((s, a) for s, arms in zip(SEEDS, (ARMS, ARMS[::-1]), strict=True) for a in arms)
SPLITS = ("v1", "v2")
COMPARISONS = (("XU", "LU"), ("XV", "LV"), ("XU", "XV"), ("LU", "LV"), ("XU", "X0"))
BATCH, VIDEO_BATCH = 32, 16
STEPS, HALF, WARMUP = 6000, 3000, 180
LR, DECAY, CLIP = 4e-4, .02, 1.
REPORT = 100
PILOT_STEPS, PILOT_WARMUP = 100, 20
PILOT_ARMS = ("LV", "XU", "X0", "LU", "XV")
PILOT_SEED = 51270
PILOT_SECONDS = 1800
LIMIT_SECONDS, LIMIT_BYTES = 4 * 3600, 22 * 1024**3
VIDEO_OFFSET = 100_000
EVAL_BATCH = 32
MODES = ("raw", "swap", "no_actions", "no_prev")
SWAP_SEED, RESAMPLE_SEED, TRIAL_SEED = 77291, 771213, 920406
RESAMPLES = 10_000
TRIALS, BENCH_WARMUP = 96, 12
DISTANCE, FAR, DEADLINE_MS = .05, .10, 30.
SCENARIOS = ("steady", "changed", "gap", "reset")


def require(condition, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def run_name(seed: int, arm: str) -> str:
    require(arm in ARMS and seed in (*SEEDS, PILOT_SEED), "unknown arm or seed")
    return f"{seed}-{arm}"


def encode(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            + "\n").encode("utf8")


def fingerprint(obj) -> str:
    return hashlib.sha256(encode(obj)).hexdigest()


def save(path: Path, record) -> str:
    payload = encode(record)
    with path.open("xb") as stream:
        stream.write(payload)
    return hashlib.sha256(payload).hexdigest()


def read_verified(path: Path, expected: str):
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == expected, "digest mismatch: " + path.name)
    return json.loads(payload)


def sources() -> dict:
    package = Path(__file__).resolve().parent
    root = package.parent
    dependencies = [
        root / "__init__.py",
        *(root / "desktop_data" / (m + ".py") for m in ("__init__", "actions", "common")),
        *(root / "desktop_policy" / (m + ".py")
          for m in ("__init__", "model", "train", "data", "loss", "dev")),
        *package.glob("*.py"),
    ]
    dependencies.extend((root.parent / "tests").glob("test_desktop_scale*.py"))
    return {p.relative_to(root.parent).as_posix(): file_digest(p) for p in sorted(dependencies)}


def protocol() -> dict:
    """This same complete plan is recomputed at entry and before every completion marker."""
    return {
        "schema": SCHEMA, "design": DESIGN, "base": BASE_COMMIT, "source": sources(),
        "dataset": {"proofs": AUDITS, "pins": PINS, "training_rows": TRAIN_ROWS,
                    "rgb": SHAPE, "past_actions": HISTORY, "instruction_bytes": LENGTH,
                    "classes": CLASSES, "agent_time": "unknown", "video_time": "past PTS delta ms"},
        "architectures": WIDTHS, "parameters": PARAMETERS, "runs": RUNS,
        "training": {
            "steps": STEPS, "save": [HALF, STEPS], "select": STEPS, "report": REPORT,
            "model_seed": "training seed, CPU before device transfer",
            "schedule": "PCG64 uniform permutation cycles, distinct rows within batch",
            "video_seed_offset": VIDEO_OFFSET, "action_batch": BATCH, "video_batch": VIDEO_BATCH,
            "action_sources": {"V": ["v1"], "U": SPLITS, "0": SPLITS},
            "video": "all except X0; V1 computer-use-large triples",
            "optimizer": "fused AdamW", "betas": [.9, .999], "eps": 1e-8, "decay": DECAY,
            "clip_l2": CLIP, "lr": LR, "lr_timing": "linear 10%-100%, cosine 100%-10%",
            "warmup": WARMUP, "precision": "FP32 weights, BF16 forward, high FP32 matmul",
            "weights": "min(4, (max_count/max(1, class_count))**0.25) per training pool",
            "objective": "desktop_policy.loss.objective",
            "history": "unknown masked; strict last eight events; unknown action times",
        },
        "development": {
            "batch": EVAL_BATCH, "final": MODES, "half": ["raw"], "swap_seed": SWAP_SEED,
            "precision": "FP32, high FP32 matmul", "joint_max_l2": DISTANCE, "far_gt": FAR,
            "video": "final raw triples only; MAE and fractional top-34 by actual gaps",
            "comparisons": COMPARISONS, "primary": COMPARISONS[0], "resamples": RESAMPLES,
            "resample_seed": RESAMPLE_SEED, "CI": "95% percentile, independent group draws per split",
            "average": "paired across seeds per point row, then rows per split, then 50:50",
            "criterion": "delta >= .01, lower > 0, both seeds > 0, both splits >= 0",
        },
        "timing": {
            "batch": 1, "split": "V1 dev", "seed": TRIAL_SEED, "per_scenario": TRIALS,
            "scenarios": SCENARIOS, "paired": ["full", "cached"], "warmup": BENCH_WARMUP,
            "precision": "same as development", "p95_target_ms": DEADLINE_MS,
            "scope": "host RGB, command and past actions ready through host action and xy",
            "verification": "full paired-frame batch and untimed separate-frame recomputation",
            "criterion": "per seed and scenario, P95 <= 30 ms; report cache disagreements",
        },
        "resources": {
            "device": "cuda:0 exclusive", "max_reserved_bytes": LIMIT_BYTES,
            "max_wall_s": LIMIT_SECONDS, "threads": 1, "prefetch": 1,
            "pilot": {"arms": PILOT_ARMS, "seed": PILOT_SEED, "steps": PILOT_STEPS,
                      "skip": PILOT_WARMUP, "max_wall_s": PILOT_SECONDS, "input": "train only",
                      "estimate": "two seeds with 15% margin and 600s setup and persistence reserve",
                      "inference_batches": 9, "skip_first": 1, "pairs_per_scenario": 4},
        },
    }
