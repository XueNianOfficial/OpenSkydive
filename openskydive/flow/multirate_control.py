"""Train single-rate and event-only policies separately on identical CPU batches."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import multirate as mr

BASE = Path(__file__).resolve().parents[2] / "research" / "flow" / "multirate.json"
OUT = mr.OUT.with_name("multirate_control.json")
STRESS_SEED = 84518
MODES = ("single", "events")


def twice(pairs):
    """A new 128-frame suite. Return to the first temporary target, then resume."""
    rng = np.random.default_rng(STRESS_SEED)
    x, y = mr.episodes(rng, pairs, 128)
    for j in range(0, len(x), 2):
        row = x[j]
        interrupt = np.flatnonzero(row[:, 9])[0]
        resume = np.flatnonzero(row[:, 11])[0]
        at = int(rng.integers(86, 94))
        focus = row[interrupt, 4:8].copy()
        x[j : j + 2, at, :4] = 1
        x[j : j + 2, at, 4:8] = focus
        x[j : j + 2, at, 10] = 1
        target = int(focus.argmax())
        y[j : j + 2, at:resume] = x[j : j + 2, at:resume, target] * (target + 1)
    return x, y


def evaluation():
    rng = np.random.default_rng(mr.TEST_SEED)
    return {
        **{str(n): mr.episodes(rng, mr.TEST_PAIRS, n) for n in (64, 128, 96)},
        "twice": twice(mr.TEST_PAIRS),
    }


def decisions(rows):
    return np.array([[".ABCD".index(c) for c in r] for r in rows])


def paired(x, y, arms):
    """Every trajectory is scored separately, then matched by position."""
    hit = {k: decisions(v["outputs"]) == y for k, v in arms.items()}
    a, b = [hit[k].all(1) for k in MODES]
    result = {
        "both": int((a & b).sum()),
        "single_only": int((a & ~b).sum()),
        "events_only": int((~a & b).sum()),
        "neither": int((~a & ~b).sum()),
    }
    r, t = np.nonzero(x[:, :, 10])
    for mode in MODES:
        arms[mode]["revision_hits_by_order"] = (
            hit[mode][r, t].reshape(len(x), -1).sum(0).tolist()
        )
    return result


def compare_prior(arms, prior):
    if arms["events"]["outputs"] != prior["events_trained"]["outputs"]:
        raise ValueError("event-only predictions differ from reference")
    for mode in MODES:
        arms[mode]["shared_weight_exact"] = prior[mode]["exact"]
        arms[mode]["specialization_delta"] = arms[mode]["exact"] - prior[mode]["exact"]


def run():
    torch.set_num_threads(1)
    raw = BASE.read_bytes().replace(b"\r\n", b"\n")
    base = json.loads(raw)
    tests = evaluation()
    for name, (x, y) in tests.items():
        if name != "twice" and base["evaluation"][name] != {
            "observations_sha256": mr.digest(x),
            "truth": mr.codes(y),
        }:
            raise ValueError("different held-out episodes")
    report = {
        "reference_sha256": hashlib.sha256(raw).hexdigest(),
        "test_seed": mr.TEST_SEED,
        "stress_seed": STRESS_SEED,
        "updates": mr.UPDATES,
        "batch": mr.BATCH,
        "train_pairs": mr.TRAIN_PAIRS,
        "threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "evaluation": {
            name: {"observations_sha256": mr.digest(x), "truth": mr.codes(y)}
            for name, (x, y) in tests.items()
        },
        "runs": [],
    }
    for i, (seed, orig) in enumerate(zip(mr.TRAIN_SEEDS, base["runs"], strict=True)):
        x, y = mr.episodes(np.random.default_rng(seed), mr.TRAIN_PAIRS, 56)
        if orig["seed"] != seed or mr.digest(x) != orig["train_sha256"]:
            raise ValueError("different training histories")
        # fit resets PyTorch initialization and minibatch RNG on every call.
        nets = {mode: mr.fit(seed, x, y, (mode,)) for mode in MODES}
        trial = {"seed": seed, "train_sha256": mr.digest(x), "suites": {}}
        for j, (name, (tx, ty)) in enumerate(tests.items()):
            order = MODES if (i + j) % 2 == 0 else MODES[::-1]
            arms = {m: mr.measure(nets[m], tx, ty, (m,))[m] for m in order}
            if name != "twice":
                compare_prior(arms, orig["suites"][name])
            trial["suites"][name] = {
                "order": order,
                "paired": paired(tx, ty, arms),
                "arms": arms,
            }
            print(
                seed,
                name,
                {k: (v["exact"], v["resume"]["immediate"]) for k, v in arms.items()},
                flush=True,
            )
        report["runs"].append(trial)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    target = parser.parse_args(argv).output
    if target.resolve() in (BASE.resolve(), mr.OUT.resolve()):
        parser.error("choose a separate control output")
    report = run()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
