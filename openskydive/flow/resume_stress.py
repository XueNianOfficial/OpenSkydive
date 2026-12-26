"""Same-weight CPU stress test for explicit parent retention and event errors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import OUT
from . import multirate as mr
from . import multirate_control as control
from . import resume_cases as cases
from . import resume_model as rm

ARMS = ("full", "one_parent", "first_as_revise")
SUITES = ("twice", "nested2", "nested3")


def evaluation():
    data = cases.suites()
    return {k: data[k] for k in SUITES}


class StressStream:
    """Only a local copy of the first corrupted pulse differs from the input."""

    def __init__(self, net, arm):
        if arm not in ARMS or not net.stack:
            raise ValueError("expected a stack model and a known stress arm")
        self.session = rm.ResumeStream(net)
        self.arm = arm
        self.replaced = self.evicted = self.empty_returns = self.max_depth = 0

    def step(self, obs):
        parents = self.session.parents
        if obs[9]:
            if self.arm == "first_as_revise" and self.replaced == 0:
                obs = obs.clone()
                obs[9], obs[10] = 0, 1
                self.replaced += 1
            elif self.arm == "one_parent" and parents:
                # Make room before pushing the current state. Never reconstruct
                # an evicted parent from the original observation history.
                parents.pop()
                self.evicted += 1
        if obs[11] and not parents:
            self.empty_returns += 1
        logits = self.session.step(obs)
        self.max_depth = max(self.max_depth, len(parents))
        return logits


@torch.inference_mode()
def predict(net, x, arm):
    """Run each trajectory independently without any labels or future events."""
    pred = np.empty(x.shape[:2], dtype=np.int64)
    counts = {"replaced": 0, "evicted": 0, "empty_returns": 0}
    depth = 0
    for i, row in enumerate(torch.from_numpy(x)):
        stream = StressStream(net, arm)
        for t, obs in enumerate(row):
            pred[i, t] = int(stream.step(obs).argmax())
        for k in counts:
            counts[k] += getattr(stream, k)
        depth = max(depth, stream.max_depth)
    return {"outputs": mr.codes(pred), "max_depth": depth, **counts}


def score(x, y, arms):
    return {k: cases.score(x, y, control.decisions(arms[k]["outputs"])) for k in ARMS}


def metadata(data):
    return {
        "training": {
            "steps": mr.UPDATES,
            "batch": mr.BATCH,
            "pairs": mr.TRAIN_PAIRS,
            "frames": 56,
            "stack": True,
        },
        "evaluation": {
            k: {
                "seed": cases.SEEDS[k],
                "observations_sha256": mr.digest(x),
                "truth": mr.codes(y),
            }
            for k, (x, y) in data.items()
        },
    }


def run():
    torch.set_num_threads(1)
    data = evaluation()
    report = {
        **metadata(data),
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "runs": [],
    }
    for seed in mr.TRAIN_SEEDS:
        x, y = mr.episodes(np.random.default_rng(seed), mr.TRAIN_PAIRS, 56)
        net = rm.fit(seed, x, y, stack=True)
        trial = {"seed": seed, "train_sha256": mr.digest(x), "suites": {}}
        for name, (tx, ty) in data.items():
            arms = {k: predict(net, tx, k) for k in ARMS}
            if mr.digest(tx) != report["evaluation"][name]["observations_sha256"]:
                raise ValueError("mutated evaluation history")
            scores = score(tx, ty, arms)
            trial["suites"][name] = {"arms": arms, "scores": scores}
            print(seed, name, {k: v["exact"] for k, v in scores.items()}, flush=True)
        report["runs"].append(trial)
    return report


def verify(report):
    """Regenerate every score and intervention count without fitting a model."""
    data = evaluation()
    if any(report[k] != v for k, v in metadata(data).items()):
        raise ValueError("different training budget or evaluation suite")
    for seed, trial in zip(mr.TRAIN_SEEDS, report["runs"], strict=True):
        train, _ = mr.episodes(np.random.default_rng(seed), mr.TRAIN_PAIRS, 56)
        if trial["seed"] != seed or trial["train_sha256"] != mr.digest(train):
            raise ValueError("different training data")
        if set(trial["suites"]) != set(SUITES):
            raise ValueError("different test groups")
        for name, (x, y) in data.items():
            result = trial["suites"][name]
            arms = result["arms"]
            if set(arms) != set(ARMS) or score(x, y, arms) != result["scores"]:
                raise ValueError("different decisions or scores")
            # The selected cases each form one nested chain per trajectory.
            depth = {"twice": 1, "nested2": 2, "nested3": 3}[name]
            for k, a in arms.items():
                evicted = (depth - 1) * len(x) if k == "one_parent" else 0
                replaced = len(x) if k == "first_as_revise" else 0
                peak = 1 if k == "one_parent" else depth - int(k == "first_as_revise")
                if (
                    a["evicted"],
                    a["replaced"],
                    a["empty_returns"],
                    a["max_depth"],
                ) != (evicted, replaced, evicted + replaced, peak):
                    raise ValueError("intervention count mismatch")
            if depth == 1 and arms["full"] != arms["one_parent"]:
                raise ValueError("the one-level control should be identical")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "resume_stress.json")
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify is not None:
        verify(json.loads(args.verify.read_text(encoding="utf8")))
        print("Verified stored scores and intervention counts")
        return
    report = run()
    verify(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
