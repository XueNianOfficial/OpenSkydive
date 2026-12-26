"""Compare event policies on held-out revision counts and depths, CPU only."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from . import OUT
from . import multirate as mr
from . import multirate_control as control
from . import resume_cases as cases
from . import resume_model as rm

REFERENCE = control.BASE.with_name("multirate_control.json")
ARMS = ("events", "stack", "disabled", "retrained")


def evaluation():
    return {"once": control.evaluation()["128"], **cases.suites()}


def train(seed, x, y):
    events = mr.fit(seed, x, y, ("events",))
    stack = rm.fit(seed, x, y, True)
    disabled = rm.ResumePolicy(False)
    disabled.load_state_dict(stack.state_dict())
    retrained = rm.fit(seed, x, y, False)
    return dict(zip(ARMS, (events, stack, disabled.eval(), retrained), strict=True))


def stream(net):
    if isinstance(net, rm.ResumePolicy):
        return rm.ResumeStream(net)
    return mr.Stream(net, "events")


@torch.inference_mode()
def predict(models, x, rotation):
    """Neither the online path nor batched validation receives targets."""
    frames = torch.from_numpy(x)
    outputs = {k: np.zeros(x.shape[:2], np.int64) for k in models}
    elapsed = {k: [] for k in models}
    for net in models.values():
        session = stream(net)
        for frame in frames[0]:
            session.step(frame)
    calls = dict.fromkeys(models, 0)

    def count(module, args, output):
        calls[current] += 1

    hooks = [m.slow.register_forward_hook(count) for m in models.values()]
    try:
        for i, sequence in enumerate(frames):
            for p in range(len(ARMS)):
                current = ARMS[(p + i + rotation) % len(ARMS)]
                session = stream(models[current])
                for t, obs in enumerate(sequence):
                    start = perf_counter_ns()
                    action = int(session.step(obs).argmax())
                    elapsed[current].append(perf_counter_ns() - start)
                    outputs[current][i, t] = action
    finally:
        for hook in hooks:
            hook.remove()
    values, index = mr.schedule(x, "events")
    result = {}
    for name, model in models.items():
        packed = model(frames[:, :, :4], values, index).argmax(-1).numpy()
        if not np.array_equal(packed, outputs[name]):
            raise ValueError(f"batched and streamed actions differ for {name}")
        expected = int(x[:, :, 8 : (12 if name == "events" else 11)].sum())
        if calls[name] != expected:
            raise ValueError("unexpected slow call count")
        result[name] = {
            "outputs": mr.codes(outputs[name]),
            "slow_calls": calls[name],
            "cpu_step_us_p50_p95": np.percentile(
                np.array(elapsed[name]) / 1e3, [50, 95]
            )
            .round(3)
            .tolist(),
        }
    return result


def paired(old, new, y):
    a = np.all(old == y, 1)
    b = np.all(new == y, 1)
    return {
        "both": int((a & b).sum()),
        "old_only": int((a & ~b).sum()),
        "stack_only": int((~a & b).sum()),
        "neither": int((~a & ~b).sum()),
    }


def score(x, y, arms):
    scores = {}
    for name in ARMS:
        pred = control.decisions(arms[name]["outputs"])
        if pred.shape != y.shape:
            raise ValueError("action grid")
        scores[name] = cases.score(x, y, pred)
    chosen = control.decisions(arms["stack"]["outputs"])
    return {
        "scores": scores,
        "paired_vs_stack": {
            k: paired(control.decisions(arms[k]["outputs"]), chosen, y)
            for k in ARMS
            if k != "stack"
        },
    }


def run():
    torch.set_num_threads(1)
    suites = evaluation()
    raw = REFERENCE.read_bytes().replace(b"\r\n", b"\n")
    reference = json.loads(raw)
    report = {
        "torch": str(torch.__version__),
        "reference_sha256": hashlib.sha256(raw).hexdigest(),
        "training": {
            "steps": mr.UPDATES,
            "batch": mr.BATCH,
            "pairs": mr.TRAIN_PAIRS,
            "frames": 56,
        },
        "evaluation": {
            k: {"observations_sha256": mr.digest(x), "truth": mr.codes(y)}
            for k, (x, y) in suites.items()
        },
        "runs": [],
    }
    for i, seed in enumerate(mr.TRAIN_SEEDS):
        x, y = mr.episodes(np.random.default_rng(seed), mr.TRAIN_PAIRS, 56)
        prior = reference["runs"][i]
        if prior["seed"] != seed or prior["train_sha256"] != mr.digest(x):
            raise ValueError("training set changed")
        print("Training", seed, flush=True)
        models = train(seed, x, y)
        sizes = {
            sum(p.numel() for p in model.parameters()) for model in models.values()
        }
        if len(sizes) != 1:
            raise ValueError("parameter count mismatch")
        trial = {
            "seed": seed,
            "train_sha256": mr.digest(x),
            "parameters": sizes.pop(),
            "suites": {},
        }
        for j, (name, (tx, ty)) in enumerate(suites.items()):
            arms = predict(models, tx, i + j)
            if name in ("once", "twice"):
                key = "128" if name == "once" else name
                if (
                    arms["events"]["outputs"]
                    != prior["suites"][key]["arms"]["events"]["outputs"]
                ):
                    raise ValueError("prior predictions did not reproduce")
            group = score(tx, ty, arms)
            print(seed, name, [group["scores"][k]["exact"] for k in ARMS], flush=True)
            trial["suites"][name] = {"arms": arms, **group}
        report["runs"].append(trial)
    return report


def verify(report):
    """Regenerate the episodes and scores. This does not attest host timings or rerun training."""
    reference = REFERENCE.read_bytes().replace(b"\r\n", b"\n")
    if report["reference_sha256"] != hashlib.sha256(reference).hexdigest():
        raise ValueError("different reference")
    prior = json.loads(reference)
    sets = evaluation()
    if set(report["evaluation"]) != set(sets) or report["training"] != {
        "steps": mr.UPDATES,
        "batch": mr.BATCH,
        "pairs": mr.TRAIN_PAIRS,
        "frames": 56,
    }:
        raise ValueError("suite or budget changed")
    for name, (x, y) in sets.items():
        if report["evaluation"][name] != {
            "observations_sha256": mr.digest(x),
            "truth": mr.codes(y),
        }:
            raise ValueError("episode mismatch")
    for trial, old, seed in zip(
        report["runs"], prior["runs"], mr.TRAIN_SEEDS, strict=True
    ):
        training, _ = mr.episodes(np.random.default_rng(seed), mr.TRAIN_PAIRS, 56)
        if (
            trial["seed"] != seed
            or old["seed"] != seed
            or trial["train_sha256"] != mr.digest(training)
            or trial["parameters"] != 7853
            or set(trial["suites"]) != set(sets)
        ):
            raise ValueError("trial metadata mismatch")
        for name, (x, y) in sets.items():
            group = trial["suites"][name]
            arms = group["arms"]
            if set(arms) != set(ARMS):
                raise ValueError("missing or duplicate arm")
            for arm, row in arms.items():
                times = row["cpu_step_us_p50_p95"]
                if not (
                    len(times) == 2
                    and 0 < times[0] <= times[1]
                    and np.isfinite(times).all()
                ):
                    raise ValueError("invalid clock")
                if row["slow_calls"] != int(
                    x[:, :, 8 : (12 if arm == "events" else 11)].sum()
                ):
                    raise ValueError("slow call mismatch")
            if name in ("once", "twice"):
                key = "128" if name == "once" else name
                if (
                    arms["events"]["outputs"]
                    != old["suites"][key]["arms"]["events"]["outputs"]
                ):
                    raise ValueError("unmatched baseline")
            rebuilt = score(x, y, arms)
            if any(group[k] != v for k, v in rebuilt.items()):
                raise ValueError("inconsistent scores")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "resume.json")
    parser.add_argument(
        "--verify", type=Path, help="Audit saved decisions without retraining"
    )
    args = parser.parse_args()
    if args.verify is not None:
        verify(json.loads(args.verify.read_text(encoding="utf8")))
        print("Verified saved decisions, baseline and paired scores")
        return
    if args.output.resolve() in (REFERENCE.resolve(), control.BASE.resolve()):
        parser.error("cannot overwrite baseline archives")
    result = run()
    verify(result)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
