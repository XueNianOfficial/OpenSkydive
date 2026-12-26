"""Flow: compare ideal availability and frozen Reader evidence on the same histories."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import OUT, resume, resume_cases, resume_model
from . import evidence_policy as policy
from . import multirate as mr
from . import multirate_control as control

DATA = Path(__file__).resolve().parents[2] / "research" / "flow"
CONDITIONS = ("opaque", "disabled", "unseen_disabled")
BITS = np.array([1, 2, 4, 8])
MASKS = (np.arange(16)[:, None] & BITS) != 0
SUITES = ("once", "twice", "dense", "nested3", "occluded")
TRAIN = ("original", "augmented")


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def arrays(bank):
    if len(set(bank["seeds"])) != 32 or len(bank["seeds"]) != 32:
        raise ValueError("layout count")
    scores = {
        name: np.asarray(bank["banks"][name]["scores"], dtype=float)
        for name in CONDITIONS
    }
    for s in scores.values():
        if s.shape != (32, 16, 4) or not np.all((0 <= s) & (s <= 1)):
            raise ValueError("invalid observation table")
    return scores


def threshold(x, y):
    """Single score stump. Minimize bit errors, preferring fewer false enables."""
    s = x.ravel()
    labels = y.ravel()
    if not len(s) or len(labels) != len(s) or labels.dtype != bool:
        raise ValueError("training bits")
    # Sort descending. Only admit whole groups of equal scores, or none.
    order = np.argsort(-s, kind="stable")
    a = s[order]
    correct = labels[order].cumsum()
    count = np.flatnonzero(np.r_[a[:-1] != a[1:], True]) + 1
    gains = 2 * correct[count - 1] - count
    best = int(np.argmax(np.r_[0, gains]))
    return float(a[count[best - 1] - 1]) if best else 2.0


def calibrate(scores):
    # Both appearances and all 16 masks of a layout stay on one side.
    # The third appearance is excluded from both training folds.
    banks = np.stack([scores[k] for k in ("opaque", "disabled")])
    cutoffs = []
    for i in range(2):
        train = banks[:, 16 * (1 - i) : 16 * (2 - i)]
        cutoffs.append(threshold(train, np.broadcast_to(MASKS, train.shape)))
    return np.repeat(cutoffs, 16)


def channels(bank):
    scores = arrays(bank)
    thresholds = calibrate(scores)
    truth = np.broadcast_to(MASKS, (32, 16, 4))
    channels = {"ideal": truth}
    diagnostics = {}
    for name, s in scores.items():
        for rule, limits in (("raw", 0.5), ("cal", thresholds[:, None, None])):
            k = f"{name}_{rule}"
            bits = s >= limits
            channels[k] = bits
            diagnostics[k] = {
                "false_enabled": int((bits & ~truth).sum()),
                "false_hidden": int((~bits & truth).sum()),
            }
    return channels, {
        "test_fold_cutoffs": thresholds[::16].tolist(),
        "errors": diagnostics,
    }


def render_history(x, bank):
    """Select a rendered state in the simulator; emit only observed bits to the policy."""
    if len(x) != 64:
        raise ValueError("32 paired layouts required")
    masks = x[:, :, :4].astype(int) @ BITS
    observed = x.copy()
    observed[:, :, :4] = bank[(np.arange(len(x)) // 2)[:, None], masks]
    return observed


def veto(proposals, observed):
    """Wait if the selected button is absent from current evidence. No fallback action."""
    visible = np.take_along_axis(
        observed[:, :, :4], np.maximum(0, proposals - 1)[:, :, None], 2
    )[:, :, 0]
    return np.where(visible, proposals, 0)


def assess(x, y, observed, proposals):
    if proposals.shape != y.shape:
        raise ValueError("misaligned prediction")
    gated = veto(proposals, observed)
    result = {}
    for mode, outputs in (("raw", proposals), ("veto", gated)):
        s = resume_cases.score(x, y, outputs)
        result[mode] = {
            k: s[k]
            for k in (
                "exact",
                "false_actions",
                "missed_actions",
                "wrong_target",
                "correct_frames",
                "paired_first_visible",
                "resume_correct",
                "resume_total",
                "resume_false_actions",
                "first_visible_correct",
                "first_visible_total",
            )
        }
    result["blocked"] = int((gated != proposals).sum())
    return result


def inputs(bank):
    table, diagnostics = channels(bank)
    all_cases = resume.evaluation()
    scenarios = {k: all_cases[k] for k in SUITES}
    return (
        scenarios,
        {
            k: {m: render_history(x, t) for m, t in table.items()}
            for k, (x, _) in scenarios.items()
        },
        diagnostics,
    )


@torch.inference_mode()
def infer(net, observed):
    values, index = mr.schedule(observed, "events")
    frames = torch.from_numpy(observed)
    actions = net(frames[:, :, :4], values, index).argmax(-1).numpy()
    # Compare a complete counterfactual pair with the one-frame API on each path.
    for i in (0, 1):
        agent = resume_model.ResumeStream(net)
        online = [int(agent.step(frame).argmax()) for frame in frames[i]]
        if not np.array_equal(online, actions[i]):
            raise ValueError("online replay mismatch")
    return actions


def run(bank_path):
    torch.set_num_threads(1)
    scenarios, streams, diagnostics = inputs(
        json.loads(bank_path.read_text(encoding="utf8"))
    )
    report = {"bank_sha256": digest(bank_path), "reader": diagnostics, "runs": []}
    for seed in mr.TRAIN_SEEDS:
        for arm in TRAIN:
            augmented = arm == "augmented"
            model = policy.fit(seed, augmented)
            result = {"seed": seed, "arm": arm, "suites": {}}
            for name, (x, y) in scenarios.items():
                group = {}
                for path, obs in streams[name].items():
                    outputs = infer(model, obs)
                    group[path] = {
                        "predictions": mr.codes(outputs),
                        **assess(x, y, obs, outputs),
                    }
                result["suites"][name] = group
            report["runs"].append(result)
            print(seed, arm, [v["raw"]["exact"] for v in group.values()], flush=True)
    return report


def verify(report, bank_path):
    if digest(bank_path) != report["bank_sha256"]:
        raise ValueError("observation bank changed")
    scenarios, streams, diagnostics = inputs(
        json.loads(bank_path.read_text(encoding="utf8"))
    )
    if report["reader"] != diagnostics:
        raise ValueError("different calibration")
    prior = json.loads((DATA / "resume.json").read_text(encoding="utf8"))
    trials = [(i, k) for i in range(len(mr.TRAIN_SEEDS)) for k in TRAIN]
    for trial, (i, arm) in zip(report["runs"], trials, strict=True):
        if (
            trial["seed"] != mr.TRAIN_SEEDS[i]
            or trial["arm"] != arm
            or set(trial["suites"]) != set(scenarios)
        ):
            raise ValueError("unmatched run")
        for name, (x, y) in scenarios.items():
            group = trial["suites"][name]
            if set(group) != set(streams[name]):
                raise ValueError("missing observation channel")
            if arm == "original":
                base = prior["runs"][i]["suites"][name]["arms"]["stack"]["outputs"]
                if base != group["ideal"]["predictions"]:
                    raise ValueError("baseline did not reproduce")
            seen = {}
            for key, obs in streams[name].items():
                row = group[key]
                decisions = control.decisions(row["predictions"])
                result = assess(x, y, obs, decisions)
                if any(row[k] != v for k, v in result.items()):
                    raise ValueError("inconsistent actions or counts")
                for history, actions in zip(obs, decisions, strict=True):
                    record = actions.tobytes()
                    if seen.setdefault(history.tobytes(), record) != record:
                        raise ValueError("different decisions on identical observations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=OUT / "reader_bank.json")
    parser.add_argument("--output", type=Path, default=OUT / "evidence.json.gz")
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        with gzip.open(args.verify, "rt", encoding="utf-8") as f:
            verify(json.load(f), args.bank)
        print("Verified decision streams, calibration, and baseline")
        return
    if args.output.resolve() == args.bank.resolve():
        parser.error("output must differ from input")
    report = run(args.bank)
    verify(report, args.bank)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, allow_nan=False, separators=(",", ":")).encode()
    args.output.write_bytes(gzip.compress(payload, mtime=0))


if __name__ == "__main__":
    main()
