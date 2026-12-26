"""Offline Flow comparison of local visual evidence and first-frame memory."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from . import OUT
from . import affordance_bank as bank
from . import affordance_model as am
from . import evidence as ev

ORIGINAL = ev.DATA / "reader_bank.json"
SCENARIOS = (*am.STYLES, "cold")


def controls(shift):
    old = json.loads(ORIGINAL.read_bytes())
    new = json.loads(shift.read_bytes())
    if any(new[k] != old[k] for k in ("seeds", "windows", "targets", "reader_sha256")):
        raise ValueError("different layout or Reader")
    scores = ev.arrays(old)
    cuts = ev.calibrate(scores)[:, None, None]
    for key in ("drift", "faint"):
        a = np.asarray(new["banks"][key]["scores"])
        if a.shape != (32, 16, 4) or not np.all((0 <= a) & (a <= 1)):
            raise ValueError("invalid challenge scores")
        scores[key] = a
    scores["cold"] = scores["unseen_disabled"]
    return {k: {"reader": v >= 0.5, "calibrated": v >= cuts} for k, v in scores.items()}


def histories():
    x, y = ev.resume.evaluation()["occluded"]
    if not np.all(x[:, 0, :4] == 1):
        raise ValueError("expected fully visible start")
    a, b = x.copy(), y.copy()
    a[:, 0, :4] = 0
    b[:, 0] = 0
    return {"warm": (x, y), "cold": (a, b)}


def stream(x, scenario, tables, rule):
    observed = ev.render_history(x, tables[scenario][rule])
    # The display shift occurs after frame zero. Never read a future frame
    # to initialize a reference, even if the trajectory starts disabled.
    if scenario in ("drift", "faint"):
        observed[:, 0] = ev.render_history(x[:, :1], tables["opaque"][rule])[:, 0]
    return observed


def pack(bits):
    return np.packbits(bits).tobytes().hex()


def unpack(value):
    raw = np.frombuffer(bytes.fromhex(value), np.uint8)
    if raw.size != 256:
        raise ValueError("invalid bit table")
    return np.unpackbits(raw).reshape(32, 16, 4).astype(bool)


def metrics(x, y, obs, table, actions):
    counts = ev.assess(x, y, obs, actions)["raw"]
    return {
        "false_enabled": int((table & ~ev.MASKS).sum()),
        "false_hidden": int((~table & ev.MASKS).sum()),
        "first_frame_false": int(((actions[:, 0] != 0) & (y[:, 0] == 0)).sum()),
        **counts,
    }


def run(shift):
    from . import affordance_shift

    torch.set_num_threads(1)
    base = controls(shift)
    patches = {**bank.load(ORIGINAL), **affordance_shift.load(shift)}
    suites = histories()
    report = {"bank": ev.digest(ORIGINAL), "shift": ev.digest(shift), "runs": []}
    for seed in ev.mr.TRAIN_SEEDS:
        model = ev.policy.fit(seed, True)
        tables, cuts = am.crossfit(patches, seed)
        trial = {"seed": seed, "distance_cutoffs": cuts, "results": {}}
        report["runs"].append(trial)
        for name in SCENARIOS:
            tables[name].update(base[name])
            tables[name]["fused"] = tables[name]["reader"] & tables[name]["paired"]
        for name in SCENARIOS:
            x, y = suites["cold" if name == "cold" else "warm"]
            group = {}
            for rule in am.RULES:
                table = tables[name][rule]
                obs = stream(x, name, tables, rule)
                actions = ev.infer(model, obs)
                group[rule] = {
                    "bits": pack(table),
                    "proposals": ev.mr.codes(actions),
                    "metrics": metrics(x, y, obs, table, actions),
                }
            trial["results"][name] = group
            print(
                seed, name, [g["metrics"]["exact"] for g in group.values()], flush=True
            )
    return report


def verify(report, shift):
    if report["bank"] != ev.digest(ORIGINAL) or report["shift"] != ev.digest(shift):
        raise ValueError("bank digest mismatch")
    base = controls(shift)
    suites = histories()
    with gzip.open(ev.DATA / "evidence.json.gz", "rt") as fin:
        older = json.load(fin)["runs"][1::2]
    distance_control = None
    for seed, trial, prior in zip(
        ev.mr.TRAIN_SEEDS, report["runs"], older, strict=True
    ):
        results = trial["results"]
        if (
            trial["seed"] != seed
            or prior["seed"] != seed
            or set(results) != set(SCENARIOS)
        ):
            raise ValueError("unmatched scenario")
        tables = {
            k: {r: unpack(row["bits"]) for r, row in group.items()}
            for k, group in results.items()
        }
        cutoffs = trial["distance_cutoffs"]
        if len(cutoffs) != 2 or not all(0 <= d <= 1 for d in cutoffs):
            raise ValueError("invalid distance cutoffs")
        reference = (cutoffs, [results[k]["distance"]["bits"] for k in SCENARIOS])
        if distance_control is not None and distance_control != reference:
            raise ValueError("distance control differs across seeds")
        distance_control = reference
        if not np.array_equal(
            tables["cold"]["single"], tables["unseen_disabled"]["single"]
        ):
            raise ValueError("single-frame head depended on initial state")
        seen = {}
        for name, group in results.items():
            x, y = suites["cold" if name == "cold" else "warm"]
            if set(group) != set(am.RULES):
                raise ValueError("unmatched rule")
            for rule, record in group.items():
                table = tables[name][rule]
                if rule in base[name] and not np.array_equal(table, base[name][rule]):
                    raise ValueError("Reader control mismatch")
                if rule == "fused" and not np.array_equal(
                    table, tables[name]["reader"] & tables[name]["paired"]
                ):
                    raise ValueError("inconsistent fusion")
                if rule in ("reader", "calibrated") and name in ev.CONDITIONS:
                    key = name + ("_raw" if rule == "reader" else "_cal")
                    if (
                        record["proposals"]
                        != prior["suites"]["occluded"][key]["predictions"]
                    ):
                        raise ValueError("did not reproduce previous study")
                obs = stream(x, name, tables, rule)
                actions = ev.control.decisions(record["proposals"])
                if record["metrics"] != metrics(x, y, obs, table, actions):
                    raise ValueError("metrics mismatch")
                for history, row in zip(obs, record["proposals"], strict=True):
                    if seen.setdefault(history.tobytes(), row) != row:
                        raise ValueError("inconsistent proposals for identical inputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shift", type=Path, default=OUT / "shift.json")
    parser.add_argument("--output", type=Path, default=OUT / "affordance.json.gz")
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        with gzip.open(args.verify, "rt") as fin:
            verify(json.load(fin), args.shift)
        print("Verified observation streams, metrics and previous Reader controls")
        return
    if args.output.resolve() in {args.shift.resolve(), ORIGINAL.resolve()}:
        parser.error("output must differ from input")
    report = run(args.shift)
    verify(report, args.shift)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, allow_nan=False, separators=(",", ":")).encode()
    args.output.write_bytes(gzip.compress(payload, mtime=0))


if __name__ == "__main__":
    main()
