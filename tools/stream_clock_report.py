"""Audit V2 training outputs, paired data streams and captured development trajectories."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from openskydive.stream_clock.evaluate import development_plan, rollout, summarize
from tools.stream_policy_report import check, read, sha

REGISTRATION = "9cc552e5b2d743da0628f2da989aaedd1ff6bca73e6c07a7b623bf9916491351"
MARKS = [100, 250, 500, 750, 1000]


def save(path, data):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def verify_trace(archive, plan, guarded, expected):
    """Independently replay stored proposals, including interventions and app outcomes."""
    prefix = "guard_" if guarded else "raw_"
    saved = {k[len(prefix):]: archive[k] for k in archive.files if k.startswith(prefix)}

    def recorded(rgb, text, dt, prev, state):
        tick = state or 0
        if tick:
            last = saved["action"][:, tick-1]
            live = saved["action"][:, tick] >= 0
            check(np.array_equal(prev[live], last[live]), "executed feedback")
        return np.maximum(saved["raw_action"][:, tick], 0), saved["target"][:, tick], tick+1

    observed = rollout(plan, recorded, guard=guarded)
    for k, array in saved.items():
        check(np.array_equal(array, observed[k]), "inconsistent trace " + prefix + k)
    reproduced = dict(split="dev", guard=guarded, **summarize(plan, observed))
    check(reproduced == expected, "inconsistent metrics " + prefix)


def checked_registration(root):
    check(sha(root / "formal-v2.json") == REGISTRATION, "registration hash mismatch")
    spec = read(root / "formal-v2.json")
    check(sha(root / "source-v2.json") == spec["source_manifest"], "source hash mismatch")
    lock = read(root / "source-v2.json")
    src = Path(__file__).resolve().parents[1] / "openskydive"
    snapshot = {p.relative_to(src).as_posix(): sha(p) for d in ("stream_clock", "stream_policy")
                for p in sorted((src / d).glob("*.py"))}
    check(lock == snapshot, "model package changed")
    return spec, lock


def audit(root, spec, lock, seed, variant, plan):
    key = f"v2-{seed}-{variant}"
    folder = root / key
    config = read(folder / "run.json")
    result = read(folder / "result.json")
    status = read(root / (key + ".exit.json"))
    check(status["code"] == 0 and status["eligible"] and result["complete"] and
          status["seed"] == seed and status["variant"] == variant and
          result["stop_reason"] is None, key + " did not complete")
    check(config["hashes"] == lock and config["training_split"] == "train" and
          config["development_split"] == "dev" and config["parameters"] ==
          spec["parameter_counts"][variant], key + " configuration")
    expected = dict(variant=variant, seed=seed, device="cuda:0", dev_seed=spec["development"]["seed"],
                    dev_cells=spec["development"]["n_per_cell"])
    for k in ("batch", "steps", "lr", "warmup", "save_every", "report"):
        expected[k] = spec[k]
    check(all(config["arguments"][k] == v for k, v in expected.items()), key + " budget")
    for filename, field in (("run.json", "manifest"), ("curve.jsonl", "curve_sha256"),
                            ("dev-rollouts.npz", "dev_trace_sha256")):
        check(result[field] == sha(folder / filename), key + " " + filename)
    events = [json.loads(line) for line in (folder / "curve.jsonl").read_text("utf8").splitlines()]
    by_phase = {phase: [x for x in events if x["phase"] == phase]
                for phase in ("train", "dev", "guard_dev", "saved")}
    versions = result["model_hashes"]
    for name, rows, marks in (("checkpoints", versions, MARKS), ("dev", by_phase["dev"], [0, *MARKS]),
                              ("guard", by_phase["guard_dev"], [1000]),
                              ("saved", by_phase["saved"], MARKS)):
        check([x["step"] for x in rows] == marks, key + " " + name)
    for record, dev, saved in zip(versions, by_phase["dev"][1:], by_phase["saved"], strict=True):
        path = folder / f"step-{record['step']:06}.pt"
        check(record["file"] == saved["file"] == path.name and
              record["sha256"] == saved["sha256"] == sha(path) and
              record["bytes"] == saved["bytes"] == path.stat().st_size and
              record["dev"] == dev["dev"], key + " checkpoint")
    last = versions[-1]
    check(status["sha256"] == last["sha256"] and last["guard"] == by_phase["guard_dev"][0]["dev"],
          key + " final result")
    with np.load(folder / "dev-rollouts.npz", allow_pickle=False) as archive:
        verify_trace(archive, plan, False, last["dev"])
        verify_trace(archive, plan, True, last["guard"])
    previous, total_ms = 0, 0.
    train = by_phase["train"]
    for row in train:
        check(row["step"] > previous and row["trajectories"] == row["step"] * spec["batch"]
              and all(math.isfinite(x) for x in row.values() if isinstance(x, float)),
              key + " incomplete or non-finite training")
        total_ms += (row["step"] - previous) * row["update_ms"]
        previous = row["step"]
    data_counts = result["per_task_duration"]
    check(previous == spec["steps"] and sum(sum(v.values()) for v in data_counts.values())
          == spec["batch"] * previous, key + " training size")
    for field in ("schedule_sha256", "valid_frames", "padded_frames"):
        check(train[-1][field] == result[field], key + " " + field)
    start, stop = map(datetime.fromisoformat, (status["start"], status["end"]))
    return dict(key=key, seed=seed, variant=variant, parameters=config["parameters"],
                sha256=last["sha256"], file=last["file"], manifest=result["manifest"],
                curve_sha256=result["curve_sha256"], trace_sha256=result["dev_trace_sha256"],
                dev=last["dev"], guard=last["guard"], counts=data_counts,
                schedule_sha256=result["schedule_sha256"], valid_frames=result["valid_frames"],
                padded_frames=result["padded_frames"], mean_step_ms=total_ms / previous,
                final_window_loss=train[-1]["loss"],
                final_window_request_mae=train[-1]["request_ms_mae"],
                final_window_elapsed_mae=train[-1]["elapsed_ms_mae"],
                final_window_remaining_mae=train[-1]["remaining_ms_mae"],
                wall_sec=(stop-start).total_seconds(), peak_mib=train[-1]["peak_allocated_mib"],
                reserved_mib=train[-1]["peak_reserved_mib"],
                dev_success=[r["dev"]["success"] for r in by_phase["dev"]])


def group_stats(group, mode):
    scores = [x[mode] for x in group]
    rates = [s["rate"] for s in scores]
    keys = ("success", "too_early", "wrong_accept", "premature_cancel", "stale_move",
            "residual_held", "timeout", "pause_violation", "blocked_frames", "intervened")
    totals = {k: sum(s[k] for s in scores) for k in keys}
    timed = {k: sum(s["timed"][k] for s in scores)
             for k in ("n", "success", "too_early", "first_eligible", "delayed", "extra_frames")}
    by_duration = {k: [s["by_duration"][k]["success"] for s in scores]
                   for k in scores[0]["by_duration"]}
    return dict(rate=mean(rates), training_seed_std=stdev(rates), by_duration=by_duration,
                successes=[s["success"] for s in scores], totals=totals, timed=timed)


def aggregate(root):
    spec, lock = checked_registration(root)
    plan = development_plan(spec["development"]["n_per_cell"], spec["development"]["seed"])
    models, paired = [], {}
    for seed in spec["seeds"]:
        runs = [audit(root, spec, lock, seed, v, plan) for v in spec["orders"][str(seed)]]
        for field in ("valid_frames", "padded_frames", "schedule_sha256", "counts"):
            check(all(r[field] == runs[0][field] for r in runs), f"unpaired {seed} {field}")
        paired[str(seed)] = {k: runs[0][k] for k in ("valid_frames", "padded_frames", "schedule_sha256")}
        models += runs
    check(len({m["sha256"] for m in models}) == len(models) == 21, "duplicate or missing weights")
    summary = {}
    for v in spec["variants"]:
        group = [m for m in models if m["variant"] == v]
        summary[v] = dict(dev=group_stats(group, "dev"), guard=group_stats(group, "guard"),
                          parameters=group[0]["parameters"],
                          mean_step_ms=mean(m["mean_step_ms"] for m in group))
    return dict(schema=2, registration=REGISTRATION, source=lock, runs=models,
                summary=summary, paired=paired, n_dev_per_model=len(plan),
                total_train_trajectories=len(models) * spec["steps"] * spec["batch"],
                total_valid_frames=sum(m["valid_frames"] for m in models),
                total_padded_frames=sum(m["padded_frames"] for m in models),
                training_wall_sec=sum(m["wall_sec"] for m in models),
                note="Repeated development episodes, NOT independent samples. Seed spread is training "
                     "variation. Guarded episodes are rerun from the start. Error categories overlap.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    report = aggregate(args.root)
    save(args.out, report)
    for v, row in report["summary"].items():
        print(v, row["dev"]["successes"], row["guard"]["successes"], row["dev"]["timed"])
    print(sha(args.out))


if __name__ == "__main__":
    main()
