"""Audit sealed training outputs and summarize repeated development evaluations."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

REGISTRATION = "fdedd9be262434e0c115987675333c102d8f601448e0620063297c887ced79fe"
TASKS = ("stable", "swap", "revise", "invalid", "stop", "resume", "timed", "occlude")
FAILURES = ("bad_release", "wrong_accept", "stale_move", "premature_cancel", "pause_violation",
            "residual_held", "timeout", "invalid_down", "too_early")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit(root, spec, lock, variant, seed):
    key = f"v1-{seed}-{variant}"
    path = root / key
    end = read(root / (key + ".exit.json"))
    config, result = read(path / "run.json"), read(path / "result.json")
    args = config["arguments"]
    expected = dict(variant=variant, seed=seed, batch=spec["batch"], lr=spec["learning_rate"],
                    steps=spec["steps"], warmup=spec["warmup"], save_every=spec["save"],
                    dev_seed=123, dev_n=32, bf16=False, device="cuda:0", report=100)
    check(all(args[k] == v for k, v in expected.items()), key + " settings")
    check(config["hashes"] == lock and config["training_split"] == "train"
          and config["development_split"] == "dev", key + " source or split")
    check(result["complete"] and result["stop_reason"] is None and end["eligible"]
          and end["variant"] == variant and end["seed"] == seed and end["code"] == 0, key + " exit")
    check(result["manifest"] == sha(path / "run.json") and
          result["curve_sha256"] == sha(path / "curve.jsonl"), key + " logs")
    events = [json.loads(line) for line in (path / "curve.jsonl").read_text("utf8").splitlines()]
    train = [x for x in events if x["phase"] == "train"]
    dev = [x for x in events if x["phase"] == "dev"]
    saved = [x for x in events if x["phase"] == "saved"]
    versions = result["model_hashes"]
    wanted = [100, 250, 500, 750, 1000]
    for records in (versions, saved, dev[1:]):
        check([it["step"] for it in records] == wanted, key + " schedule")
    check(dev[0]["step"] == 0 and train[-1]["step"] == spec["steps"] and
          all(math.isfinite(value) for row in train for value in row.values()
              if isinstance(value, float)), key + " incomplete or non-finite")
    for mark, item, val in zip(saved, versions, dev[1:], strict=True):
        pt = path / f"step-{item['step']:06}.pt"
        check(item["file"] == mark["file"] == pt.name and
              item["bytes"] == mark["bytes"] == pt.stat().st_size and
              item["sha256"] == mark["sha256"] == sha(pt), key + " checkpoint")
        check(item["dev"] == val["dev"], key + " score changed")
    last = versions[-1]
    check(last["sha256"] == end["sha256"], key + " selected checkpoint")
    stats = last["dev"]
    by_task = stats["by_task"]
    check(set(by_task) == set(TASKS) and all(by_task[t]["n"] == 32 for t in TASKS)
          and stats["n"] == 256 and stats["split"] == "dev" and stats["seed"] == 123,
          key + " development protocol")
    for field in ("n", "success", *FAILURES):
        check(sum(row[field] for row in by_task.values()) == stats[field], key + " " + field)
    frames = [row["valid_frames"] for row in train]
    avg_ms, prev = 0., 0
    for row in train:
        check(row["step"] > prev and row["trajectories"] == row["step"] * args["batch"],
              key + " data budget")
        avg_ms += row["update_ms"] * (row["step"] - prev)
        prev = row["step"]
    start, stop = map(datetime.fromisoformat, (end["start"], end["end"]))
    return dict(key=key, seed=seed, variant=variant, sha256=last["sha256"], file=last["file"],
                parameters=config["parameters"], manifest=result["manifest"],
                curve=result["curve_sha256"], frames=frames[-1], frame_counts=frames,
                dev_success_by_step={x["step"]: x["dev"]["success"] for x in dev},
                success=stats["success"], n=stats["n"], rate=stats["rate"],
                successes={task: by_task[task]["success"] for task in TASKS},
                errors={name: stats[name] for name in FAILURES},
                step_ms=avg_ms / prev, wall_s=(stop-start).total_seconds(),
                peak_allocated_mib=max(x["peak_allocated_mb"] for x in train),
                peak_reserved_mib=max(x["peak_reserved_mb"] for x in train),
                final_window_train_loss=train[-1]["loss"])


def aggregate(root):
    check(sha(root / "formal-v1.json") == REGISTRATION, "registration hash")
    spec = read(root / "formal-v1.json")
    check(sha(root / "source-v1.json") == spec["source_manifest"], "source lock")
    lock = read(root / "source-v1.json")
    models = [audit(root, spec, lock, v, seed)
              for seed in spec["seeds"] for v in spec["variants"]]
    check(len(set(m["sha256"] for m in models)) == len(models) == 15, "duplicate or missing model")
    check(max(m["parameters"] for m in models) < 1.01 * min(m["parameters"] for m in models),
          "parameter budget")
    for seed in spec["seeds"]:
        check(len({tuple(m["frame_counts"]) for m in models if m["seed"] == seed}) == 1,
              "paired streams have inconsistent lengths")
    summary = {}
    for variant in spec["variants"]:
        group = [m for m in models if m["variant"] == variant]
        rates = [m["rate"] for m in group]
        counts = Counter()
        for model in group:
            counts.update(model["errors"])
        summary[variant] = dict(parameters=group[0]["parameters"], rate=mean(rates),
                                std_across_training_seeds=stdev(rates),
                                successes=[m["success"] for m in group], errors=dict(counts),
                                task_successes={t: [m["successes"][t] for m in group] for t in TASKS},
                                mean_update_ms=mean(m["step_ms"] for m in group))
    return dict(schema=1, registration=REGISTRATION, source=lock, runs=models,
                summary=summary, paired_dev_seed=123, dev_episodes_per_model=256,
                episodes_per_model=spec["batch"] * spec["steps"],
                note="Same 256 dev schedules at every measurement. Error categories overlap. "
                     "Training update times are not decision latency.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = aggregate(args.root)
    with args.out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    for key, summary in report["summary"].items():
        print(key, summary["successes"], round(100 * summary["rate"], 3),
              summary["task_successes"]["timed"], summary["task_successes"]["resume"])
    print(sha(args.out))


if __name__ == "__main__":
    main()
