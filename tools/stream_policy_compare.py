"""Cross-check raw replay, model identities and batch-one timings on CPU and GPU."""
import argparse
from pathlib import Path

import numpy as np

from tools.stream_policy_bench import PHASES, describe, save, timed_stats
from tools.stream_policy_report import aggregate, check, read, sha


def audit(directory, report, device):
    info = read(directory / "measured.json")
    settings = read(directory / "settings.json")
    check(info["settings"] == settings and settings["device"] == device and
          settings["split"] == "dev" and settings["batch"] == 1 and
          settings["seed"] == 123 and settings["warmup"] == 16, "measurement settings")
    pairs = {}
    labels, timings, timed = {}, {}, {}
    for record, expected in zip(info["runs"], report["runs"], strict=True):
        key, variant = expected["key"], expected["variant"]
        check(record["model_sha256"] == expected["sha256"] and record["key"] == key
              and record["variant"] == variant and record["trace"] == key + ".npz", key)
        check(record == read(directory / (key + ".json")), key + " sidecar")
        path = directory / record["trace"]
        check(sha(path) == record["trace_sha256"], key + " trace")
        with np.load(path, allow_pickle=False) as raw:
            phases, group = raw["phases"], raw["group"]
            ns = raw["timings_ns"]
            check(tuple(phases) == PHASES and np.all(ns >= 0)
                  and np.all(ns[:, :6].sum(1) == ns[:, -1]), key + " timer")
            check(np.all(ns[:, 1:5].sum(1) == ns[:, -2]), key + " policy")
            check(np.all(ns[:, -3] == (ns[:, 2] + ns[:, 4] if device != "cpu" else 0)),
                  key + " transfer")
            check(describe(group, ns) == record["timing_ms"], key + " summary")
            check(timed_stats(record["timed"]) == record["release"], key + " timed")
            check(raw["episode_success"].sum() == record["scores"]["success"]
                  and len(raw["episode_success"]) == 256, key + " success")
            action, target = raw["action"], raw["target"]
            check(np.array_equal(raw["out_action"].argmax(-1), action) and
                  np.array_equal(raw["out_target"].argmax(-1), target), key + " logits")
            check(raw["rgb"].shape == (len(ns), 64, 96, 3), key + " rgb")
            # A target that was not used for motion has no execution semantics.
            pairs[key] = np.stack([raw["episode"], raw["tick"], action,
                                   np.where(action == 1, target, -1)], axis=-1)
            labels.setdefault(variant, []).append(group)
            timings.setdefault(variant, []).append(ns)
            timed.setdefault(variant, []).extend(record["timed"])
    for variant, pooled in info["pooled"].items():
        check(describe(np.concatenate(labels[variant]),
                       np.concatenate(timings[variant])) == pooled["timing_ms"], variant)
        check(timed_stats(timed[variant]) == pooled["release"], variant + " timing")
    return dict(report=sha(directory / "measured.json"),
                device=device, frames=sum(map(len, pairs.values())),
                episodes=len(pairs)*256, pooled=info["pooled"],
                dev_deltas={row["key"]: row["dev_delta"] for row in info["runs"]}), pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cpu", type=Path, required=True)
    p.add_argument("--gpu", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = aggregate(args.root)
    cpu, a = audit(args.cpu, report, "cpu")
    gpu, b = audit(args.gpu, report, "cuda:0")
    diff = [k for k in a if not np.array_equal(a[k], b[k])]
    save(args.out, dict(cpu=cpu, gpu=gpu, runs_with_different_executed_actions=diff))
    for data in (cpu, gpu):
        for v, val in data["pooled"].items():
            print(data["device"], v, val["timing_ms"]["all"]["loop"], val["release"])
    print("Different executed sequences:", diff)
    print(sha(args.out))


if __name__ == "__main__":
    main()
