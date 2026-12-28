"""Rescore saved public holdout predictions without PyTorch, checkpoints or raw observations."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from tools.desktop_eval_capture import evaluator_hashes
from tools.desktop_eval_data import COMMITMENT, action_baselines, video_baselines
from tools.desktop_eval_metrics import (
    Cluster, NAMES, action_rows, detail, intervals, video_rows,
)
from tools.desktop_eval_protocol import (
    AGENT, BUNDLES, CLASSES, KEYS, MODES, PROTOCOL, SEEDS, SIZES, VIDEO,
    check, read, sha, write,
)


def verified_assets(run):
    seal = read(run / "seal.json")
    audit = read(run / "audit.json")
    log = read(run / "receipt.json")
    check(sha(run / "seal.json") == audit["seal"] == log["seal"]
          and sha(run / "audit.json") == log["audit"], "receipt mismatch")
    check(seal["registration"] == COMMITMENT == audit["registration"]
          and set(seal["models"]) == set(KEYS), "changed registration")
    check(seal["tools"] == evaluator_hashes(), "evaluation code changed")
    expected = {f"{key}-{name}.npz" for key in KEYS for name in BUNDLES}
    check(set(log["files"]) == expected, "incomplete predictions")
    for name in BUNDLES:
        check(sha(run / f"{name}-reference.npz") == audit[name]["reference"], "reference mismatch")
    return audit, log


def classification(z, mode, n):
    scores, point = z[f"{mode}/logits"], z[f"{mode}/point"]
    k, offset = z[f"{mode}/cell"], z[f"{mode}/offset"]
    check(scores.shape == (n, len(CLASSES)) and np.isfinite(scores).all(), "bad action logits")
    check(point.shape == offset.shape == (n, 2) and np.max(np.abs(offset)) <= .5, "subcell error")
    check(k.shape == (n,) and np.issubdtype(k.dtype, np.integer)
          and (k >= 0).all() and (k < 28 * 48).all(), "invalid selected cell")
    decoded = (np.column_stack((k % 48, k // 48)) + .5 + offset) / [48., 28.]
    check(np.allclose(decoded, point, atol=2e-7, rtol=0), "subcell decoding mismatch")
    return scores.argmax(1), point


def predictions(path, ref, kind):
    with np.load(path, allow_pickle=False) as z:
        check(np.array_equal(z["index"], ref["index"]), "unpaired rows")
        if kind == "agentnet":
            for mode in AGENT:
                action, point = classification(z, mode, len(ref["index"]))
                yield mode, action_rows(ref, action, point), action
        else:
            for mode in VIDEO:
                yield mode, video_rows(ref, z[f"{mode}/change"]), None


def baseline_rows(kind, ref):
    if kind == "agentnet":
        for name, action, point in action_baselines(ref):
            yield name, action_rows(ref, action, point), action
    else:
        for name, pred in video_baselines(ref):
            yield name, video_rows(ref, pred), None


def paired_subsets(kind, ref):
    all_rows = np.ones(len(ref["index"]), dtype=bool)
    masks = {"all": all_rows}
    comparisons = {}
    if kind == "agentnet":
        masks.update(previous=ref["has_previous"], visible=ref["instruction"],
                     prefix=ref["has_prefix"])
        # Full and perturbed forward passes use exactly the same rows.
        comparisons = {"previous": ("stale", "no_previous"),
                       "visible": ("shuffle",), "prefix": ("no_history",)}
    return masks, comparisons


def score_kind(run, kind, receipt):
    with np.load(run / f"{kind}-reference.npz", allow_pickle=False) as z:
        ref = {k: z[k] for k in z.files}
    masks, subsets = paired_subsets(kind, ref)
    boot = {k: Cluster(kind, ref["group"][mask]) for k, mask in masks.items()}
    modes = AGENT if kind == "agentnet" else VIDEO
    cohorts, contrasts, by_run, base, base_draws = {}, {}, {}, {}, {}
    full = masks["all"]
    for name, values, actions in baseline_rows(kind, ref):
        d = boot["all"].score(values)
        base_draws[name] = d
        base[name] = dict(interval=intervals(kind, d), **detail(kind, ref, values, full, actions))
    draws = {}
    for size in SIZES:
        for arm in MODES:
            group = size + "-" + arm
            repeats = []
            for seed in SEEDS:
                key = f"desktop-v1-{seed}-{size}-{arm}"
                filename = f"{key}-{kind}.npz"
                check(sha(run / filename) == receipt["files"][filename], "prediction checksum")
                per_seed, data = {}, {}
                for mode, values, actions in predictions(run / filename, ref, kind):
                    mask = masks["previous"] if mode == "stale" else full
                    per_seed[mode] = detail(kind, ref, values, mask, actions)
                    if mode != "stale":
                        data[mode] = boot["all"].score(values)
                    for slice_name, controls in subsets.items():
                        if mode == "full" or mode in controls:
                            name = mode + "/" + slice_name
                            data[name] = boot[slice_name].score(values[masks[slice_name]])
                by_run[key] = per_seed
                repeats.append(data)
            mean = {k: np.mean([data[k] for data in repeats], axis=0) for k in repeats[0]}
            draws[group] = mean
            cohorts[group] = {k: intervals(kind, d) for k, d in mean.items()}
            for name, ref_draws in base_draws.items():
                contrasts[group + "/minus-" + name] = intervals(kind, mean["full"] - ref_draws)
            for mode in modes:
                if mode not in ("full", "stale"):
                    contrasts[group + "/full-minus-" + mode] = intervals(
                        kind, mean["full"] - mean[mode])
            for slice_name, controls in subsets.items():
                for mode in controls:
                    key = f"{group}/full-minus-{mode}/{slice_name}"
                    delta = mean["full/" + slice_name] - mean[mode + "/" + slice_name]
                    contrasts[key] = intervals(kind, delta)
    pairs = [(s + "-mixed", s + "-plain") for s in SIZES]
    pairs.extend((b + "-" + m, a + "-" + m) for a, b in zip(SIZES[:-1], SIZES[1:], strict=True)
                 for m in MODES)
    for left, right in pairs:
        contrasts[left + "-minus-" + right] = intervals(
            kind, draws[left]["full"] - draws[right]["full"])
    return dict(groups=len(boot["all"].ids), sources=len(np.unique(ref["source"])),
                baselines=base, by_run=by_run, cohorts=cohorts, paired=contrasts)


def export_table(kind, folder, results):
    with (folder / f"{kind}.csv").open("x", encoding="utf-8-sig", newline="") as f:
        fields = ["run", "mode", "slice", "n", "eligible", *NAMES[kind]]
        csvout = csv.DictWriter(f, fieldnames=fields)
        csvout.writeheader()
        for key, modes in {**results["by_run"], "baseline": results["baselines"]}.items():
            for mode, summary in modes.items():
                records = dict(all=summary["all"], **summary["slices"])
                for index, score in summary.get("recordings", {}).items():
                    records["recording/" + index + "/" + score["app"]] = {
                        k: v for k, v in score.items() if k != "app"}
                for name, row in records.items():
                    csvout.writerow({"run": key, "mode": mode, "slice": name, **row})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    audit, log = verified_assets(args.run)
    out = args.out or args.run / "scores"
    out.mkdir(exist_ok=False)
    result = dict(seal=audit["seal"], receipt=sha(args.run / "receipt.json"),
                  statistics=PROTOCOL["statistics"], label_order=list(CLASSES))
    for kind in BUNDLES:
        result[kind] = score_kind(args.run, kind, log)
        export_table(kind, out, result[kind])
        print(kind, "components", result[kind]["groups"], flush=True)
    write(out / "summary.json", result)
    digests = {k: sha(out / k) for k in ("summary.json", "agentnet.csv", "video.csv")}
    write(out / "checksums.json", digests)
    print(digests)


if __name__ == "__main__":
    main()
