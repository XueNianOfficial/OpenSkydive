"""Exploratory paired episode counts on repeated V2 development layouts."""
import argparse
from pathlib import Path

import numpy as np

from openskydive.stream_clock.evaluate import development_plan, episode_scores, rollout
from tools.stream_clock_report import aggregate, check, checked_registration, read, save, sha

# Effects are listed as left minus right. First-eligible release is an outcome,
# not an independent test; the same held-out development episodes are reused.
CONTRASTS = (("integral", "no_integral"), ("attention_integral", "attention"),
             ("integral", "no_clock"), ("integral", "no_aux"), ("integral", "no_digits"),
             ("attention", "no_integral"), ("attention_integral", "integral"))


def masks(root, run, plan, mode):
    prefix = "guard_" if mode == "guard" else "raw_"
    with np.load(root / run["key"] / "dev-rollouts.npz", allow_pickle=False) as trace:
        raw, target = trace[prefix + "raw_action"], trace[prefix + "target"]

    def predict(rgb, text, dt, prev, state):
        t = state or 0
        return np.maximum(raw[:, t], 0), target[:, t], t + 1

    scores = episode_scores(plan, rollout(plan, predict, guard=mode == "guard"))
    timed = scores["timed_release"]
    return dict(success=scores["success"], timed_success=scores["success"][timed],
                timed_first=(scores["success"] & scores["first_eligible"])[timed],
                no_early=(~scores["too_early"])[timed])


def paired(left, right):
    a, b = np.asarray(left, dtype=bool), np.asarray(right, dtype=bool)
    check(a.shape == b.shape and a.ndim == 2, "paired result shape")
    return dict(left_only=int((a & ~b).sum()), right_only=int((~a & b).sum()),
                both=int((a & b).sum()), neither=int((~a & ~b).sum()),
                delta_counts_by_seed=(a.sum(1)-b.sum(1)).tolist(),
                delta_pp=100.*float(a.mean()-b.mean()),
                n_layout_rows=a.shape[1], n_seeds=a.shape[0])


def compare(root, runs, seeds):
    plan = development_plan()
    flags = {(r["seed"], r["variant"], mode): masks(root, r, plan, mode)
             for r in runs for mode in ("dev", "guard")}

    def contrast(a, b, first="dev", second="dev"):
        x = [flags[(s, a, first)] for s in seeds]
        y = [flags[(s, b, second)] for s in seeds]
        return {key: paired([v[key] for v in x], [v[key] for v in y]) for key in x[0]}

    return dict(structure={f"{a}-{b}": contrast(a, b) for a, b in CONTRASTS},
                guard={v: contrast(v, v, "guard", "dev") for v in sorted({r["variant"] for r in runs})})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "report", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    spec, _ = checked_registration(args.root)
    result = aggregate(args.root)
    check(result == read(args.report), "training report changed")
    rows = compare(args.root, result["runs"], spec["seeds"])
    save(args.out, dict(report=sha(args.report), **rows,
                        note="Exploratory paired row counts, not independent observations. "
                             "Same development schedules for all training seeds. "
                             "No-early alone can include failures to release."))
    for key, row in rows["structure"].items():
        print(key, row["success"]["delta_counts_by_seed"], row["timed_first"]["delta_counts_by_seed"])
    print(sha(args.out))


if __name__ == "__main__":
    main()
