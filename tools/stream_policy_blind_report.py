"""Write private V1 human-readable tables and reproduce the observed stop failure.

This is post-hoc presentation only. All metrics come from the sealed scorer.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from tools.stream_policy_blind_score import (
    CHECK_FLAGS, EXTRA_FLAGS, MEASURES, MODES, SEEDS, VARIANTS, check, read, sha, write,
)


def rows(summary):
    for mode in MODES:
        for variant in VARIANTS:
            report = summary["modes"][mode]
            for seed in ("pooled", *SEEDS):
                entry = (report["by_variant"][variant] if seed == "pooled"
                         else report["by_seed"][f"v1-{seed}-{variant}"])
                for case, data in dict(primary=entry["primary"], **entry["cases"]).items():
                    values = {"mode": mode, "variant": variant, "seed": seed, "case": case}
                    for k in ("n", "rate", *CHECK_FLAGS, *EXTRA_FLAGS):
                        values[k] = data[k]
                    for k in MEASURES:
                        for field in ("n", "total", "mean", "median", "p95", "max"):
                            values[k + "_" + field] = data["measures"][k].get(field)
                    yield values


def case_study(run, receipt):
    plan = read(run / "plan.json")
    suspect = []
    for seed in SEEDS:
        with np.load(run / "full" / f"v1-{seed}-hybrid.npz", allow_pickle=False) as h:
            for i in np.flatnonzero(h["score_wrong_accept"]):
                if plan[i]["case"] == "stop":
                    suspect.append((seed, int(i)))
    check(len(suspect) == 1, "expected a unique V1 hybrid stop failure")
    seed, i = suspect[0]
    cases = {}
    for mode, variant in ([("full", v) for v in VARIANTS]
                          + [(m, "hybrid") for m in ("constant_dt", "delay_updates", "drop_updates")]):
        file = f"{mode}/v1-{seed}-{variant}.npz"
        check(sha(run / file) == receipt["traces"][file], file)
        with np.load(run / file, allow_pickle=False) as trace:
            h = {k: trace[k][i].tolist() for k in trace.files}
        frames = []
        for t, action in enumerate(h["action"]):
            if action < 0:
                break
            fields = {k: h[k][t] for k in ("cursor", "words", "dt", "prev", "rgb_sha", "action",
                                            "target", "action_logits", "target_logits")}
            frames.append(dict(t=t, application_ms=sum(plan[i]["dt_ms"][:t + 1]), **fields))
        cases[file] = dict(checksum=receipt["traces"][file], frames=frames, **{
            k: h[k] for k in ("down", "changed_at", "outcome", "accepted", "score_success",
                              "score_wrong_accept", "score_too_early")})
    return dict(case=i, training_id=seed, original=plan[i], modes=cases,
                action_labels=["WAIT", "MOVE", "DOWN", "UP", "CANCEL"],
                color_labels=["red", "green", "blue", "purple"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    run = args.run
    path = run / "scores/summary.json"
    check(sha(path) == read(run / "scores/checksums.json")["summary.json"], "score mismatch")
    s = read(path)
    check(s["receipt"] == sha(run / "receipt.json") and s["plan"] == sha(run / "plan.json"),
          "wrong run")
    out = run / "report"
    out.mkdir(exist_ok=False)
    with (out / "tasks.csv").open("x", encoding="utf-8-sig", newline="") as f:
        records = list(rows(s))
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    write(out / "stop-fault.json", case_study(run, read(run / "receipt.json")))
    write(out / "checksums.json", {k: sha(out / k) for k in ("tasks.csv", "stop-fault.json")})


if __name__ == "__main__":
    main()
