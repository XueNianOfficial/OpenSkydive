"""Post-fit numerical checks using fabricated sensor bins only. No scene data."""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from .pace import FITTED, HISTORY, LEFT, RIGHT, WINDOW, Pace, evaluate, load_pace, utility


def numerical_checks(bundle):
    """Cover even unreachable observations. These are numerical tests, not tasks."""
    grid = np.array(list(product((0, 1), range(-5, 6), range(-5, 6), range(HISTORY+1))), np.int8)
    obs, counts = grid[:, :3], grid[:, 3]
    report = {}
    for policy in (*FITTED, "table"):
        switched, at_rest = [], {}
        for tick in range(WINDOW):
            values = evaluate(bundle, policy, tick, obs, counts)
            one = np.concatenate([evaluate(bundle, policy, tick, obs[j:j+1], counts[j:j+1])
                                  for j in range(len(grid))])
            if not np.array_equal(one, values):
                raise AssertionError("Batch-dependent outcome estimate")
            reshaped = values.reshape(-1, HISTORY+1, 2, 3)
            if policy == "no_history" and not (reshaped == reshaped[:, :1]).all():
                raise AssertionError("History entered the no_history ablation")
            q = utility(values, tick)
            veto = (q[:, 1] > q[:, 0]).reshape(-1, HISTORY+1)
            switched.append(int((veto != veto[:, :1]).any(-1).sum()))
            # Conditional probes, with zero displacement through the current tick.
            for changed in (0, 1):
                index = (obs[:, 0] == changed) & (obs[:, 1:] == 0).all(1)
                at_rest.setdefault(str(changed), []).append(
                    "".join("W" if deny else "G" for deny in (q[index, 1] > q[index, 0]))
                )
        report[policy] = dict(
            compared_rows=len(grid)*WINDOW, history_changes_by_tick=switched,
            bins_per_tick=len(grid)//(HISTORY+1), zero_displacement=at_rest,
            entries=int(bundle["table"].size if policy == "table" else
                        sum(x.size for k, x in bundle.items() if k.startswith(policy+"."))),
        )
    return report


def measure_steps(bundle, policy, batch, repeats=256):
    """Time active veto steps only. Excludes gate construction and other processors."""
    counts = np.arange(batch) % (HISTORY+1)
    history = np.arange(HISTORY)[None, :] < counts[:, None]
    sensor = np.zeros((batch, 13), np.float32)
    sensor[:, 7] = 1
    view = SimpleNamespace(logits=np.zeros((batch, 2, 2), np.float32), last_sensors=sensor,
                           issued=SimpleNamespace(offset=np.zeros(batch, np.int64)))
    guarded = np.where(np.arange(batch) % 2 == 0, LEFT, RIGHT)
    times = []
    for i in range(32 + repeats):
        actor = Pace(policy, history, batch, bundle)
        for t in range(WINDOW):
            start = perf_counter_ns()
            actor.step(t, view, guarded, False)
            elapsed = perf_counter_ns() - start
            if i >= 32:
                times.append(elapsed/1e3)
    return dict(n=len(times), median_us=float(np.median(times)), p95_us=float(np.percentile(times, 95)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/tempo/pace"))
    args = parser.parse_args()
    training = json.loads((args.root/"training.json").read_text(encoding="utf8"))
    report = {}
    for i, model in enumerate(training["models"]):
        seed = model["seed"]
        weights = load_pace(args.root/f"{seed}.npz")
        report[seed] = dict(numerical=numerical_checks(weights))
        if i == 0:
            report[seed]["timing"] = {
                name: {n: measure_steps(weights, name, n) for n in (1, 8)}
                for name in ("p3", "rule", "table", *FITTED)
            }
        print(f"{seed} passed", flush=True)
    (args.root/"audit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
