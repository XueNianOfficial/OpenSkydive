"""Post-training development-only time-readout diagnostics. No selection or interventions."""
import argparse
from pathlib import Path

import numpy as np
import torch

from openskydive.stream_clock.evaluate import development_plan, rollout, summarize, timing
from openskydive.stream_clock.model import load_policy
from tools.stream_clock_report import aggregate, check, read, save, sha


def metric(values):
    x = np.asarray(values, dtype=np.float64)
    if not x.size:
        return dict(n=0, bias=None, mae=None)
    return dict(n=len(x), bias=float(x.mean()), mae=float(np.abs(x).mean()))


@torch.inference_mode()
def diagnose(root, run, plan):
    pt = root / run["key"] / run["file"]
    check(sha(pt) == run["sha256"], "checkpoint changed")
    net = load_policy(pt, "cpu")
    readings = []

    def predict(rgb, text, dt, prev, state):
        out, state = net.step(torch.from_numpy(rgb), text, torch.from_numpy(dt),
                              torch.from_numpy(prev), state)
        readings.append(torch.stack([out[k] for k in ("request_ms", "elapsed_ms", "remaining_ms")]))
        return out["action"].argmax(-1).numpy(), out["target"].argmax(-1).numpy(), state

    hist = rollout(plan, predict)
    obs = torch.stack(readings, -1).numpy()
    shape = (3, len(plan), plan.horizon)
    values = np.full(shape, np.nan)
    values[..., :obs.shape[-1]] = obs
    i = np.arange(len(plan))
    ts = timing(plan, hist)
    end = ts["end"]
    released = hist["released"] & (hist["down"] >= 0)
    held = ((np.arange(plan.horizon)[None, :] > hist["down"][:, None])
            & (hist["down"] >= 0)[:, None] & (hist["action"] >= 0))
    action_clock = plan.dt_ms.cumsum(axis=1)
    elapsed = action_clock - action_clock[i, np.maximum(0, hist["down"])][:, None]
    requested = plan.hold_ms[:, None]
    target_error = values[0] - requested
    elapsed_error = values[1] - elapsed
    remaining_error = values[2] - (requested - elapsed)

    def stats(episodes):
        attempted = episodes & released
        ongoing = held & episodes[:, None]
        early = attempted & (ts["elapsed_ms"] < plan.hold_ms)
        predicted = values[2, i, end]
        return dict(episodes=int(episodes.sum()), releases=int(attempted.sum()),
                    early=int(early.sum()), start_request=metric(target_error[:, 0][episodes]),
                    held_request=metric(target_error[ongoing]),
                    held_elapsed=metric(elapsed_error[ongoing]),
                    held_remaining=metric(remaining_error[ongoing]),
                    terminal_request=metric(target_error[i, end][attempted]),
                    terminal_elapsed=metric(elapsed_error[i, end][attempted]),
                    terminal_remaining=metric(remaining_error[i, end][attempted]),
                    early_nonpositive_prediction=int(((predicted <= 0) & early).sum()),
                    early_positive_prediction=int(((predicted > 0) & early).sum()),
                    early_request=metric(target_error[i, end][early]),
                    early_elapsed=metric(elapsed_error[i, end][early]),
                    early_remaining=metric(remaining_error[i, end][early]))

    counts = summarize(plan, hist)
    return dict(key=run["key"], variant=run["variant"], seed=run["seed"],
                cpu_dev_success=counts["success"], gpu_dev_success=run["dev"]["success"],
                all_timed=stats(plan.hold_ms > 0),
                by_duration={str(ms): stats(plan.hold_ms == ms) for ms in np.unique(plan.hold_ms)})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    report = read(args.report)
    check(report == aggregate(args.root), "training report changed")
    plan = development_plan()
    rows = [diagnose(args.root, r, plan) for r in report["runs"]]
    save(args.out, dict(report=sha(args.report), runs=rows, split="dev", seed=452,
                        note="CPU closed-loop probe. Errors are prediction minus reference in ms. "
                             "Release windows and state visitation depend on actions. "
                             "Signs and correlations are descriptive, not causal attribution. "
                             "Aux-free readouts need not represent calibrated quantities."))
    for row in rows:
        x = row["all_timed"]
        print(row["key"], x["early"], x["early_nonpositive_prediction"],
              x["held_request"]["mae"], x["held_elapsed"]["mae"])
    print(sha(args.out))


if __name__ == "__main__":
    main()
