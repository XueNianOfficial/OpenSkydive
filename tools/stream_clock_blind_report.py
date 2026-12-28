"""Post-hoc V2 diagnostics. No training, inference or changes to preregistered scores."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tools.stream_clock_blind_register import REG, SEEDS, TASKS, VARIANTS
from tools.stream_clock_blind_score import BASE, DIGIT, LONG, MAIN, MODES, N, groups
from tools.stream_policy_blind_score import check, read, sha, write


def weights(n):
    # Resample complete matched boards, keeping all training repeats together.
    rules = REG["bootstrap"]
    rng = np.random.default_rng(rules["seed"])
    draws = rng.integers(n, size=(rules["draws"], n))
    return np.array([np.bincount(x, minlength=n) for x in draws])


def interval(values, w, valid=None):
    """Matched contrast in supplied units. Conditional means use ratio-of-sums."""
    if valid is None:
        valid = np.ones(values.shape, dtype=bool)
    sums = np.where(valid, values, 0.).reshape(-1, w.shape[1]).sum(0)
    counts = valid.reshape(-1, w.shape[1]).sum(0)
    sizes = w @ counts
    usable = sizes > 0
    base = dict(n=int(counts.sum()), layouts=int((counts > 0).sum()), draws=int(usable.sum()))
    if not counts.sum():
        return base
    simulated = (w @ sums)[usable] / sizes[usable]
    lo, hi = np.percentile(simulated, [2.5, 97.5])
    return dict(**base, estimate=float(sums.sum() / counts.sum()), lo=float(lo), hi=float(hi))


def digit_contrasts(d, w):
    out = {}
    for a, b in ([(name, "plain") for name in DIGIT[1:]] + [("id120", "zero")]):
        left = slice(LONG + DIGIT.index(a), N, len(DIGIT))
        right = slice(LONG + DIGIT.index(b), N, len(DIGIT))
        both = d["released"][:, left] & d["released"][:, right]
        x = {}
        for key in ("initial_request_ms", "release_ms", "success", "exact_success", "too_early"):
            delta = d[key][:, left].astype(float) - d[key][:, right]
            if key.endswith("_ms"):
                x[key] = interval(delta, w, both if key == "release_ms" else None)
            else:
                x[key + "_pp"] = interval(100 * delta, w)
        out[a + "_minus_" + b] = x
    return out


def tasks(d):
    return d["success"][:, :MAIN].reshape(len(SEEDS), BASE, 5, len(TASKS)).mean(2)


def waiting(d, plan, filters):
    """Partition actual hold duration only for fully successful timed releases."""
    selected = d["success"] & d["timed_release"]
    seed, ix = np.nonzero(selected)
    dt = np.array([r["dt_ms"] for r in plan], dtype=np.int64)
    hold = np.array([r["hold_ms"] for r in plan], dtype=np.int64)[ix]
    clock = np.cumsum(dt[ix], axis=1)
    end = d["frames"][seed, ix] - 1
    start = end - d["pressed_frames"][seed, ix]
    ready = d["first_step"][seed, ix]
    idx = np.arange(len(seed))
    elapsed = clock - clock[idx, start, None]
    threshold = (elapsed >= hold[:, None]).argmax(axis=1)
    quantized = elapsed[idx, threshold] - hold
    alignment = elapsed[idx, ready] - elapsed[idx, threshold]
    late = elapsed[idx, end] - elapsed[idx, ready]
    elapsed_ms = d["release_ms"][seed, ix]
    check((np.minimum.reduce([quantized, alignment, late]) >= 0).all(), "negative wait")
    check((elapsed_ms == hold + quantized + alignment + late).all(), "duration breakdown")
    check((late == d["extra_ms"][seed, ix]).all(), "delay mismatch")
    partitions = dict(required=hold, frame_rounding=quantized, until_ready=alignment,
                      after_ready=late, elapsed=elapsed_ms, after_ready_frames=end - ready)
    output = {}
    for group in ("timed_release", "interpolation_release", "extrapolation_release", "clock_8",
                  "clock_56", "long_pause", "digit_plain", "digit_zero", "digit_id120"):
        mask = filters[group][ix]
        n = int(mask.sum())
        output[group] = dict(n=n, late=int((late[mask] > 0).sum()),
                             **{k: float(x[mask].mean()) if n else None for k, x in partitions.items()})
    return output


def paired_guard(raw, guard, masks):
    out = {}
    # Among the registered tasks, before any intervention the two loops see identical inputs.
    check(np.array_equal(raw["too_early"], guard["intervened"]), "intervention mismatch")
    for name in ("primary", "timed_release", "interpolation_release", "extrapolation_release",
                 "clock_8", "clock_56", "long_pause", *TASKS):
        mask = masks[name]
        a, b = raw["success"][:, mask], guard["success"][:, mask]
        i = guard["intervened"][:, mask]
        check((a[~i] == b[~i]).all(), "outcome changed without intervention")
        out[name] = dict(n=int(a.size), interventions=int(i.sum()),
                         rescued=int((b & ~a).sum()), lost=int((a & ~b).sum()),
                         failed_despite_guard=int((~b & i).sum()),
                         failed_without_intervention=int((~b & ~i).sum()),
                         blocked_frames=int(guard["blocked_frames"][:, mask].sum()))
    return out


def task_interval(a, b, w):
    return {name: interval(100 * (a[..., k] - b[..., k]), w)
            for k, name in enumerate(TASKS)}


def load_episodes(path):
    wanted = ("success", "exact_success", "released", "too_early", "timed_release",
              "initial_request_ms", "release_ms", "frames", "pressed_frames",
              "first_step", "extra_ms", "blocked_frames", "intervened")
    with np.load(path, allow_pickle=False) as z:
        return {mode: {v: {k: np.stack([z[f"{mode}/v2-{s}-{v}/{k}"] for s in SEEDS])
                            for k in wanted} for v in VARIANTS} for mode in MODES}


def diagnostics(run):
    summary = read(run / "scores/summary.json")
    hashes = read(run / "scores/checksums.json")
    check(hashes == read(run / "recount/checksums.json"), "recount disagrees")
    for name, expected in hashes.items():
        check(expected == sha(run / "scores" / name) == sha(run / "recount" / name),
              "corrupt scoring artifact")
    check(summary["plan"] == sha(run / "plan.json") and
          summary["receipt"] == sha(run / "receipt.json"), "wrong evidence")
    plan = read(run / "plan.json")
    masks = dict(groups(plan))
    episodes = load_episodes(run / "scores/episodes.npz")
    small = weights(REG["distraction"]["layouts"])
    w = weights(BASE)
    report = dict(schema=1, hashes=hashes, descriptive=True,
                  units="ms, paired percentage points, and episode counts",
                  modes={}, paired_tasks={}, guard_flow={})
    pairs = [("integral", v) for v in VARIANTS[1:]] + [("attention_integral", "attention")]
    for mode in MODES:
        report["modes"][mode] = {}
        scores = summary["modes"][mode]["by_variant"]
        for v, data in episodes[mode].items():
            counts = scores[v]["strata"]
            for k, selected in masks.items():
                check(int(data["success"][:, selected].sum()) == counts[k]["success"], k)
            report["modes"][mode][v] = dict(wait=waiting(data, plan, masks),
                                             digits=digit_contrasts(data, small))
        for a, b in pairs:
            key = f"{mode}/{a}-minus-{b}"
            report["paired_tasks"][key] = task_interval(tasks(episodes[mode][a]),
                                                        tasks(episodes[mode][b]), w)
    for v in VARIANTS:
        raw, guard = episodes["raw"][v], episodes["guard"][v]
        report["guard_flow"][v] = paired_guard(raw, guard, masks)
        report["paired_tasks"]["guard-minus-raw/" + v] = task_interval(tasks(guard), tasks(raw), w)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    out = args.out or args.run / "posthoc.json"
    write(out, diagnostics(args.run))
    print(sha(out))


if __name__ == "__main__":
    main()
