"""NumPy-only V2 audit. Verify observed evidence with a scalar application replay."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from tools.stream_clock_blind_register import FORMAL, REG, SEEDS, TASKS, VARIANTS, fingerprint
from tools.stream_policy_blind_score import (
    CHECK_FLAGS, check, distance, fold, move, read, sha, verify_pixels, write,
)

BLIND = "e6cdae66a975dc08077b5afb1aaeb0be10807a44d5d56c43bab6a7f1f8649ed8"
KEYS = tuple(f"v2-{seed}-{v}" for seed in SEEDS for v in VARIANTS)
DIGIT = ("plain", "third", "text", "zero", "id120")
BASE, T = REG["layouts"], REG["horizon"]
HOLD = REG["hold_ms"]
MAIN = REG["cases"]
CLOCK = MAIN + 2 * BASE
LONG = CLOCK + 2 * BASE
N = LONG + REG["distraction"]["n"]
MODES = REG["runs"]
V2_FLAGS = (*CHECK_FLAGS, "release_required", "timed_release", "first_eligible",
            "delayed", "intervened")
FLAGS = (*V2_FLAGS, "exact_success", "proposed_early", "saw_return", "recovered",
         "redirect_now", "redirected", "interruption", "preempt_now", "rejected", "released",
         "canceled", "invalid_cancel", "wrong_color")
MEASURES = ("frames", "pressed_frames", "release_ms", "first_step", "extra_frames", "extra_ms",
            "cancel_lag", "restart_lag", "blocked_frames", "proposed_early_frames",
            "initial_request_ms", "request_abs_error_ms", "release_clock_abs_error_ms")
COLORS = ("红", "绿", "蓝", "紫")


def utterances(row):
    def pick(name, column):
        options = REG["text"][name]
        return options[row["wording"][column] % len(options)]

    text = pick("start", 0).format(color=COLORS[row["first"]])
    if row["hold_ms"]:
        text += pick("hold", 1).format(ms=row["hold_ms"])
    if row["family"] == "digit":
        text = REG["distraction"]["prefixes"][DIGIT.index(row["condition"])] + text
    event, resume = "", ""
    if row["task"] == "revise":
        event = pick("revise", 2).format(color=COLORS[row["second"]])
    elif row["task"] == "stop":
        event = pick("stop", 2)
    elif row["task"] == "resume":
        event, resume = pick("pause", 2), pick("resume", 3)
    return [text, event, resume]


def verify_plan(rows, excluded, *, split="test"):
    check(len(rows) == N and split in ("test", "dev"), "wrong plan")
    seen = set(excluded)
    for k in range(BASE):
        ref = rows[35 * k]
        cells = ref["objects"]
        check(fingerprint(cells) not in seen, "repeated V1 or V2 board")
        seen.add(fingerprint(cells))
        points = [*cells, ref["cursor0"]]
        check(len(set(points)) == 6 and min(points) >= 0 and max(points) < 96, "invalid cells")
        check(fold(cells) in ((14, 15) if split == "test" else (12, 13)), "holdout fold")
        check(2 <= ref["pause_steps"] <= 6 and 2 <= ref["event_lag"] <= 4, "event timestamps")
        check(set(ref["dt_ms"][1:]) <= set(REG["dt"]), "invalid interval")
        twin = rows[MAIN + 2 * k]
        for j in range(44 if k < 16 else 39):
            expected = dict(ref)
            if j < 35:
                i = 35 * k + j
                h = HOLD[j // 7]
                expected.update(task=TASKS[j % 7], family="primary", condition=str(h), hold_ms=h)
            elif j in (37, 38):
                i = CLOCK + 2 * k + j - 37
                pause = REG["long_pause"]["lengths"][k % 4]
                expected.update(task="resume", family="pause", condition=str(pause),
                                pause_steps=pause, hold_ms=[0, 140][j - 37])
            else:
                a = twin["first"]
                check(distance(cells[0], cells[a + 1]) in (3, 4), "far twin")
                expected.update(task="stable", first=a, second=(a + 1) % 4)
                if j < 37:
                    i = MAIN + 2 * k + j - 35
                    cut = 1 + (distance(cells[0], ref["cursor0"]) + 1) // 2
                    dt = [8, 56][j - 35]
                    expected.update(family="clock", condition=str(dt), hold_ms=HOLD[k % 4 + 1],
                                    dt_ms=ref["dt_ms"][:cut] + [dt] * (T - cut))
                else:
                    i = LONG + 5 * k + j - 39
                    expected.update(family="digit", condition=DIGIT[j - 39],
                                    hold_ms=140, dt_ms=[0] + [20] * (T - 1))
            expected.update(commands=utterances(expected), layout=k)
            check(rows[i] == expected, f"pair mismatch at {i}")
            r = rows[i]
            check(0 <= r["first"] < 4 and 0 <= r["second"] < 4 and r["first"] != r["second"]
                  and len(r["dt_ms"]) == T and r["dt_ms"][0] == 0
                  and max(map(len, r["commands"])) <= 48, "malformed episode")


def replay(r, h, i, guarded, bank):
    task, hold = r["task"], r["hold_ms"]
    pause = task in ("resume", "occlude")
    cancel = task in ("stop", "invalid")
    redirect = task in ("swap", "revise")
    source, *targets = r["objects"]
    a, b = r["first"], r["second"]
    wanted, old, cursor = a, targets[a], r["cursor0"]
    acts = h["action"][i].tolist()
    n = sum(x >= 0 for x in acts)
    now = np.cumsum(r["dt_ms"]).tolist()
    prev = early_proposals = blocks = 0
    held = released = canceled = stale = violation = False
    down = changed = returned = accepted = ready = restart = turn = -1
    outcome = "timeout"
    for t in range(n):
        check(outcome == "timeout", "action after termination")
        text = r["commands"][0] if t == 0 else ""
        if held and t - down == r["event_lag"] and task != "stable":
            changed = t
            text = r["commands"][1]
            if task == "swap":
                targets[a], targets[b] = targets[b], targets[a]
            if task == "revise":
                wanted = b
        if pause and changed >= 0 and t == changed + r["pause_steps"]:
            returned = t
            text = r["commands"][2]
        paused = pause and changed >= 0 and returned < 0
        covered = paused and task == "occlude"
        disabled = a if task == "invalid" and changed >= 0 else -1
        check(prev == h["prev"][i, t] and text == h["words"][i, t]
              and cursor == h["cursor"][i, t] and r["dt_ms"][t] == h["dt"][i, t],
              f"input mismatch {i},{t}")
        verify_pixels(bank, cursor, held, source, targets, disabled, covered, h["rgb_sha"][i, t])
        # Independent audit of the observed output. The real guard only sees the text,
        # current interval, last executed action and the proposed command.
        proposal = int(h["raw_action"][i, t])
        action, aim = acts[t], int(h["target"][i, t])
        premature = proposal == 3 and held and now[t] - now[down] < hold
        block = guarded and premature
        check(bool(h["blocked"][i, t]) == block and action == (0 if block else proposal),
              "unexpected override or omitted guard")
        blocks += int(block)
        early_proposals += int(premature)
        at_goal = held and cursor == targets[wanted]
        if (ready < 0 and at_goal and not cancel and not paused
                and (task == "stable" or changed >= 0) and now[t] - now[down] >= hold):
            ready = t
        if changed >= 0:
            stale |= action == 1 and (cancel or (redirect and aim == old))
            violation |= paused and action != 0
            toward = (action == 1 and aim == targets[wanted]) or (action == 3 and at_goal)
            if redirect and turn < 0 and toward:
                turn = t
            if returned >= 0 and restart < 0 and toward:
                restart = t
        prev = action
        if action == 1:
            cursor = move(cursor, aim)
        if action == 2:
            if held or cursor != source:
                outcome = "invalid_down"
            else:
                down = t
            held = True
        if action == 3:
            released, held = held, False
            outcome = "rejected"
            if released and cursor in targets and not covered and targets.index(cursor) != disabled:
                accepted = targets.index(cursor)
                outcome = "accepted"
        if action == 4:
            canceled, held = held, False
            outcome = "canceled" if canceled else "cancel_without_pick"
    check(outcome != "timeout" or n == T, "premature truncation")
    state = dict(accepted=accepted, held=held, released=released, canceled=canceled,
                 changed_at=changed, returned_at=returned, down=down, outcome=outcome)
    for key, expected in state.items():
        check(h[key][i] == expected, f"final state {key} at {i}")
    end = n - 1
    elapsed = now[end] - now[down] if released else -1
    early = released and elapsed < hold
    seen = changed >= 0
    landed = accepted >= 0
    allowed = (task == "stable" or seen) and (not pause or returned >= 0)
    drop = landed and accepted == wanted and not cancel and allowed and not early
    aborted = canceled and cancel and seen
    success = (drop or aborted) and not (stale or violation)
    check(not drop or 0 <= ready <= end, "impossible drop")
    flags = dict(
        success=success, accepted=landed, correct_drop=drop, wrong_accept=landed and not drop,
        bad_release=prev == 3 and not drop, correct_cancel=aborted,
        immediate_cancel=aborted and changed == end, premature_cancel=canceled and not aborted,
        pause_violation=violation, stale_move=stale, residual_held=held, timeout=outcome == "timeout",
        invalid_down=outcome == "invalid_down", too_early=early, saw_change=seen,
        release_required=not cancel, timed_release=not cancel and hold > 0,
        first_eligible=drop and ready == end, delayed=drop and ready < end, intervened=blocks > 0,
        exact_success=success and drop and ready == end, proposed_early=early_proposals > 0,
        saw_return=returned >= 0, recovered=pause and success,
        redirect_now=redirect and seen and turn == changed, redirected=redirect and success,
        interruption=seen and (pause or cancel),
        preempt_now=(pause and seen and acts[changed] == 0) or (aborted and changed == end),
        rejected=outcome == "rejected", released=released, canceled=canceled,
        invalid_cancel=outcome == "cancel_without_pick", wrong_color=landed and accepted != wanted,
    )
    for key in V2_FLAGS:
        check(h["score_" + key][i] == flags[key], f"frozen metric mismatch {key} at {i}")
    request = float(h["clock"][i, 0, 0])
    return dict(
        **flags, frames=n, pressed_frames=end - down if released else -1, release_ms=elapsed,
        first_step=ready, extra_frames=end - ready if drop else -1,
        extra_ms=now[end] - now[ready] if drop else -1,
        cancel_lag=end - changed if aborted else -1,
        restart_lag=restart - returned if restart >= 0 else -1,
        blocked_frames=blocks, proposed_early_frames=early_proposals,
        initial_request_ms=request, request_abs_error_ms=abs(request - hold),
        release_clock_abs_error_ms=abs(float(h["clock"][i, end, 1]) - elapsed) if released else -1,
    )


def process(plan, h, guarded, bank):
    a, z, raw = h["action"], h["target"], h["raw_action"]
    live = a >= 0
    check(a.shape == raw.shape == z.shape == (len(plan), T)
          and live[:, 0].all() and (live[:, 1:] <= live[:, :-1]).all(), "liveness")
    check((z[a != 1] == -1).all() and (a[~live] == -1).all() and (raw[~live] == -1).all()
          and not h["blocked"][~live].any(), "bad padding")
    for key, dim, mask, y in (("action_logits", 5, live, raw), ("target_logits", 96, a == 1, z)):
        x = h[key]
        check(x.shape == (*a.shape, dim) and np.isfinite(x[live]).all()
              and (x[mask].argmax(-1) == y[mask]).all(), "non-argmax output")
    check(h["clock"].shape == (*a.shape, 3) and np.isfinite(h["clock"][live]).all(),
          "non-finite clock readout")
    trials = [replay(r, h, i, guarded, bank) for i, r in enumerate(plan)]
    result = {k: np.array([r[k] for r in trials]) for k in FLAGS + MEASURES}
    # Retain exact command sequences for pair comparisons. Other arrays are in the trace.
    result.update(action=a, target=z)
    return result


def groups(plan):
    hold = np.array([r["hold_ms"] for r in plan])
    task = np.array([r["task"] for r in plan])
    cond = np.array([r["condition"] for r in plan])
    family = np.array([r["family"] for r in plan])
    main = family == "primary"
    required = ~np.isin(task, ["invalid", "stop"])
    timed = main & (hold > 0) & required
    yield "primary", main
    yield "timed_release", timed
    yield "interpolation_release", timed & (hold < 220)
    yield "extrapolation_release", timed & (hold == 220)
    for name in TASKS:
        yield name, main & (task == name)
    for ms in HOLD:
        same = main & (hold == ms)
        yield f"hold_{ms}", same
        yield f"release_{ms}", same & required
        for name in TASKS:
            yield f"{name}_{ms}", same & (task == name)
    for d in ("8", "56"):
        yield "clock_" + d, (family == "clock") & (cond == d)
    pause = family == "pause"
    yield "long_pause", pause
    for length in REG["long_pause"]["lengths"]:
        yield f"pause_{length}", pause & (cond == str(length))
    for name in DIGIT:
        yield "digit_" + name, (family == "digit") & (cond == name)


def measure(x):
    if not x.size:
        return {"n": 0}
    return dict(n=len(x), mean=float(x.mean()), total=float(x.sum()),
                p95=float(np.percentile(x, 95)), max=float(x.max()))


def summary(d, indexes):
    groups_out = {}
    for name, indexes_for_group in indexes.items():
        subset = {k: x[:, indexes_for_group].ravel() for k, x in d.items()
                  if k not in ("action", "target")}
        n = len(subset["success"])
        counts = {k: int(subset[k].sum()) for k in FLAGS}
        stats = {k: measure(subset[k] if k == "initial_request_ms" else subset[k][subset[k] >= 0])
                 for k in MEASURES}
        groups_out[name] = dict(n=n, rate=counts["success"] / n, **counts, measures=stats)
    return groups_out


def stack(runs):
    return {k: np.stack([d[k] for d in runs]) for k in runs[0]}


def pairs(d):
    left = slice(MAIN, CLOCK, 2)
    right = slice(MAIN + 1, CLOCK, 2)
    same = np.logical_and.reduce([(d[k][:, left] == d[k][:, right]).all(-1)
                                  for k in ("action", "target")])
    flags = {"same_commands": same}
    for field in ("success", "exact_success", "released"):
        flags["both_" + field] = d[field][:, left] & d[field][:, right]
    flags["longer_at_8"] = (flags["both_released"]
                            & (d["pressed_frames"][:, left] > d["pressed_frames"][:, right]))
    return flags


def digit_effect(d, a, b):
    x = slice(LONG + DIGIT.index(a), N, 5)
    y = slice(LONG + DIGIT.index(b), N, 5)
    both = d["released"][:, x] & d["released"][:, y]
    shift = d["release_ms"][:, x] - d["release_ms"][:, y]
    request = d["initial_request_ms"][:, x] - d["initial_request_ms"][:, y]
    return dict(n=int(both.size), request_delta_ms=measure(request.ravel()),
                both_released=int(both.sum()), release_delta_ms=measure(shift[both]),
                later=int((both & (shift > 0)).sum()), earlier=int((both & (shift < 0)).sum()),
                same=int((both & (shift == 0)).sum()),
                lost_success=int((~d["success"][:, x] & d["success"][:, y]).sum()),
                lost_first=int((~d["exact_success"][:, x] & d["exact_success"][:, y]).sum()))


def report_group(d, indexes):
    pair = pairs(d)
    controls = [(a, "plain") for a in DIGIT[1:]] + [("id120", "zero")]
    return dict(
        strata=summary(d, indexes),
        pairs=dict(n=int(pair["both_success"].size), **{k: int(x.sum()) for k, x in pair.items()}),
        distraction={a + "_minus_" + b: digit_effect(d, a, b) for a, b in controls},
    )


def by_layout(d, indexes):
    out = {}
    for group in ("primary", "timed_release", "interpolation_release", "extrapolation_release",
                  "clock_8", "clock_56", "long_pause"):
        for k in ("success", "exact_success", "wrong_accept", "too_early",
                  "residual_held", "intervened", "timeout"):
            x = d[k][:, indexes[group]].reshape(len(SEEDS), BASE, -1)
            out[f"{group}/{k}"] = x.mean((0, 2))
    out.update({"twin/" + k: x.mean(0) for k, x in pairs(d).items()})
    for ms in (0, 140):
        idx = np.flatnonzero(indexes[f"resume_{ms}"])
        out[f"pause_short_minus_long_{ms}"] = (
            d["success"][:, idx].astype(float)
            - d["success"][:, CLOCK + int(ms > 0):LONG:2]).mean(0)
    return out


def paired(all_metrics):
    rules = REG["bootstrap"]
    rng = np.random.default_rng(rules["seed"])
    indices = rng.integers(BASE, size=(rules["draws"], BASE))
    w = np.array([np.bincount(i, minlength=BASE) for i in indices]) / BASE

    def ci(scores):
        delta = 100 * np.stack(list(scores.values()))
        bounds = np.percentile(w @ delta.T, [2.5, 97.5], axis=0)
        return {k: dict(delta_pp=float(delta[i].mean()), lower=float(bounds[0, i]),
                        upper=float(bounds[1, i])) for i, k in enumerate(scores)}

    def compare(left, right):
        return ci({k: left[k] - right[k] for k in left if not k.startswith("pause_short")})

    result = {}
    for mode, m in all_metrics.items():
        for v in VARIANTS[1:]:
            result[f"{mode}/integral-minus-{v}"] = compare(m["integral"], m[v])
        result[f"{mode}/attention_integral-minus-attention"] = compare(
            m["attention_integral"], m["attention"])
        for v in VARIANTS:
            result[f"{mode}/{v}/pause"] = ci({k: x for k, x in m[v].items()
                                               if k.startswith("pause_short")})
    for v in VARIANTS:
        result[f"guard-minus-raw/{v}"] = compare(all_metrics["guard"][v], all_metrics["raw"][v])
    return result


def audit(run):
    seal = read(run / "seal.json")
    receipt = read(run / "receipt.json")
    check(receipt["seal"] == sha(run / "seal.json") and seal["formal"] == FORMAL
          and seal["blind"] == BLIND and set(seal["models"]) == set(KEYS), "seal")
    tools = Path(__file__).resolve().parent
    for k in ("stream_clock_blind_register.py", "stream_clock_blind_score.py",
              "stream_policy_blind_score.py"):
        check(seal["tools"][k] == sha(tools / k), f"changed {k}")
    for name in ("plan.json", "palette.npy", "excluded-v1.json"):
        check(sha(run / name) == receipt["inputs"][name], f"changed {name}")
    check(seal["excluded"] == receipt["inputs"]["excluded-v1.json"], "excluded set")
    check(set(receipt["traces"]) == {f"{m}/{k}.npz" for m in MODES for k in KEYS},
          "trace membership")
    plan = read(run / "plan.json")
    verify_plan(plan, read(run / "excluded-v1.json"))
    bank = np.load(run / "palette.npy", allow_pickle=False)
    check(bank.shape == (24, 8, 8, 3) and bank.dtype == np.uint8, "tile bank")
    indexes = dict(groups(plan))
    results = dict(schema=2, seal=receipt["seal"], receipt=sha(run / "receipt.json"),
                   plan=receipt["inputs"]["plan.json"], modes={}, bootstrap=REG["bootstrap"])
    episode_log, metrics = {}, {}
    for mode in MODES:
        seeds, variants, metrics[mode] = {}, {}, {}
        for v in VARIANTS:
            runs = []
            for seed in SEEDS:
                key = f"v2-{seed}-{v}"
                file = f"{mode}/{key}.npz"
                check(receipt["traces"][file] == sha(run / file), f"trace {file}")
                with np.load(run / file, allow_pickle=False) as z:
                    h = {k: z[k] for k in z.files}
                trial = process(plan, h, mode == "guard", bank)
                del h
                seeds[key] = report_group(stack([trial]), indexes)
                for k in FLAGS + MEASURES:
                    episode_log[f"{mode}/{key}/{k}"] = trial[k]
                runs.append(trial)
            cohort = stack(runs)
            variants[v] = report_group(cohort, indexes)
            metrics[mode][v] = by_layout(cohort, indexes)
            pair = variants[v]["pairs"]
            if v == "no_clock" and mode == "raw":
                check(pair["same_commands"] == pair["n"], "unexplained clock dependence")
            report = variants[v]["strata"]
            print(mode, v, "success", report["primary"]["success"], "of", report["primary"]["n"],
                  "timed success", report["timed_release"]["success"], "first",
                  report["timed_release"]["exact_success"], "pairs", pair["both_exact_success"],
                  flush=True)
        results["modes"][mode] = dict(by_seed=seeds, by_variant=variants)
    results["paired"] = paired(metrics)
    return results, episode_log


def table(s):
    for mode, m in s["modes"].items():
        for v in VARIANTS:
            for seed in (*SEEDS, "pooled"):
                group = (m["by_variant"][v] if seed == "pooled"
                         else m["by_seed"][f"v2-{seed}-{v}"])
                for name, x in group["strata"].items():
                    row = dict(mode=mode, variant=v, seed=seed, group=name)
                    row.update({k: x[k] for k in ("n", "rate", *FLAGS)})
                    for k in MEASURES:
                        for f in ("n", "mean", "total", "p95", "max"):
                            row[f"{k}_{f}"] = x["measures"][k].get(f)
                    yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    out = args.out or args.run / "scores"
    out.mkdir(exist_ok=False)
    s, episodes = audit(args.run)
    write(out / "summary.json", s)
    np.savez_compressed(out / "episodes.npz", **episodes)
    with (out / "tasks.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(table(s))))
        writer.writeheader()
        writer.writerows(table(s))
    checksums = {name: sha(out / name) for name in ("tasks.csv", "summary.json", "episodes.npz")}
    write(out / "checksums.json", checksums)
    print(checksums)


if __name__ == "__main__":
    main()
