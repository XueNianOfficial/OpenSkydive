"""Offline V1 audit and paired statistics. Requires only NumPy and saved evidence.

Run from the checkout with python -m tools.stream_policy_blind_score PATH/TO/RUN.
No network, policy, simulator, private seed, training code or PyTorch is used here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

REGISTRATION = "fdedd9be262434e0c115987675333c102d8f601448e0620063297c887ced79fe"
REPORT = "62480eb2bcaec8395a70c764c919ef15c88b1d55c255ff202d4cb40c120c51a5"
BLIND = "0271e1c6980c367c0bca80730378c18684f93a6590a2989f17e494d8f768c16f"
SEEDS = (30271, 30272, 30273)
VARIANTS = ("hybrid", "gru", "transformer", "no_clock", "no_event_memory")
MODES = ("full", "delay_updates", "hide_cursor", "no_state", "drop_updates", "constant_dt")
TASKS = ("stable", "swap", "revise", "invalid", "stop", "resume", "timed", "occlude")
EXTRA = ("timed12", "timed52", "stable_alt", "resume_long")
CASES = TASKS + EXTRA
BASE, T = 64, 24
N = BASE * len(CASES)
BOOT_SEED, SAMPLES = 28565, 4096
KEYS = tuple(f"v1-{seed}-{variant}" for seed in SEEDS for variant in VARIANTS)
CHECK_FLAGS = (
    "success", "accepted", "correct_drop", "wrong_accept", "bad_release",
    "correct_cancel", "immediate_cancel", "premature_cancel", "pause_violation",
    "stale_move", "residual_held", "timeout", "invalid_down", "too_early", "saw_change",
)
EXTRA_FLAGS = (
    "picked", "rejected", "wrong_color", "premature_drop", "timed", "reached",
    "eligible", "first_release", "late", "at_goal_early", "released", "canceled",
    "cancel_without_pick", "interruption", "preempt_now", "pause_preserved",
    "saw_return", "restart_now", "recovered", "redirect_now", "redirected",
)
MEASURES = (
    "frames", "hold_frames", "held_ms", "eligible_step", "extra_frames", "extra_ms",
    "earliest_route_step", "route_extra_frames", "route_extra_ms",
    "cancel_lag", "restart_lag", "redirect_lag",
)


def check(condition, what):
    if not condition:
        raise ValueError(what)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def write(path, obj):
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      indent=2).encode("utf-8") + b"\n"
    with Path(path).open("xb") as f:
        f.write(data)


def fold(cells):
    k = sum(pos * 96 ** i for i, pos in enumerate(sorted(cells)))
    k = (k ^ (k >> 15)) * 2654431
    return (k ^ (k >> 19)) % 16


def distance(a, b):
    return max(abs(a // 12 - b // 12), abs(a % 12 - b % 12))


def verify_plan(plan):
    check(len(plan) == N, "incomplete plan")
    layouts = set()
    for k in range(BASE):
        group = plan[12 * k:12 * (k + 1)]
        start = group[0]
        cells = start["objects"]
        layouts.add(tuple(sorted(cells)))
        points = [*cells, start["cursor0"]]
        check(len(set(points)) == 6 and all(0 <= x < 96 for x in points), "invalid cells")
        check(fold(cells) in (14, 15), "outside test partition")
        for j, row in enumerate(group):
            check(row["layout"] == k and row["case"] == CASES[j], "case ordering")
            check(row["task"] == (TASKS + ("timed", "timed", "stable", "resume"))[j],
                  "unexpected task")
            for field in ("objects", "cursor0", "event_lag", "wording"):
                check(row[field] == start[field], f"changed {field}")
            a, b = row["first"], row["second"]
            check(0 <= a < 4 and 0 <= b < 4 and a != b, "color conflict")
            dt = row["dt_ms"]
            check(len(dt) == T and dt[0] == 0 and set(dt[1:]) <= {12, 24, 40, 52}, "clock")
            if j in (8, 9):
                check(distance(cells[0], cells[a + 1]) in (3, 4), "long timer twin")
                check(dt[1:] == [12 if j == 8 else 52] * (T - 1), "twin dt")
            else:
                check(dt == start["dt_ms"], "changed clock")
                colors = (start["first"], start["second"])
                check((a, b) == (colors[::-1] if j == 10 else colors), "goal assignment")
            check(8 <= row["pause_steps"] <= 10 if j == 11
                  else row["pause_steps"] == start["pause_steps"], "pause")
            check(2 <= row["event_lag"] <= 4 and 2 <= start["pause_steps"] <= 6, "event")
        omit = {"case", "dt_ms"}
        check({a: b for a, b in group[8].items() if a not in omit}
              == {a: b for a, b in group[9].items() if a not in omit}, "nonidentical twins")
    check(len(layouts) == BASE, "repeated board")


def move(cursor, target):
    def delta(a, b):
        return max(-2, min(2, b - a))

    return cursor + 12 * delta(cursor // 12, target // 12) + delta(cursor % 12, target % 12)


def verify_logits(hist, n):
    a, z = hist["action"], hist["target"]
    live = a >= 0
    check(a.shape == z.shape == (n, T) and live[:, 0].all(), "bad sequence shape")
    check((live[:, 1:] <= live[:, :-1]).all(), "resurrected episode")
    check((a[~live] == -1).all() and (z[a != 1] == -1).all(), "bad padding/irrelevant aim")
    for key, expected, mask, dim in (
            ("action_logits", a, live, 5), ("target_logits", z, a == 1, 96)):
        x = hist[key]
        check(x.shape == (*a.shape, dim) and np.isfinite(x[live]).all(), "bad logits")
        check((x[mask].argmax(-1) == expected[mask]).all(), "non-argmax action/target")


def verify_pixels(bank, cursor, held, source, targets, disabled, covered, digest):
    cells = np.zeros(96, np.uint8)
    for j, p in enumerate(targets):
        cells[p] = 7 if covered else (6 if j == disabled else 2 + j)
    if not held:
        cells[source] = 1
    cells[cursor] += 16 if held else 8
    rows = bank[cells].reshape(8, 12, 8, 8, 3).swapaxes(1, 2)
    check(hashlib.sha256(rows.tobytes()).hexdigest() == digest, "RGB mismatch")


def replay(row, hist, i, mode, bank):
    """A separate scalar implementation. State changes arise only from live actions."""
    task = row["task"]
    timed, pause = task == "timed", task in ("occlude", "resume")
    must_cancel, redirect = task in ("stop", "invalid"), task in ("swap", "revise")
    source, *targets = row["objects"]
    cursor = row["cursor0"]
    a, b = row["first"], row["second"]
    wanted, old = a, targets[a]
    held = released = canceled = violation = stale = reached = False
    down = changed = returned = accepted = eligible = restart = reroute = -1
    outcome = "timeout"
    now = np.cumsum(row["dt_ms"]).tolist()
    last, queue = 0, ""
    acts = hist["action"][i].tolist()
    length = sum(x >= 0 for x in acts)
    for t in range(length):
        check(outcome == "timeout", "action after termination")
        action, aim = acts[t], int(hist["target"][i, t])
        text = row["commands"][0] if t == 0 else ""
        if held and t - down == row["event_lag"] and task not in ("stable", "timed"):
            changed = t
            text = row["commands"][1]
            if task == "swap":
                targets[a], targets[b] = targets[b], targets[a]
            elif task == "revise":
                wanted = b
        if pause and changed >= 0 and t == changed + row["pause_steps"]:
            returned = t
            text = row["commands"][2]
        if mode == "delay_updates" and t:
            text, queue = queue, text
        if mode == "drop_updates" and t:
            text = ""
        dt = 32 if mode == "constant_dt" and t else row["dt_ms"][t]
        check(hist["cursor"][i, t] == cursor and hist["prev"][i, t] == last
              and hist["dt"][i, t] == dt and hist["words"][i, t] == text,
              f"feedback/clock/text mismatch at {i},{t}")
        live_pause = pause and changed >= 0 and returned < 0
        covered = live_pause and task == "occlude"
        disabled = a if changed >= 0 and task == "invalid" else -1
        verify_pixels(bank, cursor, held, source, targets, disabled, covered, hist["rgb_sha"][i, t])
        if timed and held and cursor == targets[wanted]:
            reached = True
            if eligible < 0 and now[t] - now[down] >= 120:
                eligible = t
        if changed >= 0:
            stale |= action == 1 and (must_cancel or (redirect and aim == old))
            violation |= live_pause and action != 0
            on_course = ((action == 1 and aim == targets[wanted])
                         or (action == 3 and cursor == targets[wanted]))
            if redirect and reroute < 0 and on_course:
                reroute = t
            if returned >= 0 and restart < 0 and on_course:
                restart = t
        last = action
        if action == 1:
            cursor = move(cursor, aim)
        elif action == 2:
            if held or cursor != source:
                outcome = "invalid_down"
            else:
                down = t
            held = True
        elif action == 3:
            released, held = held, False
            outcome = "rejected"
            if released and cursor in targets and not covered and targets.index(cursor) != disabled:
                accepted = targets.index(cursor)
                outcome = "accepted"
        elif action == 4:
            canceled, held = held, False
            outcome = "canceled" if canceled else "cancel_without_pick"
    check(outcome != "timeout" or length == T, "silent truncation")
    expected = dict(outcome=outcome, accepted=accepted, down=down, held=held, released=released,
                    canceled=canceled, changed_at=changed, returned_at=returned)
    for field, target in expected.items():
        check(hist[field][i] == target, f"application mismatch: {field} in row {i}")
    end = length - 1
    duration = now[end] - now[down] if down >= 0 else -1
    app = accepted >= 0
    saw = changed >= 0
    permitted = (saw or task in ("stable", "timed")) and (not pause or returned >= 0)
    early = timed and released and duration < 120
    drop = app and accepted == wanted and not must_cancel and permitted and not early
    cancel = canceled and must_cancel and saw
    success = (drop or cancel) and not (violation or stale)
    flags = dict(
        success=success, accepted=app, correct_drop=drop, wrong_accept=app and not drop,
        bad_release=last == 3 and not drop, correct_cancel=cancel,
        immediate_cancel=cancel and end == changed, premature_cancel=canceled and not cancel,
        pause_violation=violation, stale_move=stale, residual_held=held, timeout=outcome == "timeout",
        invalid_down=outcome == "invalid_down", too_early=early, saw_change=saw,
        picked=down >= 0, rejected=outcome == "rejected", wrong_color=app and accepted != wanted,
        premature_drop=app and not permitted, timed=timed, reached=reached,
        eligible=eligible >= 0, first_release=timed and drop and eligible == end,
        late=timed and drop and end > eligible, at_goal_early=early and app and accepted == wanted,
        released=released, canceled=canceled, cancel_without_pick=outcome == "cancel_without_pick",
        interruption=(pause or must_cancel) and saw,
        preempt_now=(pause and saw and acts[changed] == 0) or (cancel and end == changed),
        pause_preserved=returned >= 0 and not violation, saw_return=returned >= 0,
        restart_now=returned >= 0 and restart == returned, recovered=pause and success,
        redirect_now=redirect and saw and reroute == changed, redirected=redirect and success,
    )
    for name in CHECK_FLAGS:
        check(flags[name] == hist["score_" + name][i], f"frozen flag mismatch: {name}")
    earliest = -1
    if timed and down >= 0:
        # DOWN consumes a frame. A distance of 3–4 needs two MOVE actions, then UP.
        first_on_goal = down + 1 + (distance(source, targets[wanted]) + 1) // 2
        earliest = next((u for u in range(first_on_goal, T) if now[u] - now[down] >= 120), -1)
    valid = timed and drop
    check(not valid or (0 <= earliest <= eligible <= end), "impossible release")
    measures = dict(
        frames=length, hold_frames=end - down if down >= 0 else -1, held_ms=duration, eligible_step=eligible,
        extra_frames=end - eligible if valid else -1,
        extra_ms=now[end] - now[eligible] if valid else -1,
        earliest_route_step=earliest, route_extra_frames=end - earliest if valid else -1,
        route_extra_ms=now[end] - now[earliest] if valid else -1,
        cancel_lag=end - changed if cancel else -1,
        restart_lag=restart - returned if restart >= 0 else -1,
        redirect_lag=reroute - changed if reroute >= 0 else -1,
    )
    return {**flags, **measures}


def process(plan, hist, mode, palette):
    verify_logits(hist, len(plan))
    bank = palette.copy()
    if mode == "hide_cursor":
        for i in range(8, 24):
            for y in (0, 6):
                for x in (0, 6):
                    bank[i, y:y+2, x:x+2] = palette[i % 8, y:y+2, x:x+2]
    rows = [replay(row, hist, i, mode, bank) for i, row in enumerate(plan)]
    out = {k: np.array([row[k] for row in rows]) for k in rows[0]}
    out["action"] = hist["action"]
    out["target"] = hist["target"]
    return out


def describe(x):
    x = x[x >= 0]
    if not len(x):
        return {"n": 0}
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x)),
                p95=float(np.percentile(x, 95)), max=int(x.max()), total=int(x.sum()))


def counts(data, columns):
    total = {k: int(data[k][:, columns].sum()) for k in CHECK_FLAGS + EXTRA_FLAGS}
    n = data["success"][:, columns].size
    measures = {k: describe(data[k][:, columns].ravel()) for k in MEASURES}
    return dict(n=n, rate=total["success"] / n, **total, measures=measures)


def pairs(data):
    def same(a, b):
        return np.logical_and.reduce([(data[k][:, a] == data[k][:, b]).all(-1)
                                      for k in ("action", "target")])

    clock = {
        "both_success": data["success"][:, 8] & data["success"][:, 9],
        "both_first": data["first_release"][:, 8] & data["first_release"][:, 9],
        "same_commands": same(8, 9),
        "both_released": data["released"][:, 8] & data["released"][:, 9],
    }
    clock["longer_hold_at_12"] = (clock["both_released"]
                                  & (data["hold_frames"][:, 8] > data["hold_frames"][:, 9]))
    goal = {
        "both_success": data["success"][:, 0] & data["success"][:, 10],
        "same_commands": same(0, 10),
        "both_accepted": data["accepted"][:, 0] & data["accepted"][:, 10],
    }
    return dict(clock=clock, goal=goal)


def summarize(data):
    data = {k: x.reshape(-1, len(CASES), *x.shape[1:]) for k, x in data.items()}
    trials = {case: counts(data, [i]) for i, case in enumerate(CASES)}
    pair_stats = {group: dict(n=len(data["success"]),
                              **{k: int(x.sum()) for k, x in flags.items()})
                  for group, flags in pairs(data).items()}
    return dict(primary=counts(data, range(8)), cases=trials, pairs=pair_stats)


def by_layout(data):
    """Average over matched seeds inside a layout, never over independent episodes."""
    data = {k: x.reshape(len(SEEDS) * BASE, len(CASES), *x.shape[1:]) for k, x in data.items()}
    metrics = {k: data[k][:, :8].mean(1) for k in
               ("success", "wrong_accept", "bad_release", "residual_held", "timeout")}
    metrics.update({case: data["success"][:, j] for j, case in enumerate(CASES)})
    metrics["timed_first"] = data["first_release"][:, 6]
    metrics.update({group + "_" + k: v for group, flags in pairs(data).items()
                    for k, v in flags.items()})
    return {k: x.reshape(len(SEEDS), BASE).mean(0) for k, x in metrics.items()}


def intervals(metrics):
    draws = np.random.default_rng(BOOT_SEED).integers(BASE, size=(SAMPLES, BASE))
    weights = np.array([np.bincount(d, minlength=BASE) for d in draws]) / BASE

    def compare(x, y):
        delta = 100 * np.array([x[k] - y[k] for k in x])
        ci = np.percentile(weights @ delta.T, [2.5, 97.5], axis=0)
        return {k: dict(delta_pp=float(delta[i].mean()), lower=float(ci[0, i]),
                        upper=float(ci[1, i])) for i, k in enumerate(x)}

    full = metrics["full"]
    out = {f"hybrid-minus-{v}": compare(full["hybrid"], full[v]) for v in VARIANTS[1:]}
    for mode in MODES[1:]:
        out[f"full-minus-{mode}"] = {v: compare(full[v], metrics[mode][v]) for v in VARIANTS}
    return out


def audit(folder):
    seal = read(folder / "seal.json")
    receipt = read(folder / "receipt.json")
    check(receipt["seal"] == sha(folder / "seal.json"), "seal checksum")
    check(seal["registration"] == REGISTRATION and seal["report"] == REPORT
          and seal["blind"] == BLIND and seal["modes"] == list(MODES)
          and set(seal["models"]) == set(KEYS), "protocol invalid")
    check(seal["scripts"]["stream_policy_blind_score.py"] == sha(__file__), "scorer modified")
    check(set(receipt["traces"]) == {f"{mode}/{k}.npz" for mode in MODES for k in KEYS},
          "missing or extra trace")
    check(receipt["plan"] == sha(folder / "plan.json")
          and receipt["palette"] == sha(folder / "palette.npy"), "input evidence")
    plan = read(folder / "plan.json")
    verify_plan(plan)
    palette = np.load(folder / "palette.npy", allow_pickle=False)
    check(palette.shape == (24, 8, 8, 3) and palette.dtype == np.uint8, "invalid palette")
    result = dict(schema=1, seal=receipt["seal"], receipt=sha(folder / "receipt.json"),
                  plan=receipt["plan"], modes={}, bootstrap=dict(
                      seed=BOOT_SEED, draws=SAMPLES, layouts=BASE,
                      unit="layout, all tasks and seeds paired; percentile 95%, percentage points"))
    metrics, episode_log = {}, {}
    for mode in MODES:
        seeds, variants = {}, {}
        metrics[mode] = {}
        for v in VARIANTS:
            runs = []
            for seed in SEEDS:
                key = f"v1-{seed}-{v}"
                filename = mode + "/" + key + ".npz"
                check(sha(folder / filename) == receipt["traces"][filename], "trace checksum")
                with np.load(folder / filename, allow_pickle=False) as z:
                    hist = {k: z[k] for k in z.files}
                data = process(plan, hist, mode, palette)
                runs.append(data)
                seeds[key] = summarize(data)
                for field in CHECK_FLAGS + EXTRA_FLAGS + MEASURES:
                    episode_log[mode + "/" + key + "/" + field] = data[field].astype(np.int16)
            pool = {k: np.concatenate([run[k] for run in runs]) for k in runs[0]}
            variants[v] = summarize(pool)
            metrics[mode][v] = by_layout(pool)
            pair = variants[v]["pairs"]["clock"]
            if mode == "constant_dt" or v == "no_clock":
                check(pair["same_commands"] == pair["n"], "inconsistent blind clock twins")
            print(mode, v, "primary", variants[v]["primary"]["success"], "of",
                  variants[v]["primary"]["n"], "timed", variants[v]["cases"]["timed"]["success"],
                  "both first", pair["both_first"], flush=True)
        result["modes"][mode] = dict(by_seed=seeds, by_variant=variants)
    result["paired"] = intervals(metrics)
    return result, episode_log


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, help="new directory, defaults to RUN/scores")
    args = p.parse_args()
    out = args.out or args.folder / "scores"
    out.mkdir(exist_ok=False)
    result, rows = audit(args.folder)
    write(out / "summary.json", result)
    np.savez_compressed(out / "episodes.npz", **rows)
    checksums = {k: sha(out / k) for k in ("summary.json", "episodes.npz")}
    write(out / "checksums.json", checksums)
    print(checksums)


if __name__ == "__main__":
    main()
