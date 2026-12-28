"""V2 sealed holdout. Offline development checks live in stream_clock_blind_test."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from openskydive.stream_clock import arena
from openskydive.stream_clock.evaluate import ReleaseGuard, episode_scores
from tools.stream_clock_blind_register import FORMAL, REG, SEEDS, TASKS, VARIANTS, fingerprint
from tools.stream_clock_blind_score import (
    BASE, BLIND, CLOCK, DIGIT, HOLD, KEYS, LONG, MAIN, MODES, N, T, utterances, verify_plan,
)
from tools.stream_policy_blind import DEVICE, configure, utc
from tools.stream_policy_blind_score import check, read, sha, write

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ("stream_clock_blind_register.py", "stream_clock_blind.py",
         "stream_clock_blind_score.py", "stream_policy_blind.py", "stream_policy_blind_score.py")
FILE = "step-001000.pt"
# Group by duration of the longest possible episode to avoid forwarding many padded
# frames. Cohorts are immutable across models. No prefilter based on policy behavior.
BOUNDARIES = (0, MAIN // 2, MAIN, CLOCK, LONG, N)


def evidence(root, report_hash):
    check(sha(root / "formal-v2.json") == FORMAL and sha(root / "report-v2.json") == report_hash,
          "training commitments")
    spec, result = read(root / "formal-v2.json"), read(root / "report-v2.json")
    check(spec["seeds"] == list(SEEDS) and spec["variants"] == list(VARIANTS)
          and spec["task_order"] == list(TASKS) and result["registration"] == FORMAL,
          "study design changed")
    check(sha(root / "source-v2.json") == spec["source_manifest"], "manifest hash")
    source = ROOT / "openskydive"
    lock = {p.relative_to(source).as_posix(): sha(p) for d in ("stream_clock", "stream_policy")
            for p in (source / d).glob("*.py")}
    check(lock == read(root / "source-v2.json") == result["source"], "source mismatch")
    check(Path(arena.__file__).resolve() == source / "stream_clock/arena.py", "import path")
    folder = root / "eval"
    check(sha(folder / "blind-v2.json") == BLIND, "holdout commitment")
    excluded = sha(folder / "excluded-v1.json")
    check(read(folder / "blind-v2.json") == dict(
        **REG, seed_hash=sha(folder / "blind-v2.seed"), excluded_hash=excluded), "holdout")
    models, logs = {}, {}
    for row in result["runs"]:
        key = row["key"]
        check(key in KEYS and key not in models and key == f"v2-{row['seed']}-{row['variant']}",
              "invalid model cohort")
        path = root / key
        end, r = read(root / (key + ".exit.json")), read(path / "result.json")
        last = r["model_hashes"][-1]
        check(end["code"] == 0 and end["eligible"] and end["seed"] == row["seed"]
              and end["variant"] == row["variant"] and r["complete"] and r["stop_reason"] is None,
              "unverified exit")
        check(last["file"] == row["file"] == FILE and last["step"] == 1000
              and sha(path / FILE) == last["sha256"] == end["sha256"] == row["sha256"],
              "wrong checkpoint")
        check(sha(path / "run.json") == r["manifest"] == row["manifest"]
              and sha(path / "curve.jsonl") == r["curve_sha256"] == row["curve_sha256"]
              and sha(path / "dev-rollouts.npz") == r["dev_trace_sha256"] == row["trace_sha256"],
              "training evidence")
        check(row["schedule_sha256"] == r["schedule_sha256"]
              == result["paired"][str(row["seed"])]["schedule_sha256"], "training schedule")
        models[key] = row["sha256"]
        logs[key] = [sha(root / (key + ".exit.json")), sha(path / "result.json")]
    check(set(models) == set(KEYS) and len(set(models.values())) == len(KEYS), "missing model")
    return dict(schema=2, formal=FORMAL, report=report_hash, source=lock, blind=BLIND,
                excluded=excluded, models=models, logs=logs, device=DEVICE, modes=MODES,
                boundaries=list(BOUNDARIES), python=sys.version, numpy=np.__version__,
                tools={k: sha(ROOT / "tools" / k) for k in TOOLS})


def schedules(seed, excluded, *, split="test"):
    check(arena.TASKS == TASKS and T == arena.T, "arena changed")
    rng = np.random.default_rng(seed)

    def new(n):
        return arena.make_schedule(n, rng, split=split, tasks=("stable",), hold_ms=0,
                                   dt_choices=REG["dt"], near_fraction=0, horizon=T)

    base = new(BASE)
    seen = set(excluded)
    for i in range(BASE):
        while fingerprint(base.objects[i]) in seen:
            replacement = new(1)
            for k in base.__dataclass_fields__:
                if k != "split":
                    getattr(base, k)[i] = getattr(replacement, k)[0]
        seen.add(fingerprint(base.objects[i]))
    ids = np.concatenate((np.repeat(np.arange(BASE), 35), np.repeat(np.arange(BASE), 2),
                          np.repeat(np.arange(BASE), 2), np.repeat(np.arange(16), len(DIGIT))))
    plan = base.subset(ids)
    plan.task[:MAIN] = np.tile(np.arange(7), BASE * 5)
    plan.hold_ms[:MAIN] = np.tile(np.repeat(HOLD, 7), BASE)
    family = ["primary"] * MAIN
    condition = [str(x) for x in plan.hold_ms[:MAIN]]
    source, destinations = base.objects[:, :1], base.objects[:, 1:]
    near = arena.base._distance(source, destinations) <= 4
    close = np.argmax(np.where(near, rng.random(near.shape), -1), axis=1)
    for i in range(MAIN, CLOCK):
        k = ids[i]
        plan.first[i], plan.second[i] = close[k], (close[k] + 1) % 4
        plan.hold_ms[i] = HOLD[1 + k % 4]
        dt = (8, 56)[i % 2]
        first_down = (arena.base._distance(plan.cursor0[i], plan.objects[i, 0]) + 1) // 2
        plan.dt_ms[i, first_down + 1:] = dt
        family.append("clock")
        condition.append(str(dt))
    for i in range(CLOCK, LONG):
        plan.task[i] = arena.RESUME
        plan.pause_steps[i] = REG["long_pause"]["lengths"][ids[i] % 4]
        plan.hold_ms[i] = REG["long_pause"]["hold"][i % 2]
        family.append("pause")
        condition.append(str(plan.pause_steps[i]))
    for i in range(LONG, N):
        k = ids[i]
        plan.first[i], plan.second[i] = close[k], (close[k] + 1) % 4
        plan.hold_ms[i] = REG["distraction"]["hold"]
        plan.dt_ms[i, 1:] = REG["distraction"]["dt"]
        family.append("digit")
        condition.append(DIGIT[(i - LONG) % len(DIGIT)])
    rows = []
    for i in range(N):
        attrs = {k: getattr(plan, k)[i].tolist() for k in base.__dataclass_fields__
                 if k not in ("task", "split")}
        row = dict(layout=int(ids[i]), family=family[i], condition=condition[i],
                   task=TASKS[plan.task[i]], **attrs)
        row["commands"] = utterances(row)
        rows.append(row)
    verify_plan(rows, excluded, split=split)
    return plan, rows


def bind(net, device):
    import torch

    @torch.inference_mode()
    def predictor(rgb, words, dt, prev, state):
        output, state = net.step(torch.as_tensor(rgb, device=device), words,
                                 torch.as_tensor(dt, device=device),
                                 torch.as_tensor(prev, device=device), state)
        estimators = torch.stack([output[k] for k in ("request_ms", "elapsed_ms", "remaining_ms")], 1)
        packed = torch.cat([output["action"], output["target"], estimators], 1)
        return packed.float().cpu().numpy(), state

    return predictor


def record(plan, rows, predict, guarded):
    n = len(rows)
    check(len(plan) == n and plan.horizon == T, "batch shape")
    commands = tuple(np.asarray([r["commands"][k] for r in rows], dtype=object) for k in range(3))
    env = arena.Arena(plan, commands=commands)
    guard = ReleaseGuard(n) if guarded else None
    state = None
    h = {k: np.full((n, T), -1, np.int16) for k in
         ("action", "target", "raw_action", "prev", "dt", "cursor")}
    h["blocked"] = np.zeros((n, T), bool)
    h["words"] = np.full((n, T), "", dtype="<U48")
    h["rgb_sha"] = np.full((n, T), "", dtype="<U64")
    for k, width in (("action_logits", 5), ("target_logits", 96), ("clock", 3)):
        h[k] = np.zeros((n, T, width), np.float32)
    for t in range(T):
        active = np.flatnonzero(env.live)
        if not len(active):
            break
        rgb, words, dt, prev = env.observe()
        h["cursor"][active, t] = env.cursor[active]
        h["prev"][active, t], h["dt"][active, t] = prev[active], dt[active]
        h["words"][active, t] = [words[i] for i in active]
        h["rgb_sha"][active, t] = [hashlib.sha256(rgb[i]).hexdigest() for i in active]
        y, state = predict(rgb, words, dt, prev, state)
        check(y.shape == (n, 104) and y.dtype == np.float32 and np.isfinite(y[active]).all(),
              "bad outputs")
        raw, z = y[:, :5].argmax(1), y[:, 5:101].argmax(1)
        action = guard(raw, words, dt, prev) if guard is not None else raw
        h["raw_action"][active, t] = raw[active]
        h["action"][active, t] = action[active]
        h["blocked"][active, t] = action[active] != raw[active]
        h["action_logits"][active, t] = y[active, :5]
        h["target_logits"][active, t] = y[active, 5:101]
        h["clock"][active, t] = y[active, 101:]
        moving = env.live & (action == arena.MOVE)
        h["target"][moving, t] = z[moving]
        env.step(action, z)
    for k in ("accepted", "released", "canceled", "held", "down", "changed_at", "returned_at"):
        h[k] = getattr(env, k).copy()
    h["outcome"] = env.outcome.astype("<U24")
    h.update({"score_" + k: v for k, v in episode_scores(plan, h).items()})
    return h


def collect(root, folder, checks):
    import torch
    from openskydive.stream_clock.model import load_policy

    started, begin = utc(), time.monotonic()
    paths = {}
    shutil.copyfile(root / "eval/excluded-v1.json", folder / "excluded-v1.json")
    secret = int((root / "eval/blind-v2.seed").read_text("ascii"), 16)
    plan, rows = schedules(secret, read(folder / "excluded-v1.json"))
    write(folder / "plan.json", rows)
    np.save(folder / "palette.npy", arena._TILES, allow_pickle=False)
    inputs = {k: sha(folder / k) for k in ("plan.json", "palette.npy", "excluded-v1.json")}
    batches = [(plan.subset(np.arange(lo, hi)), rows[lo:hi]) for lo, hi in
               zip(BOUNDARIES[:-1], BOUNDARIES[1:], strict=True)]
    for mode in MODES:
        (folder / mode).mkdir()
        for key in KEYS:
            path = root / key / FILE
            check(sha(path) == checks["models"][key], "checkpoint changed")
            net = load_policy(path, DEVICE)
            check(net.variant == key.split("-", 2)[2] and not net.training, "wrong policy")
            predictor = bind(net, DEVICE)
            parts = [record(p, r, predictor, mode == "guard") for p, r in batches]
            hist = {k: np.concatenate([h[k] for h in parts]) for k in parts[0]}
            del parts
            file = f"{mode}/{key}.npz"
            np.savez_compressed(folder / file, **hist)
            paths[file] = sha(folder / file)
            print(mode, key, "primary", hist["score_success"][:MAIN].sum(), "of", MAIN,
                  "elapsed", round(time.monotonic() - begin, 2), flush=True)
            del hist, predictor, net
    torch.cuda.synchronize(DEVICE)
    check(evidence(root, checks["report"]) == checks, "evidence changed during capture")
    return dict(started=started, ended=utc(), inputs=inputs, seal=sha(folder / "seal.json"),
                traces=paths, peak_reserved_mb=torch.cuda.max_memory_reserved(DEVICE) // 2 ** 20)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["seal", "capture"])
    p.add_argument("root", type=Path)
    p.add_argument("--report-sha256", required=True, help="externally confirmed report-v2.json hash")
    p.add_argument("--name", default="blind-v2")
    args = p.parse_args()
    check(args.name.replace("-", "_").isidentifier(), "invalid directory")
    folder = args.root / "eval" / args.name
    checks = evidence(args.root, args.report_sha256)
    seal = folder / "seal.json"
    if args.stage == "seal":
        folder.mkdir(exist_ok=False)
        write(seal, checks)
        print("sealed", len(checks["models"]), sha(seal))
        return
    check(read(seal) == checks and list(folder.iterdir()) == [seal], "seal missing, used or changed")
    meta = configure()
    receipt = collect(args.root, folder, checks)
    write(folder / "receipt.json", dict(runtime=meta, **receipt))
    print("complete", len(receipt["traces"]), "peak reserved MiB",
          receipt["peak_reserved_mb"], sha(folder / "receipt.json"))


if __name__ == "__main__":
    main()
