"""V1 private end-to-end capture. See stream_policy_blind.md for the protocol.

Only the real model runs in capture mode. There is no expert, retry, planner,
action mask, policy selection, fallback release, correction or automatic cleanup.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np

from openskydive.stream_policy import arena
from openskydive.stream_policy.evaluate import episode_scores
from tools.stream_policy_blind_score import (
    BASE, BLIND, BOOT_SEED, CASES, KEYS, MODES, REGISTRATION, REPORT, SAMPLES, SEEDS,
    T, TASKS, VARIANTS, check, read, sha, verify_plan, write,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("stream_policy_blind.py", "stream_policy_blind_score.py")
CHECKPOINT = "step-001000.pt"
DEVICE = "cuda:0"


def utc():
    return datetime.now(timezone.utc).isoformat()


def evidence(root):
    check(sha(root / "formal-v1.json") == REGISTRATION, "registration")
    check(sha(root / "report-v1.json") == REPORT, "training report")
    check(sha(root / "eval/blind-v1.json") == BLIND, "blind commitment")
    check(sha(root / "eval/blind-v1.seed") == read(root / "eval/blind-v1.json")["blind_sha256"],
          "private seed verification")
    spec = read(root / "formal-v1.json")
    report = read(root / "report-v1.json")
    check(report["registration"] == REGISTRATION and spec["seeds"] == list(SEEDS)
          and spec["variants"] == list(VARIANTS), "registered treatments")
    check(sha(root / "source-v1.json") == spec["source_manifest"], "source lock")
    lock = read(root / "source-v1.json")
    package = ROOT / "openskydive/stream_policy"
    check(lock == {p.name: sha(p) for p in package.glob("*.py")}, "package modified")
    check(Path(arena.__file__).resolve() == package / "arena.py", "incorrect import root")
    models, logs = {}, {}
    for row in report["runs"]:
        key = row["key"]
        check(key in KEYS and key not in models and key == f"v1-{row['seed']}-{row['variant']}",
              "unexpected model")
        path = root / key
        end, result = read(root / (key + ".exit.json")), read(path / "result.json")
        final = result["model_hashes"][-1]
        check(result["complete"] and result["stop_reason"] is None and end["eligible"]
              and end["code"] == 0 and end["seed"] == row["seed"]
              and end["variant"] == row["variant"], "training incomplete")
        check(final["step"] == 1000 and final["file"] == row["file"] == CHECKPOINT
              and end["sha256"] == final["sha256"] == row["sha256"] == sha(path / CHECKPOINT),
              "wrong model")
        check(sha(path / "run.json") == row["manifest"] == result["manifest"]
              and sha(path / "curve.jsonl") == row["curve"] == result["curve_sha256"],
              "inconsistent training logs")
        models[key] = row["sha256"]
        logs[key] = [sha(root / (key + ".exit.json")), sha(path / "result.json")]
    check(set(models) == set(KEYS), "incomplete model cohort")
    return dict(schema=1, registration=REGISTRATION, report=REPORT, blind=BLIND, source=lock,
                models=models, logs=logs, scripts={p: sha(ROOT / "tools" / p) for p in SCRIPTS},
                modes=list(MODES), cases=list(CASES), bootstrap=[BOOT_SEED, SAMPLES],
                device=DEVICE, precision=spec["dtype"], numpy=np.__version__, python=sys.version)


def make_plan(seed, split="test"):
    rng = np.random.default_rng(seed)
    base = arena.make_schedule(BASE, rng, split=split, tasks=("stable",))
    check(arena.T == T and arena.TASKS == TASKS, "unexpected environment contract")
    plan = base.subset(np.repeat(np.arange(BASE), 12))
    plan.task[:] = np.tile([*range(8), 6, 6, 0, 5], BASE)
    near = arena._distance(base.objects[:, :1], base.objects[:, 1:]) <= 4
    chosen = np.argmax(np.where(near, rng.random((BASE, 4)), -1), axis=1)
    for j, dt in ((8, 12), (9, 52)):
        plan.first[j::12] = chosen
        plan.second[j::12] = (chosen + 1) % 4
        plan.dt_ms[j::12, 1:] = dt
    plan.first[10::12], plan.second[10::12] = base.second, base.first
    plan.pause_steps[11::12] = rng.integers(8, 11, size=BASE)
    return plan


def export(plan):
    text = arena._commands(plan)
    rows = []
    for i, task in enumerate(plan.task):
        row = {k: getattr(plan, k)[i].tolist() for k in plan.__dataclass_fields__
               if k not in ("split", "task")}
        rows.append(dict(layout=i // 12, case=CASES[i % 12], task=TASKS[task],
                         commands=[x[i] for x in text], **row))
    return rows


def erase_markers(env):
    """Replace exactly the four white 2x2 corners with the underlying artwork."""
    tiles = arena._TILES
    clean = np.where((tiles == 250).all(-1, keepdims=True), tiles[np.arange(24) % 8], tiles)
    data = clean[env._codes()].reshape(-1, 8, 12, 8, 8, 3)
    return data.swapaxes(2, 3).reshape(-1, 64, 96, 3)


def record(plan, predict, mode):
    check(mode in MODES, "unknown intervention")
    env = arena.Arena(plan)
    b = len(plan)
    h = {field: np.full((b, T), -1, np.int64)
         for field in ("action", "target", "cursor", "prev", "dt")}
    h["words"] = np.full((b, T), "", dtype="<U96")
    h["rgb_sha"] = np.full((b, T), "", dtype="<U64")
    h["action_logits"] = np.zeros((b, T, 5), np.float32)
    h["target_logits"] = np.zeros((b, T, 96), np.float32)
    state, queue = None, [""] * b
    for t in range(T):
        active = np.flatnonzero(env.live)
        if not len(active):
            break
        rgb, words, dt, prev = env.observe()
        if mode == "hide_cursor":
            rgb = erase_markers(env)
        if mode == "no_state":
            state = None
        if mode == "delay_updates" and t:
            words, queue = queue, words
        if mode == "drop_updates" and t:
            words = [""] * b
        if mode == "constant_dt" and t:
            dt.fill(32)
        h["cursor"][active, t] = env.cursor[active]
        h["prev"][active, t], h["dt"][active, t] = prev[active], dt[active]
        h["words"][active, t] = [words[i] for i in active]
        h["rgb_sha"][active, t] = [hashlib.sha256(rgb[i]).hexdigest() for i in active]
        x, z, state = predict(rgb, words, dt, prev, state)
        check(x.shape == (b, 5) and z.shape == (b, 96) and x.dtype == z.dtype == np.float32,
              "output format")
        check(np.isfinite(x[active]).all() and np.isfinite(z[active]).all(), "invalid score")
        h["action_logits"][active, t], h["target_logits"][active, t] = x[active], z[active]
        action, target = x.argmax(1), z.argmax(1)
        h["action"][active, t] = action[active]
        moving = env.live & (action == arena.MOVE)
        h["target"][moving, t] = target[moving]
        env.step(action, target)
    for field in ("accepted", "released", "canceled", "held", "down", "changed_at", "returned_at"):
        h[field] = getattr(env, field).copy()
    h["outcome"] = env.outcome.astype("<U24")
    h.update({"score_" + k: v for k, v in episode_scores(plan, h).items()})
    return h


def bind(model, device):
    import torch

    @torch.inference_mode()
    def predict(rgb, words, dt, prev, state):
        scores, state = model.step(torch.as_tensor(rgb, device=device), words,
                                   torch.as_tensor(dt, device=device),
                                   torch.as_tensor(prev, device=device), state)
        logits = torch.cat((scores["action"], scores["target"]), -1).float().cpu().numpy()
        return logits[:, :5], logits[:, 5:], state

    return predict


def configure():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_device(DEVICE)
    free, total = torch.cuda.mem_get_info(DEVICE)
    check(free > 20 * 2 ** 30, "GPU memory busy")
    torch.cuda.set_per_process_memory_fraction(18 * 2 ** 30 / total, DEVICE)
    return dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(DEVICE),
                free_mb=free // 2 ** 20)


def collect(root, folder, checks):
    import torch
    from openskydive.stream_policy.model import load_policy

    started = utc()
    run = time.monotonic()
    paths = {}
    seed = int((root / "eval/blind-v1.seed").read_text("ascii").strip(), 16)
    plan = make_plan(seed)
    rows = export(plan)
    verify_plan(rows)
    write(folder / "plan.json", rows)
    np.save(folder / "palette.npy", arena._TILES, allow_pickle=False)
    for mode in MODES:
        (folder / mode).mkdir()
        for key in KEYS:
            path = root / key / CHECKPOINT
            check(sha(path) == checks["models"][key], "unexpected checkpoint")
            net = load_policy(path, DEVICE)
            check(net.variant == key.split("-", 2)[2] and not net.training, "wrong variant")
            hist = record(plan, bind(net, DEVICE), mode)
            name = mode + "/" + key + ".npz"
            np.savez_compressed(folder / name, **hist)
            paths[name] = sha(folder / name)
            print(mode, key, "n", len(plan), "primary", hist["score_success"].reshape(-1, 12)
                  [:, :8].sum(), "elapsed", round(time.monotonic() - run, 2), flush=True)
            del net, hist
    torch.cuda.synchronize(DEVICE)
    check(evidence(root) == checks, "source, model or registration changed during evaluation")
    return dict(started=started, ended=utc(), seal=sha(folder / "seal.json"), traces=paths,
                plan=sha(folder / "plan.json"), palette=sha(folder / "palette.npy"),
                peak_reserved_mb=torch.cuda.max_memory_reserved(DEVICE) // 2 ** 20)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["seal", "capture"])
    p.add_argument("root", type=Path, help="private directory containing formal-v1.json")
    p.add_argument("--name", default="blind-v1", help="new run folder inside ROOT/eval")
    args = p.parse_args()
    check(args.name.isidentifier() or args.name.replace("-", "_").isidentifier(), "run name")
    folder = args.root / "eval" / args.name
    checks = evidence(args.root)
    seal = folder / "seal.json"
    if args.stage == "seal":
        folder.mkdir(exist_ok=False)
        write(seal, checks)
        print("sealed", len(checks["models"]), sha(seal))
        return
    check(read(seal) == checks and list(folder.iterdir()) == [seal], "missing/changed/used seal")
    meta = configure()
    receipt = collect(args.root, folder, checks)
    write(folder / "receipt.json", dict(runtime=meta, **receipt))
    print("capture complete", len(receipt["traces"]), "peak reserved MiB",
          receipt["peak_reserved_mb"], sha(folder / "receipt.json"))


if __name__ == "__main__":
    main()
