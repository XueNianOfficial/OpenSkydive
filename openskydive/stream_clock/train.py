"""Paired Stream Clock V2 training, synthetic schedules only."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from openskydive.stream_policy import train as prior
from .arena import TASKS, TRAIN_MS, demonstrations, make_schedule
from .evaluate import development_plan, rollout, summarize, torch_predict
from .model import Policy, SCALE_MS, VARIANTS

save, digest, now = prior.save, prior.digest, prior.now


def sources():
    base = Path(__file__).resolve().parent.parent
    return {p.relative_to(base).as_posix(): digest(p)
            for d in ("stream_policy", "stream_clock") for p in sorted((base / d).glob("*.py"))}


def tensorize(demo, device):
    inputs, labels = prior.tensorize(demo, device)
    for name in ("request_ms", "elapsed_ms"):
        labels[name] = torch.as_tensor(demo[name][:, :inputs[0].shape[1]], device=device)
    return inputs, labels


def objective(outputs, labels, *, aux=True):
    """All clock supervision is training-only. Raw decisions always use network logits."""
    behavior, metrics = prior.objective(outputs, labels)
    valid = labels["valid"].bool()
    held = valid & labels["held"].bool()
    request, elapsed = labels["request_ms"].float(), labels["elapsed_ms"].float()
    timed = held & (request > 0)

    def regress(key, actual, mask):
        error = outputs[key] - actual
        scale = mask.sum().clamp_min(1)
        loss = F.smooth_l1_loss(error / SCALE_MS, torch.zeros_like(error), reduction="none",
                                beta=8./SCALE_MS)
        metrics[key + "_mae"] = (error.detach().abs() * mask).sum() / scale
        return (loss * mask).sum() / scale

    target_loss = regress("request_ms", request, valid)
    clock_loss = regress("elapsed_ms", elapsed, held)
    residual_loss = regress("remaining_ms", request-elapsed, timed)
    temporal = .9 * target_loss + .75 * clock_loss + .75 * residual_loss
    metrics.update(behavior_loss=behavior.detach(), time_loss=temporal.detach())
    return (behavior + temporal if aux else behavior), metrics


def add_schedule(fp, plan):
    """Order-sensitive fingerprint of all generated layout, event, text and timing choices."""
    for key in plan.__dataclass_fields__:
        if key != "split":
            fp.update(np.ascontiguousarray(getattr(plan, key), dtype="<i8").tobytes())


def checkpoint(net, folder, step, seed, manifest):
    path = folder / f"step-{step:06}.pt"
    if path.exists():
        raise FileExistsError(path)
    payload = dict(schema=2, architecture="stream_clock", variant=net.variant, seed=seed,
                   step=step, train_hash=manifest,
                   model={k: v.detach().cpu() for k, v in net.state_dict().items()})
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as f:
        torch.save(payload, f)
    tmp.rename(path)
    return dict(file=path.name, bytes=path.stat().st_size, sha256=digest(path))


def dev_run(net, device, plan, *, guard=False):
    was_training = net.training
    net.eval()
    try:
        hist = rollout(plan, torch_predict(net, device), guard=guard)
        return dict(split="dev", guard=guard, **summarize(plan, hist)), hist
    finally:
        net.train(was_training)


def audit_trace(folder, raw, guarded):
    """Persist both actual trajectories, including unmodified proposed actions."""
    arrays = {f"{tag}_{key}": data[key] for tag, data in (("raw", raw), ("guard", guarded))
              for key in ("action", "raw_action", "blocked", "target", "cursor", "down",
                          "accepted", "held", "released", "changed_at", "returned_at")}
    path = folder / "dev-rollouts.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)
    return digest(path)


def train(spec):
    hashes = sources()
    if spec.lock and json.loads(Path(spec.lock).read_text("utf-8-sig")) != hashes:
        raise ValueError("source mismatch")
    until = datetime.fromisoformat(spec.until) if spec.until else None
    if until and (until.tzinfo is None or now() >= until):
        raise ValueError("expired run or missing time zone")
    device = torch.device(spec.device)
    gpu = device.type == "cuda"
    total = free = 0
    if gpu:
        if spec.device != "cuda:0":
            raise ValueError("use the assigned logical GPU 0")
        free, total = torch.cuda.mem_get_info(0)
        if free < 18*1024**3:
            raise RuntimeError("insufficient free memory")
        torch.cuda.set_per_process_memory_fraction(.45, 0)
        torch.cuda.reset_peak_memory_stats(0)
    torch.manual_seed(spec.seed)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(spec.seed)
    folder = Path(spec.out)
    folder.mkdir(parents=True, exist_ok=False)
    net = Policy(spec.variant).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=spec.lr, weight_decay=.01, fused=gpu)
    n = sum(p.numel() for p in net.parameters())
    info = dict(schema=2, started_utc=now().isoformat(), parameters=n,
                arguments=vars(spec), hashes=hashes, torch=str(torch.__version__),
                numpy=str(np.__version__), cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(0) if gpu else "cpu", free_bytes=free,
                total_bytes=total, training_split="train", development_split="dev",
                selection="last scheduled step", precision="float32 matmul high")
    save(folder / "run.json", info)
    manifest = digest(folder / "run.json")
    curve = folder / "curve.jsonl"
    start = time.perf_counter()
    dev = development_plan(spec.dev_cells, spec.dev_seed)
    plan_hash = hashlib.sha256()
    valid_frames, padded_frames = 0, 0
    seen = np.zeros((len(TASKS), len(TRAIN_MS)+1), dtype=np.int64)
    history, buffer = [], []
    trace = None

    def log(**items):
        items.update(utc=now().isoformat(), seconds=round(time.perf_counter()-start, 5))
        line = json.dumps(items, ensure_ascii=False, allow_nan=False)
        with curve.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
        print(line, flush=True)

    def budget():
        if until and now() >= until:
            return "time"
        if gpu:
            available, capacity = torch.cuda.mem_get_info(0)
            if capacity-available > 20 * 1024**3:
                return "vram"
        return None

    log(phase="init", model=net.variant, parameters=n, manifest=manifest)
    initial, _ = dev_run(net, device, dev)
    log(phase="dev", step=0, dev=initial)
    mark_step, mark = 0, time.perf_counter()
    stop = None
    for step in range(1, spec.steps+1):
        if step % 10 == 1 and (stop := budget()):
            log(phase="budget", step=step-1, reason=stop)
            break
        lr = prior.schedule(step, spec.steps, spec.warmup, spec.lr)
        for group in opt.param_groups:
            group["lr"] = lr
        plan = make_schedule(spec.batch, rng, split="train")
        add_schedule(plan_hash, plan)
        np.add.at(seen, (plan.task, np.searchsorted((0, *TRAIN_MS), plan.hold_ms)), 1)
        demo = demonstrations(plan)
        valid_frames += int(demo["valid"].sum())
        padded_frames += int(demo["valid"].size)
        inputs, labels = tensorize(demo, device)
        opt.zero_grad(set_to_none=True)
        outputs, _ = net(*inputs)
        loss, parts = objective(outputs, labels, aux=net.variant != "no_aux")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            metrics = dict(loss=loss.detach(), norm=norm, **parts, **prior.accuracy(outputs, labels))
            buffer.append(torch.stack(list(metrics.values())))
        freeze = step % spec.save_every == 0 or step == spec.steps or step == 100
        if freeze or step == 1 or step % spec.report == 0:
            avg = torch.stack(buffer).mean(0).cpu().tolist()
            ms = 1000 * (time.perf_counter() - mark) / (step-mark_step)
            stats = dict(zip(metrics, avg, strict=True))
            if gpu:
                stats.update(peak_allocated_mib=torch.cuda.max_memory_allocated(0) / 1024**2,
                             peak_reserved_mib=torch.cuda.max_memory_reserved(0) / 1024**2)
            log(phase="train", step=step, lr=lr, trajectories=step*spec.batch,
                valid_frames=valid_frames, padded_frames=padded_frames, update_ms=ms,
                schedule_sha256=plan_hash.hexdigest(), **stats)
            buffer.clear()
            if freeze:
                model = checkpoint(net, folder, step, spec.seed, manifest)
                raw, raw_hist = dev_run(net, device, dev)
                log(phase="dev", step=step, dev=raw)
                guarded = None
                if step == spec.steps:
                    guarded, safe_hist = dev_run(net, device, dev, guard=True)
                    trace = audit_trace(folder, raw_hist, safe_hist)
                    log(phase="guard_dev", step=step, dev=guarded)
                history.append(dict(step=step, dev=raw, guard=guarded, **model))
                log(phase="saved", step=step, **model)
            mark_step, mark = step, time.perf_counter()
    if hashes != sources():
        raise RuntimeError("source snapshot changed during training")
    complete = bool(not stop and trace and history and history[-1]["step"] == spec.steps)
    save(folder / "result.json", dict(complete=complete, model_hashes=history, manifest=manifest,
         curve_sha256=digest(curve), schedule_sha256=plan_hash.hexdigest(), dev_trace_sha256=trace,
         seconds=time.perf_counter()-start, finished_utc=now().isoformat(), stop_reason=stop,
         selection="last scheduled step", valid_frames=valid_frames, padded_frames=padded_frames,
         per_task_duration={k: dict(zip(map(str, (0, *TRAIN_MS)), row.tolist(), strict=True))
                            for k, row in zip(TASKS, seen, strict=True)}))
    if not complete:
        raise RuntimeError("incomplete training")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=VARIANTS, default="integral")
    ap.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    ap.add_argument("--seed", type=int, default=40271)
    ap.add_argument("--dev-seed", type=int, default=452)
    ap.add_argument("--dev-cells", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--lr", type=float, default=.002)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--report", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lock")
    ap.add_argument("--until")
    spec = ap.parse_args()
    if min(spec.dev_cells, spec.batch, spec.steps, spec.warmup, spec.lr,
           spec.save_every, spec.report) <= 0:
        ap.error("positive training parameters required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train(spec)


if __name__ == "__main__":
    main()
