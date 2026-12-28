"""Train an offline causal desktop policy. Only signed training partitions are read."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .data import Partition, distinct_batches, fingerprint, minibatch, sha256, transfer
from .loss import class_weights, objective
from .model import CLASSES, Policy, SIZES


PROOFS = {
    "working-set.json": "91578fb94231b511beca54c3ac3a0f0f6b93c28fc0fafc33d77fb20f4b197d49",
    "audit.json": "ee4954db9ce228f2c335fbf3e59d7cc5d32cc3cf29d72555b7864936a802fac7",
}
TRAIN_HASHES = {
    "agentnet": "0a32ddc1ad61430201fea155b1a69ad26fa112d272c841d291e1af2b10f37539",
    "video": "26edd1d3e36e5174d793ceaa4ce5e99ca28035417d7c657bca553aa86c25d5c8",
}
DEV_HASHES = {
    "agentnet": "2b30f9083b5c73af1af865028f135dd3aa2f7efa2dcb0eccb037ba8dbb0aa0ef",
    "video": "d039b8e4846e210feeac3b681f356d7e090cf82c10d2a014a61f42ad642e3e39",
}


def verify_data(root):
    if any(sha256(root / "data-reports" / k) != v for k, v in PROOFS.items()):
        raise ValueError("unexpected working set or audit")


def read_partition(root, kind, split):
    part = Partition(root / "processed", kind, split)
    expected = TRAIN_HASHES if split == "train" else DEV_HASHES
    if part.sidecar_sha != expected[kind]:
        raise ValueError("unrecognized data sidecar")
    return part


def source_hashes():
    base = Path(__file__).resolve().parent.parent
    dependencies = ("desktop_data/__init__.py", "desktop_data/common.py", "desktop_data/actions.py",
                    "desktop_policy/__init__.py", "desktop_policy/model.py", "desktop_policy/data.py",
                    "desktop_policy/loss.py", "desktop_policy/train.py")
    return {name: sha256(base / name) for name in dependencies}


def now():
    return datetime.now(timezone.utc)


def save(path, record):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(record, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def checkpoint(net, directory, step, seed, mode, manifest):
    path = directory / f"step-{step:06}.pt"
    if path.exists():
        raise FileExistsError(path)
    payload = dict(schema="desktop_policy_v1", classes=CLASSES, size=net.size,
                   step=step, seed=seed, mode=mode, manifest=manifest,
                   model={k: p.detach().cpu() for k, p in net.state_dict().items()})
    temp = path.with_suffix(".partial")
    with temp.open("xb") as f:
        torch.save(payload, f)
    temp.rename(path)
    return dict(step=step, file=path.name, bytes=path.stat().st_size, sha256=sha256(path))


def learning_rate(step, steps, warmup, peak):
    if step <= warmup:
        return peak * (.1 + .9*step/warmup)
    return peak * (.1 + .45*(1+math.cos(math.pi*(step-warmup)/(steps-warmup))))


def batch_stream(agent, order, video=None, order_video=None):
    """Bounded one-batch host prefetch. The caller still controls all training order."""
    def get(i):
        return minibatch(agent, order[i], video, None if order_video is None else order_video[i])

    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(get, 0)
        for i in range(len(order)):
            x, y = pending.result()
            if i+1 < len(order):
                pending = executor.submit(get, i+1)
            yield x, y


def train(cfg):
    started = now()
    begin = time.perf_counter()
    root, directory = Path(cfg.root), Path(cfg.out)
    if directory.exists():
        raise FileExistsError(directory)
    mixed = cfg.mode == "mixed"
    deadline = datetime.fromisoformat(cfg.until) if cfg.until else None
    if deadline and (deadline.tzinfo is None or started >= deadline):
        raise ValueError("past deadline or missing time zone")
    sources = source_hashes()
    if cfg.lock and json.loads(Path(cfg.lock).read_text("utf-8-sig")) != sources:
        raise ValueError("unregistered training code")
    verify_data(root)
    device = torch.device(cfg.device)
    cuda = device.type == "cuda"
    if cuda:
        if cfg.device != "cuda:0":
            raise ValueError("expected logical CUDA device 0")
        free, capacity = torch.cuda.mem_get_info(0)
        if free < 24*1024**3:
            raise RuntimeError("insufficient free device memory")
        torch.cuda.set_per_process_memory_fraction(min(.8, 22*1024**3/capacity), 0)
        torch.cuda.reset_peak_memory_stats(0)
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    agent = read_partition(root, "agentnet", "train")
    order = distinct_batches(agent, cfg.batch, cfg.steps, cfg.seed)
    video = order_video = None
    if mixed:
        video = read_partition(root, "video", "train")
        order_video = distinct_batches(video, cfg.video_batch, cfg.steps, cfg.seed+100000)
    net = Policy(cfg.size).to(device, memory_format=torch.channels_last)
    parameters = sum(p.numel() for p in net.parameters() if p.requires_grad)
    counts = torch.from_numpy(np.bincount(agent.action, minlength=len(CLASSES)))
    weights = class_weights(counts).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=.02, fused=cuda)
    directory.mkdir(parents=True, exist_ok=False)
    fixed_padding = net.language.embedding.embedding_dim + net.memory.action.embedding_dim
    meta = dict(started_utc=started.isoformat(), arguments=vars(cfg), parameters=parameters,
                padding_entries=fixed_padding, nonpadding_entries=parameters-fixed_padding,
                device=torch.cuda.get_device_name(0) if cuda else "cpu", classes=CLASSES,
                torch=str(torch.__version__), numpy=str(np.__version__), cuda=torch.version.cuda,
                precision="autocast bfloat16 with FP32 weights" if cuda else "float32",
                source=sources, proofs=PROOFS, agent=agent.stats(),
                video=video.stats() if mixed else None, classes_train=counts.tolist(),
                weights=weights.detach().cpu().tolist(), selection="last scheduled step",
                agent_order=fingerprint(agent.indices[order]),
                video_order=fingerprint(video.indices[order_video]) if mixed else None,
                unique_agent=len(np.unique(order)), unique_video=len(np.unique(order_video)) if mixed else 0,
                agent_pairs=int((agent.prev[order] >= 0).sum()),
                agent_change_targets=int((agent.nxt[order] >= 0).sum()),
                video_change_targets=int(order_video.size) if mixed else 0)
    save(directory / "run.json", meta)
    manifest = sha256(directory / "run.json")
    curve = directory / "curve.jsonl"

    def log(phase, **items):
        line = json.dumps(dict(phase=phase, utc=now().isoformat(),
                               wall_s=time.perf_counter()-begin, **items), allow_nan=False)
        with curve.open("a", encoding="utf8", newline="\n") as f:
            f.write(line+"\n")
        print(line, flush=True)

    def check_budget():
        if deadline and now() >= deadline:
            return "time"
        if cuda:
            avail, total = torch.cuda.mem_get_info(0)
            if total-avail > 26*1024**3 or torch.cuda.max_memory_reserved(0) > 22*1024**3:
                return "memory"
        return None

    log("init", manifest=manifest, size=net.size, mode=cfg.mode, seed=cfg.seed,
        parameters=parameters, agent_order=meta["agent_order"], video_order=meta["video_order"])
    records, buffer, active = [], [], None
    previous, update_seconds = 0, 0.
    reason = None
    batch_n = cfg.batch + (cfg.video_batch if mixed else 0)
    mark = time.perf_counter()
    for step, (host_x, host_y) in enumerate(batch_stream(agent, order, video, order_video), 1):
        if step % 10 == 1 and (reason := check_budget()):
            log("budget", step=step-1, reason=reason)
            break
        lr = learning_rate(step, cfg.steps, cfg.warmup, cfg.lr)
        for group in opt.param_groups:
            group["lr"] = lr
        x = transfer(host_x, device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cuda):
            outputs = net(**x)
        # The targets are transferred only after computing all forward outputs.
        y = transfer(host_y, device)
        loss, metrics = objective(outputs, x["rgb"], y, weights)
        loss.backward()
        if step == 1:
            active = sum(p.numel() for p in net.parameters() if p.grad is not None)
            if active != parameters:
                raise RuntimeError("disconnected trainable module")
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        metrics.update(loss=loss.detach(), gradient_norm=norm)
        buffer.append(torch.stack(list(metrics.values())))

        freeze = step == 100 or step == cfg.steps or step % cfg.save_every == 0
        if freeze or step == 1 or step % cfg.report == 0:
            values = torch.stack(buffer).mean(0).cpu().tolist()
            seconds = time.perf_counter() - mark
            update_seconds += seconds
            speed = (step-previous)/seconds
            stats = dict(zip(metrics, values, strict=True))
            if cuda:
                stats.update(peak_allocated_mib=torch.cuda.max_memory_allocated(0)/1024**2,
                             peak_reserved_mib=torch.cuda.max_memory_reserved(0)/1024**2)
            log("train", step=step, lr=lr, agent_examples=step*cfg.batch,
                video_examples=step*(batch_n-cfg.batch), parameters_with_grad=active,
                agent_per_s=cfg.batch*speed, anchors_per_s=batch_n*speed,
                update_ms=1000/speed, **stats)
            buffer.clear()
            if freeze:
                entry = checkpoint(net, directory, step, cfg.seed, cfg.mode, manifest)
                records.append(entry)
                log("saved", **entry)
            previous, mark = step, time.perf_counter()
    if source_hashes() != sources:
        raise RuntimeError("training source changed")
    complete = bool(not reason and records and records[-1]["step"] == cfg.steps)
    save(directory / "result.json", dict(complete=complete, stop_reason=reason,
         manifest=manifest, model_hashes=records, curve_sha256=sha256(curve),
         seconds=time.perf_counter()-begin, update_s=update_seconds,
         finished_utc=now().isoformat(), parameters_with_grad=active))
    if not complete:
        raise RuntimeError("run interrupted by budget")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    ap.add_argument("--size", choices=SIZES, required=True)
    ap.add_argument("--mode", choices=("plain", "mixed"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--warmup", type=int, default=180)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--video-batch", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--report", type=int, default=100)
    ap.add_argument("--lr", type=float, default=.0004)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lock")
    ap.add_argument("--until")
    cfg = ap.parse_args()
    if min(cfg.steps, cfg.warmup, cfg.batch, cfg.video_batch, cfg.save_every, cfg.report, cfg.lr) <= 0:
        ap.error("expected positive batch, step and optimizer values")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train(cfg)


if __name__ == "__main__":
    main()
