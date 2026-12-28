"""Train only on generated trajectories. No desktop or model service access."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from .model import Policy, VARIANTS, encode_text


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(p, data):
    with p.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def now():
    return datetime.now(timezone.utc)


def tensorize(demo, device):
    # Remove only the common post-terminal suffix. Every live trial is retained.
    t = np.flatnonzero(demo["valid"].any(0))[-1] + 1
    def tensor(k):
        return torch.as_tensor(np.ascontiguousarray(demo[k][:, :t]), device=device)

    text = encode_text([row[:t] for row in demo["text"]], device)
    inputs = tensor("rgb"), text, tensor("dt_ms"), tensor("prev_action")
    y = {k:tensor(k) for k in ("valid","action","target","held","goal","source","cursor","destination")}
    return inputs, y


def objective(out, y):
    valid = y["valid"].bool()

    def ce(logits, truth, weights=None):
        labels = truth.long().masked_fill(~valid, -100)
        weight = None if weights is None else logits.new_tensor(weights)
        terms = F.cross_entropy(logits.flatten(0,1), labels.flatten(), weight=weight,
                                reduction="none", ignore_index=-100)
        return terms.sum() / (labels != -100).sum().clamp_min(1)

    dest = y["destination"]
    parts = {
        "action": ce(out["action"], y["action"], (1.6,1.,2.,2.,3.)),
        "move": ce(out["target"], y["target"].masked_fill(y["action"] != 1, -100)),
        "source": ce(out["maps"][:,:,0], y["source"].masked_fill(y["held"].bool(), 96)),
        "destination": ce(out["maps"][:,:,1], dest.masked_fill(dest < 0, 96)),
        "cursor": ce(out["maps"][:,:,2], y["cursor"]),
        "goal": ce(out["goal"], y["goal"]),
        "held": ce(out["held"], y["held"]),
    }
    loss = (parts["action"] + parts["move"] + .25 * (parts["source"] + parts["cursor"])
            + .6*parts["destination"] + .35*parts["goal"] + .25*parts["held"])
    return loss, {k:v.detach() for k,v in parts.items()}


def accuracy(pred, y):
    valid = y["valid"].bool()
    def frac(ok, mask):
        return (ok & mask).sum() / mask.sum().clamp_min(1)
    move = valid & y["action"].eq(1)
    action_ok = pred["action"].argmax(-1).eq(y["action"])
    point_ok = pred["target"].argmax(-1).eq(y["target"])
    return {"demo_action": frac(action_ok, valid), "demo_point": frac(point_ok, move),
            "demo_joint": frac(action_ok & (~move | point_ok), valid)}


def checkpoint(model, directory, variant, seed, step, train_hash):
    final = directory / f"step-{step:06}.pt"
    if final.exists():
        raise FileExistsError(final)
    work = final.with_suffix(".partial")
    with work.open("xb") as f:
        torch.save(dict(schema=1, variant=variant, seed=seed, step=step, train_hash=train_hash,
                        model={k:v.detach().cpu() for k,v in model.state_dict().items()}), f)
    work.rename(final)
    return {"file":final.name, "sha256":digest(final), "bytes":final.stat().st_size}


def schedule(step, steps, warmup, lr):
    if step <= warmup:
        return lr * (.1 + .9*step/warmup)
    return lr * (.1 + .45*(1+math.cos(math.pi*(step-warmup)/(steps-warmup))))


def train(spec):
    from .arena import demo_batch
    from .evaluate import validation

    directory = Path(spec.out).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent
    def collect():
        return {p.name:digest(p) for p in sorted(source.glob("*.py"))}
    hashes = collect()
    if spec.lock and json.loads(Path(spec.lock).read_text(encoding="utf-8-sig")) != hashes:
        raise RuntimeError("source set differs from pre-registered snapshot")
    stop = datetime.fromisoformat(spec.until) if spec.until else None
    if stop and (stop.tzinfo is None or now() >= stop):
        raise ValueError("expired run or unspecified time zone")
    device = torch.device(spec.device)
    gpu = device.type == "cuda"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(spec.seed)
    rng = np.random.default_rng(spec.seed)
    torch.set_float32_matmul_precision("high")
    total = free = 0
    if gpu:
        if spec.device != "cuda:0":
            raise ValueError("use only assigned GPU 0")
        free, total = torch.cuda.mem_get_info(0)
        if free < 18*1024**3:
            raise RuntimeError("insufficient free memory for this session")
        torch.cuda.set_per_process_memory_fraction(.45, 0)
        torch.cuda.reset_peak_memory_stats(0)

    model = Policy(spec.variant).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=.01, fused=gpu)
    metadata = dict(started_utc=now().isoformat(), arguments=vars(spec), hashes=hashes,
                    parameters=sum(p.numel() for p in model.parameters()),
                    torch=str(torch.__version__), numpy=str(np.__version__),
                    cuda=torch.version.cuda, device=torch.cuda.get_device_name(0) if gpu else "cpu",
                    free_bytes=free, total_bytes=total, selection="last scheduled step",
                    training_split="train", development_split="dev")
    save(directory/"run.json", metadata)
    manifest = digest(directory/"run.json")
    start = time.perf_counter()
    buffer = []
    mark_step = 0
    valid_count = 0
    history = []

    def status(row):
        row.update(utc=now().isoformat(), seconds=round(time.perf_counter()-start,4))
        with (directory/"curve.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            line = json.dumps(row, ensure_ascii=False, allow_nan=False)
            f.write(line+"\n")
        print(line, flush=True)

    def check_budget():
        if stop and now() >= stop:
            return "time"
        if gpu:
            free, total = torch.cuda.mem_get_info(0)
            if total-free > 20*1024**3:
                return "vram"
        return None

    def validate(step):
        was_training = model.training
        model.eval()
        with torch.inference_mode():
            scores = validation(model, n_per_task=spec.dev_n, seed=spec.dev_seed, device=str(device))
        model.train(was_training)
        status({"phase":"dev", "step":step, "dev":scores})
        return scores

    status({"phase":"init","model":spec.variant,"seed":spec.seed,
            "parameters":metadata["parameters"],"manifest":manifest})
    validate(0)
    reason = None
    mark = time.perf_counter()
    for step in range(1,spec.steps+1):
        if step % 10 == 1:
            reason = check_budget()
            if reason:
                status({"phase":"budget","step":step-1,"reason":reason})
                break
        lr = schedule(step, spec.steps, spec.warmup, spec.lr)
        for group in opt.param_groups:
            group["lr"] = lr
        demo = demo_batch(spec.batch, rng, split="train")
        inputs, labels = tensorize(demo, device)
        valid_count += int(demo["valid"].sum())
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=gpu and spec.bf16):
            outputs, _ = model(*inputs)
        loss, parts = objective(outputs, labels)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            metrics = {"loss":loss.detach(),"norm":norm, **parts, **accuracy(outputs,labels)}
            buffer.append(torch.stack(list(metrics.values())))
        if (step % spec.report == 0 or step % spec.save_every == 0
                or step == spec.steps or step in (1,100)):
            avg = torch.stack(buffer).mean(0).cpu().tolist()
            elapsed = time.perf_counter()-mark
            row = dict(phase="train", step=step, lr=lr, trajectories=step*spec.batch,
                       valid_frames=valid_count, update_ms=1000*elapsed/(step-mark_step),
                       **dict(zip(metrics, avg, strict=True)))
            if gpu:
                row.update(peak_allocated_mb=torch.cuda.max_memory_allocated(0) / 1024**2,
                           peak_reserved_mb=torch.cuda.max_memory_reserved(0) / 1024**2)
            status(row)
            buffer.clear()
            if step % spec.save_every == 0 or step == spec.steps or step == 100:
                frozen = checkpoint(model, directory, spec.variant, spec.seed, step, manifest)
                dev = validate(step)
                status({"phase":"saved", "step":step, **frozen})
                history.append(dict(step=step, dev=dev, **frozen))
            mark_step, mark = step, time.perf_counter()

    if collect() != hashes:
        raise RuntimeError("source set changed during training")
    complete = bool(not reason and history and history[-1]["step"] == spec.steps)
    result = dict(finished_utc=now().isoformat(), complete=complete, stop_reason=reason,
                  selection="last scheduled step", model_hashes=history, manifest=manifest,
                  seconds=time.perf_counter()-start, curve_sha256=digest(directory/"curve.jsonl"))
    save(directory / "result.json", result)
    if not complete:
        raise RuntimeError(f"incomplete training due to {reason}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="hybrid")
    parser.add_argument("--device", choices=("cuda:0","cpu"), default="cpu")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=28565)
    parser.add_argument("--dev-seed", type=int, default=123)
    parser.add_argument("--dev-n", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--report", type=int, default=100)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--lock", help="expected json map of package filenames to sha256")
    parser.add_argument("--until", help="stop no later than ISO time with explicit time zone")
    spec = parser.parse_args()
    if min(spec.steps, spec.batch, spec.warmup, spec.dev_n, spec.save_every, spec.report) < 1:
        parser.error("positive batch sizes and intervals required")
    train(spec)


if __name__ == "__main__":
    main()
