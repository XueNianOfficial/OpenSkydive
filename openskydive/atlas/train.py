"""Fit the gate, ground frozen Qwen tokens, then distil to the real-time visual branch."""

import argparse
import copy
import json

import torch
from torch.nn import functional as F

from . import OUT, ROOT
from .model import Pointer, Update

NULL = 8.0


def train_gate(data, *, save=True):
    x, y = data["train"].cuda(), data["target"].cuda().float()
    gate = Update(x.mean(0)).cuda()
    opt = torch.optim.AdamW(gate.parameters(), lr=0.005, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 400, eta_min=0.0002)
    gate.train()
    for _ in range(400):
        # Light feature noise acts as regularization for the small Chinese phrasing set.
        noisy = x + 0.01 * torch.randn_like(x)
        loss = F.binary_cross_entropy_with_logits(gate(noisy), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    gate.eval()
    if save:
        torch.save(gate.cpu().state_dict(), OUT / "update.pt")


def with_null(scores, null_score=NULL):
    if isinstance(null_score, torch.Tensor):
        pad = null_score.to(scores.dtype).expand(*scores.shape[:-1], 1)
        return torch.cat([scores, pad], dim=-1)
    return F.pad(scores, (0, 1), value=float(null_score))


def augment_rgb(rgb):
    """Keep the original sub-cell jitter as a noisy translation-invariance target."""
    x = rgb.float()
    b = x.shape[0]
    # Mild brightness/contrast jitter (50% of batch).
    scale = torch.empty((b, 1, 1, 1), device=x.device).uniform_(0.95, 1.05)
    bias = torch.empty((b, 1, 1, 1), device=x.device).uniform_(-4.0, 4.0)
    mask = (torch.rand((b, 1, 1, 1), device=x.device) < 0.5).float()
    x = x * (1.0 + mask * (scale - 1.0)) + mask * bias
    # Simulate JPEG compression / sensor quantization noise (50% of batch).
    nmask = (torch.rand((b, 1, 1, 1), device=x.device) < 0.5).float()
    x = x + nmask * torch.randn_like(x) * 2.5
    # Deliberately keep pre-shift labels and teacher targets. Near a cell
    # boundary a 1-2 px shift can put the center in the adjacent cell.
    if torch.rand(1).item() < 0.4:
        dx = int(torch.randint(-2, 3, (1,)).item())
        dy = int(torch.randint(-2, 3, (1,)).item())
        if dx or dy:
            x = torch.roll(x, shifts=(dy, dx), dims=(1, 2))
    return x.clamp(0.0, 255.0)


def run(distill_weight=0.3, save_name="pointer.pt", fit_gate=True, *, ablate=False):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(379)
    data = torch.load(OUT / "text.pt", weights_only=True)
    if fit_gate:
        # Keep the published training sequence, without replacing live weights.
        train_gate(data, save=not ablate)
    model = Pointer(data["names"]).cuda().to(memory_format=torch.channels_last)
    rgb, z, xy = [t.cuda() for t in torch.load(OUT / "train.pt", weights_only=True)]
    idx = (xy[:, :, 1] // 32) * 20 + xy[:, :, 0] // 32
    labels = idx.masked_fill(idx < 0, 240)

    def fit(stage, steps, weight=0.0):
        visual = stage == "student"
        if visual:
            with torch.no_grad():
                vectors = torch.cat(
                    [model.frozen_tokens(b).half() for b in z.split(32)]
                )
                queries = model.queries().detach()
                null_fixed = model.null_score.detach()
        params = model.student.parameters() if visual else model.parameters()
        opt = torch.optim.AdamW(params, lr=0.0025, fused=True)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, steps, eta_min=0.00015
        )
        for step in range(steps):
            ids = torch.randint(0, 600, (24,), device="cuda")
            if visual:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    keys = model.tokens(augment_rgb(rgb[ids])).float()
                null_s = null_fixed
            else:
                queries = model.queries()
                keys = model.frozen_tokens(z[ids])
                null_s = model.null_score
            scores = with_null(model.scores(queries, keys), null_s)
            loss = F.cross_entropy(scores.flatten(0, 1), labels[ids].flatten())
            if visual and weight > 0:
                loss = loss + weight * (1 - (vectors[ids] * keys).sum(-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            if step % 300 == 0 or step == steps - 1:
                with torch.no_grad():
                    model.eval()
                    feats = (
                        model.tokens(rgb[600:])
                        if visual
                        else model.frozen_tokens(z[600:])
                    )
                    actual = with_null(
                        model.scores(model.queries(), feats), model.null_score
                    ).argmax(-1)
                    diff = actual != labels[600:]
                    cell_err = int(diff.sum())
                    vis_err = int(((actual == 240) != (labels[600:] == 240)).sum())
                    print(
                        stage,
                        step,
                        round(loss.item(), 3),
                        "null",
                        round(float(model.null_score), 3),
                        "dev cell errors",
                        cell_err,
                        "visibility errors",
                        vis_err,
                    )
                    if step == steps - 1:
                        result = {
                            "loss": round(loss.item(), 4),
                            "null_score": round(float(model.null_score), 4),
                            "dev_cell_errors": cell_err,
                            "dev_visibility_errors": vis_err,
                        }
                    model.train()
        return result

    teacher = fit("teacher", 470)

    def student(weight, filename):
        metrics = fit("student", 1400, weight)
        torch.save(model.state_dict(), OUT / filename)
        return {"distill_weight": weight, "teacher": teacher, "student": metrics}

    if not ablate:
        return student(distill_weight, save_name)
    # Share the actual teacher, student initialization and BatchNorm buffers.
    initial = copy.deepcopy(model.student.state_dict())
    # Restore both CPU (shift) and GPU (batch indices, noise and jitter) RNGs.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        control = student(0.0, "ablation_control.pt")
    model.student.load_state_dict(initial)
    treatment = student(distill_weight, "ablation_distilled.pt")
    return {
        "seed": 379,
        "shared_student_initialization_and_rng": True,
        "shared_teacher": True,
        "no_distill": control,
        "with_distill": treatment,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--distill", type=float, default=0.3)
    p.add_argument("--ablate-distill", action="store_true")
    opts = p.parse_args()
    if opts.ablate_distill:
        report = run(distill_weight=opts.distill, ablate=True)
        (ROOT / "research" / "atlas_distill_ablation.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
        )
        print("distill_ablation", report)
    else:
        run(distill_weight=opts.distill)


if __name__ == "__main__":
    main()
