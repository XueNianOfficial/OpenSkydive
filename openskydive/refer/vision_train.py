"""CPU training and threshold fitting for the isolated reference editor."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import PIL
import torch
from torch.nn import functional as F

from .canvas import CASES, SIZES, make_scene
from .vision import FORMAT, K, VisionNet, _chw, bind_inputs, candidates, load_vision, values

OUT = Path("artifacts/refer/vision")
SEEDS = (40211, 40213, 40217)
BATCH = 96
GRID = np.unique(np.r_[np.arange(201)/200, .0001, .001, 1.01])


def gather(split, indices):
    if split not in ("train", "calibration"):
        raise ValueError("Fitting must not open an evaluation split")
    ink, flat, circle = [], [], []
    images, correlations, hits, visible, version = [], [], [], [], []
    start = perf_counter()
    for index, i in enumerate(indices):
        views = []
        for flip in (False, True):
            frame = make_scene(i, split, "stay", flip).frame
            args = frame.before, frame.overlay, frame.proposals
            _, clean, alpha = bind_inputs(*args, False)
            _, mixed, rgb = bind_inputs(*args, True)
            ink.append(alpha)
            flat.append(rgb)
            circle.append(int(flip))
            if not flip:
                views.append(clean)
            views.append(mixed)
        for case in CASES:
            scene = make_scene(i, split, case)
            for code, view in enumerate(views):
                for j, patch in enumerate(view):
                    xy, crops, corr = candidates(patch, scene.frame.now)
                    matches = [scene.hit(x, y, by_order=True) == j for x, y in xy]
                    images.append(crops)
                    correlations.append(corr)
                    hits.append(matches)
                    visible.append(scene.target(j, by_order=True) is not None)
                    version.append(code)
        if (index+1) % 24 == 0 or index+1 == len(indices) or index == 0:
            print(f"{split}: {index+1}/{len(indices)}, {perf_counter()-start:.2f}s", flush=True)
    hits = np.array(hits, bool)
    best = np.where(hits.any(-1), hits.argmax(-1), K)
    return dict(ink=_chw(np.stack(ink)), flat=_chw(np.stack(flat)), circle=torch.tensor(circle),
                images=_chw(np.stack(images)), correlation=torch.from_numpy(np.stack(correlations)),
                hits=hits, visible=np.array(visible), view=np.array(version), label=torch.from_numpy(best))


def calibrate(score, gap, empty, correct, visible):
    """Exact 2D grid search via suffix sums, with zero absent-target releases first."""
    def count(mask):
        choose = mask & ~empty
        bins = np.searchsorted(GRID, score[choose], side="right")-1
        margins = np.searchsorted(GRID, gap[choose], side="right")-1
        if (bins < 0).any() or (margins < 0).any():
            raise ValueError("Scores and separation must be nonnegative")
        hist = np.zeros((len(GRID), len(GRID)), np.int64)
        np.add.at(hist, (bins, margins), 1)
        return hist[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]

    good, wrong, unsafe = count(correct), count(visible & ~correct), count(~visible)
    keep = unsafe == 0
    keep &= good == good[keep].max()
    keep &= wrong == wrong[keep].min()
    i, j = np.argwhere(keep)[0]
    return (float(GRID[i]), float(GRID[j])), dict(
        n=int(len(visible)), present=int(visible.sum()), correct=int(good[i, j]),
        wrong_visible=int(wrong[i, j]), wrong_absent=int(unsafe[i, j]),
    )


@torch.inference_mode()
def thresholds(net, dataset):
    net.eval()
    images = dataset["images"]
    corr = dataset["correlation"]
    output = torch.cat([net.search(x, r) for x, r in zip(images.split(BATCH), corr.split(BATCH), strict=True)])
    thresholds, report = {}, {}
    for method in ("ncc", "learned", "no_overlay"):
        pick = (dataset["view"] != 0) if method == "no_overlay" else (dataset["view"] == 0)
        winner, confidence, margin, empty = values(output[pick], corr.numpy()[pick], method)
        correct = dataset["hits"][pick][np.arange(len(winner)), winner]
        thresholds[method], report[method] = calibrate(
            confidence, margin, empty, correct, dataset["visible"][pick],
        )
    return thresholds, report


def fit(seed, train, marker_steps, epochs):
    torch.manual_seed(seed)
    model = VisionNet().train()
    optimizer = torch.optim.Adam([*model.alpha.parameters(), *model.flat.parameters()], lr=.01)
    for _ in range(marker_steps):
        alpha = model.alpha(train["ink"])
        rgb = model.flat(train["flat"])
        loss = F.cross_entropy(alpha, train["circle"]) + F.cross_entropy(rgb, train["circle"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    opt = torch.optim.Adam(model.search.parameters(), lr=.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    class_weight = torch.tensor([1.]*K+[3.])
    view_weight = torch.from_numpy(np.where(train["view"] == 0, 2., 1.).astype(np.float32))
    for epoch in range(epochs):
        loss_sum = 0.
        for rows in torch.randperm(len(train["images"])).split(BATCH):
            logits = model.search(train["images"][rows], train["correlation"][rows])
            err = F.cross_entropy(logits, train["label"][rows], weight=class_weight, reduction="none")
            loss = (err*view_weight[rows]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach())*len(rows)
        scheduler.step()
        if epoch == 0 or (epoch+1) % 6 == 0:
            print(f"{seed}: {epoch+1}/{epochs}, train loss {loss_sum/len(view_weight):.6f}", flush=True)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT, help="Fresh evidence directory for a reproduction")
    args = parser.parse_args()
    seeds = SEEDS[:1] if args.smoke else SEEDS
    n = 2 if args.smoke else SIZES["train"]
    split = "train" if args.smoke else "calibration"
    cal_ids = [2] if args.smoke else range(SIZES[split])
    marker_steps, epochs = (12, 1) if args.smoke else (160, 18)
    root = args.out/"smoke" if args.smoke else args.out
    root.mkdir(parents=True, exist_ok=True)
    files = [root/f"{seed}.pt" for seed in seeds] + [root/"training.json", root/"development.json"]
    if any(f.exists() for f in files):
        raise FileExistsError("Existing training output. Use a fresh --out directory.")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = perf_counter()
    train = gather("train", range(n))
    calibration = gather(split, cal_ids)
    report = dict(
        format=FORMAT, smoke=args.smoke, train_scenes=n, calibration_split=split,
        calibration_scenes=len(cal_ids), training_queries=len(train["images"]),
        marker_steps=marker_steps, epochs=epochs, batch=BATCH, device="cpu",
        torch=torch.__version__, numpy=np.__version__, cv2=cv2.__version__, pillow=PIL.__version__,
        seconds_gather=perf_counter()-started, models=[],
    )
    for seed in seeds:
        start = perf_counter()
        model = fit(seed, train, marker_steps, epochs)
        limits, metrics = thresholds(model, calibration)
        path = root/f"{seed}.pt"
        torch.save(dict(format=FORMAT, seed=seed, weights=model.state_dict(), thresholds=limits), path)
        loaded = load_vision(path)
        row = dict(seed=seed, seconds_fit_and_calibrate=perf_counter()-start,
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size,
                   parameters=sum(p.numel() for p in loaded.model.parameters()),
                   thresholds=limits, calibration=metrics)
        report["models"].append(row)
        print(json.dumps(row), flush=True)
    report["seconds_total"] = perf_counter()-started
    with (root/"training.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
