"""Post-training attribution on calibration only. Model and thresholds remain read-only."""

from pathlib import Path
import hashlib
import json
import cv2
import numpy as np
import torch
from openskydive.refer.vision_train import BATCH, SEEDS, gather
from openskydive.refer.vision import load_vision, values

def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    folder = Path("artifacts/refer/vision")
    dest = folder / "calibration_attribution.json"
    if dest.exists():
        raise FileExistsError("Output exists")
    train = json.loads((folder / "training.json").read_text(encoding="utf8"))
    ds = gather("calibration", range(48))
    pick = ds["view"] == 0
    x, corr = ds["images"][pick], ds["correlation"][pick]
    truth, visible = ds["hits"][pick], ds["visible"][pick]
    possible = truth.any(-1)
    stats = dict(n=len(visible), scenes=48, visible=int(visible.sum()), top5=int(possible.sum()), seeds={})
    for seed, bundle in zip(SEEDS, train["models"], strict=True):
        path = folder / f"{seed}.pt"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == bundle["sha256"]
        net = load_vision(path)
        with torch.inference_mode():
            out = torch.cat([net.model.search(a, b) for a, b in zip(x.split(BATCH), corr.split(BATCH), strict=True)])
        pairs, rec = {}, dict()
        for method in ("learned", "ncc"):
            chosen, score, gap, empty = values(out, corr.numpy(), method)
            rank = truth[np.arange(len(chosen)), chosen]
            t, margin = net.thresholds[method]
            gate = (score.astype(np.float64) >= t) & (gap.astype(np.float64) >= margin)
            approved = ~empty & gate
            row = dict(
                top1=int(rank.sum()),
                hit=int((rank & approved).sum()),
                wrong_rank=int((possible & ~rank).sum()),
                empty_blocked_correct=int((rank & empty).sum()),
                threshold_blocked_correct=int((rank & ~empty & ~gate).sum()),
                wrong_visible=int((visible & ~rank & approved).sum()),
                absent_pass_empty=int((~visible & ~empty).sum()),
                absent_pass_both=int((~visible & approved).sum()),
            )
            assert row["hit"] == bundle["calibration"][method]["correct"]
            assert row["top1"] == row["hit"]+row["empty_blocked_correct"]+row["threshold_blocked_correct"]
            assert row["absent_pass_both"] == 0
            pairs[method]=(rank,rank & approved)
            rec[method]=row
        for stage, i in (("rank_only",0),("post_gate",1)):
            a,b=(pairs[m][i] for m in ("learned","ncc"))
            rec[stage] = dict(learned_only=int((a&~b).sum()),ncc_only=int((~a&b).sum()),
                              both=int((a&b).sum()),neither_visible=int((visible&~a&~b).sum()))
        stats["seeds"][str(seed)]=rec
    with dest.open("x",encoding="utf8",newline="\n") as f:
        json.dump(stats,f,indent=2)
        f.write("\n")
    print(stats["seeds"]["40211"])
if __name__ == "__main__":
    main()
