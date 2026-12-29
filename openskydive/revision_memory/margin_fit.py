"""Fit all three lightweight R-pi readouts against aggregated outcomes on training scenes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .margin import MarginHead, SEEDS, TIME, fit_simple, targets, pick
from .margin_collect import load, BASE, sha, collection_digest
from .margin_score import score


FORMAT = "revision.margin.v1"


def fit(data, seed, out):
    torch.manual_seed(seed)
    model = MarginHead()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.003)
    rng = torch.Generator().manual_seed(seed)
    features = torch.from_numpy(data["features"])
    labels = torch.from_numpy(data["success"][...,1:]).float()
    durations = torch.from_numpy(data["duration"][...,0]).long()-1
    loss_curve = []
    for group in torch.randint(len(features),(600,16),generator=rng):
        logits, edits = model(features[group])
        loss = (F.cross_entropy(logits.reshape(-1,TIME),durations[group].reshape(-1))+
                F.binary_cross_entropy_with_logits(edits,labels[group]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        loss_curve.append(float(loss.detach()))
    path = out/f"{seed}.pt"
    torch.save(dict(format=FORMAT,seed=seed,state_dict=model.state_dict()),path)
    return dict(seed=seed,hash=sha(path),bytes=path.stat().st_size,
                parameters=sum(v.numel() for v in model.parameters()),
                first_40_loss=float(np.mean(loss_curve[:40])),last_40_loss=float(np.mean(loss_curve[-40:])))


def models(folder):
    info = json.loads((folder/"fit.json").read_text(encoding="utf8"))
    assert info["data"] == collection_digest()
    nets = []
    for config,seed in zip(info["weights"],SEEDS,strict=True):
        path = folder/f"{seed}.pt"
        assert config["seed"]==seed and sha(path)==config["hash"]
        record = torch.load(path,map_location="cpu",weights_only=True)
        assert record["format"]==FORMAT and record["seed"]==seed
        model=MarginHead()
        model.load_state_dict(record["state_dict"])
        nets.append(model.eval())
    return nets, info["fixed"], np.asarray(info["table"],dtype=np.int64)


@torch.inference_mode()
def decide(bundle,features):
    """Only live features are allowed. Candidate outcomes are unavailable at this point."""
    nets, fixed, table = bundle
    x = torch.as_tensor(features,dtype=torch.float32)
    results = [net(x) for net in nets]
    clocks = torch.stack([c.softmax(-1) for c,_ in results]).numpy()
    future = torch.stack([m.sigmoid() for _,m in results]).numpy()
    when, later = clocks.mean(0),future.mean(0)
    selection = pick(features,when,later,fixed,table)
    for i,seed in enumerate(SEEDS):
        selection[f"seed_{seed}"]=pick(features,clocks[i],future[i],fixed,table)["learned"]
    return selection,when,later


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = BASE/"models"
    data = load("train")
    dev = load("dev")
    out.mkdir(exist_ok=False)
    fixed,table = fit_simple(data["features"],targets(data))
    weights=[fit(data,s,out) for s in SEEDS]
    info = dict(data=collection_digest(),source=sha(Path(__file__)), weights=weights,
                fixed=fixed,table=table.tolist(),training_families=len(data["sent"]),
                branches=int(data["success"].size),loss="CE(normal)+BCE(edited)")
    (out/"fit.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
    choices,when,later = decide(models(out),dev["features"])
    summary = score(dev,choices,when,later)
    (out/"dev.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    for name, row in summary["methods"].items():
        print(name, row["normal_correct"],row["normal_ms_mean"],row["edit_correct"],
              round(row["utility"],5),row["choices"])


if __name__=="__main__":
    main()
