"""Bounded CPU fit on reviewed A/B/C. No D role is loaded or calibrated.

This trains a pointwise comparator and a listwise-null verifier with the
same ordered candidate/source representation. Only development determines
checkpoint, temperature and primary model. The D evaluator operates later
on frozen weights using the pre-registered grid.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time

import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from openskydive.duplex.listwise_navigation_data import developer_corpus
from openskydive.duplex.listwise_navigation_verifier import (
    GroupVerifier, Vocab, all_logits, encode, ranking_summary, rows_to_scored,
)

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/"artifacts"/"duplex"/"listwise_verifier_c0669ec"
MANIFEST=ROOT/"research"/"duplex_listwise_developer_data_manifest.json"
THREADS=4
BATCH=16
EPOCHS=8
LR=0.0015
SEED=621173
TEMPS=(0.5,0.75,1.0,1.25,1.5,2.0,3.0)
TIME_LIMIT=300


def weighted_ce(scores,targets,weights,t=1.0):
    loss=F.cross_entropy(scores/t,targets,reduction="none")
    return float((loss*weights).sum()/weights.sum())


def opt_temp(scores,target,weights):
    return min(TEMPS,key=lambda t:weighted_ce(scores,target,weights,t))


def loss_rows(model,batch,weights):
    scores,support,raw=model(batch)
    source_loss=F.cross_entropy(support,batch.support,reduction="none")
    if model.mode=="pointwise":
        classification=F.cross_entropy(raw.transpose(1,2),batch.candidate_label,weight=weights,reduction="none").mean(1)
        return classification+0.25*source_loss
    list_ce=F.cross_entropy(scores,batch.target,reduction="none")
    pos=scores.gather(1,batch.target[:,None])
    margin=(1+scores-pos).clamp_min(0)
    mask=torch.arange(9)[None,:]!=batch.target[:,None]
    pair=(margin*mask).sum(1)/8
    return list_ce+0.5*pair+0.25*source_loss


def raw_summary(model,batch,records):
    scores,support=all_logits(model,batch,BATCH)
    return ranking_summary(rows_to_scored(records,scores.tolist(),support.softmax(-1).tolist()))


def fit(mode,vocab,train,dev,train_records,dev_records,started):
    torch.manual_seed(SEED)
    model=GroupVerifier(vocab.size,mode).to("cpu")
    optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0.01)
    rng=torch.Generator().manual_seed(SEED+1)
    # Pointwise comparator retains class balancing, measured at the
    # mother/source/list weights so repeated alternative sets don't dominate.
    counts=torch.stack([(train.weight[:,None]*(train.candidate_label==j)).sum() for j in range(3)])
    class_weights=counts.sum()/(3*counts)
    before=raw_summary(model,dev,dev_records)
    logs=[];best=None;best_loss=float("inf");best_epoch=0
    for epoch in range(EPOCHS):
        if time.perf_counter()-started>TIME_LIMIT:
            raise RuntimeError("Fixed CPU budget exceeded; preserve incomplete run, do not retune protocol")
        tick=time.perf_counter();model.train();total=0.0
        indices=torch.randperm(len(train),generator=rng)
        for i in range(0,len(train),BATCH):
            b=train.select(indices[i:i+BATCH])
            optimizer.zero_grad(set_to_none=True)
            loss=(loss_rows(model,b,class_weights)*b.weight).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()
            total+=float(loss.detach())*len(b)
        ds,dp=all_logits(model,dev,BATCH)
        ce=weighted_ce(ds,dev.target,dev.weight)
        if ce<best_loss:
            best_loss=ce;best_epoch=epoch+1
            best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        record={"epoch":epoch+1,"train_weighted_objective":total/len(train),
                "development_weighted_listwise_ce":ce,"epoch_seconds":time.perf_counter()-tick}
        logs.append(record);print(mode,json.dumps(record),flush=True)
    assert best is not None
    model.load_state_dict(best)
    ds,dp=all_logits(model,dev,BATCH)
    lt=opt_temp(ds,dev.target,dev.weight)
    st=opt_temp(dp,dev.support,dev.weight)
    after=ranking_summary(rows_to_scored(dev_records,(ds/lt).tolist(),(dp/st).softmax(-1).tolist()))
    path=OUTPUT/(mode+".safetensors")
    save_file({k:v.contiguous() for k,v in best.items()},str(path))
    return {"mode":mode,"seed":SEED,"epochs":EPOCHS,"lr":LR,"batch":BATCH,
            "parameters":sum(p.numel() for p in model.parameters()),
            "best_epoch":best_epoch,"best_raw_development_listwise_ce":best_loss,
            "temperature_scaled_development_listwise_ce":weighted_ce(ds,dev.target,dev.weight,lt),
            "list_temperature":lt,"support_temperature":st,
            "class_weights_pointwise":class_weights.tolist(),
            "weights_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"weights_bytes":path.stat().st_size,
            "training_log":logs,"before_development_ranking":before,"after_development_ranking":after}


def run():
    if OUTPUT.exists():
        raise RuntimeError("Refusing to overwrite frozen local listwise weights")
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    random.seed(SEED)
    sources,manifest=developer_corpus()
    assert manifest==json.loads(MANIFEST.read_text(encoding="utf-8")), "Frozen A/B/C rendering drift"
    assert set(sources)=={"train","development"}
    vocab=Vocab.from_training(sources["train"])
    train,tr=encode(sources["train"],vocab)
    dev,dr=encode(sources["development"],vocab)
    OUTPUT.mkdir(parents=True)
    started=time.perf_counter()
    results={mode:fit(mode,vocab,train,dev,tr,dr,started) for mode in ("pointwise","listwise")}
    # Primary is selected only from the frozen development sources, never D.
    primary=min(results,key=lambda mode:(results[mode]["temperature_scaled_development_listwise_ce"],
                                        mode!="listwise"))
    code=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    bundle={"device":"cpu","threads":THREADS,"source_commit":code,"vocabulary":vocab.chars,
            "primary_by_development":primary,"source_data_hashes":{s:m["source_data_sha256"] for s,m in manifest.items()},
            "models":{mode:{k:r[k] for k in ("list_temperature","support_temperature","weights_sha256","weights_bytes","parameters")}
                      for mode,r in results.items()}}
    (OUTPUT/"bundle.json").write_text(json.dumps(bundle,ensure_ascii=False,indent=2),encoding="utf-8")
    report={"scope":"reviewed A/B training and C development only, injected formal OPEN lists, no D, no actual language model or desktop execution",
            "cpu_threads":THREADS,"elapsed_seconds":time.perf_counter()-started,"source_commit":code,
            "manifest":manifest,"vocab_size":vocab.size,"primary_by_development":primary,"models":results}
    (OUTPUT/"developer_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({mode:{"best_epoch":r["best_epoch"],"dev_ce":r["temperature_scaled_development_listwise_ce"],
                           "gold_top1":r["after_development_ranking"].get("gold_top1",0),
                           "null_top1":r["after_development_ranking"].get("null_top1",0),
                           "same_bag_gold_wins":r["after_development_ranking"].get("same_bag_gold_wins",0)}
                      for mode,r in results.items()}|{"primary":primary}),flush=True)


if __name__=="__main__":
    run()
