"""Fixed factorized CPU development run: A/B training, consumed C only.

D is never loaded and no deployment threshold is selected. Outputs are
local safetensors plus shadow research report only.
"""
from __future__ import annotations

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
from openskydive.duplex.factorized_navigation_verifier import (
    CandidateModel, SupportModel, Vocab, candidate_batch, candidate_logits, grid,
    rank_summary, records, source_batch, support_logits, to_scored,
)

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/"artifacts"/"duplex"/"factorized_verifier_3423c85"
MANIFEST=ROOT/"research"/"duplex_listwise_developer_data_manifest.json"
THREADS=4
EPOCHS=8
SUPPORT_BATCH=32
CANDIDATE_BATCH=16
LR=0.0015
SUPPORT_SEED=621181
CANDIDATE_SEED=621182
TEMPS=(0.5,0.75,1.0,1.25,1.5,2.0,3.0)
TIME_LIMIT=300


def candidate_loss(rank,validity,b):
    rank_ce=F.cross_entropy(rank[:,:8],b.gold,reduction="none")
    pos=rank.gather(1,b.gold[:,None])
    hinge=(1+rank[:,:8]-pos).clamp_min(0)
    contrast=(hinge*b.rank_pair_weight).sum(1)
    target=F.one_hot(b.gold,num_classes=9).float()
    binary=F.binary_cross_entropy_with_logits(validity,target,reduction="none")
    absolute=(binary*b.validity_weight).sum(1)
    return rank_ce+0.5*contrast+absolute


def weighted_mean(values,weights):
    return float((values*weights).sum()/weights.sum())


def validity_bce(values,b,t=1.0):
    target=F.one_hot(b.gold,num_classes=9).float()
    loss=(F.binary_cross_entropy_with_logits(values/t,target,reduction="none")*b.validity_weight).sum(1)
    return weighted_mean(loss,b.source.weight)


def conditional_rank(rank,b,recs):
    top=rank[:,:8].argmax(1)
    correct=int((top==b.gold).sum().item())
    from collections import Counter
    same=0;wins=0
    for i,r in enumerate(recs):
        gold=r.gold
        for j,p in enumerate(r.plans[:8]):
            if j==gold:continue
            if Counter(p)==Counter(r.plans[gold]):
                same+=1;wins+=int(rank[i,gold]>rank[i,j])
    return correct,wins,same


def checkpoint(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def train_support(model,train,dev,start):
    counts=torch.stack([(train.weight*(train.label==j)).sum() for j in range(4)])
    cw=counts.sum()/(4*counts)
    optim=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0.01)
    rng=torch.Generator().manual_seed(SUPPORT_SEED+1)
    logs=[];best=None;bestloss=float("inf");bestep=None
    for ep in range(EPOCHS):
        if time.perf_counter()-start>TIME_LIMIT:
            raise RuntimeError("Fixed training budget exceeded; do not shorten protocol")
        tick=time.perf_counter();model.train();total=0.0
        order=torch.randperm(len(train),generator=rng)
        for i in range(0,len(train),SUPPORT_BATCH):
            b=train.select(order[i:i+SUPPORT_BATCH])
            optim.zero_grad(set_to_none=True)
            loss=(F.cross_entropy(model(b),b.label,weight=cw,reduction="none")*b.weight).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optim.step()
            total+=float(loss.detach())*len(b)
        values=support_logits(model,dev,SUPPORT_BATCH)
        dev_loss=weighted_mean(F.cross_entropy(values,dev.label,weight=cw,reduction="none"),dev.weight)
        if dev_loss<bestloss:
            bestloss=dev_loss;bestep=ep+1;best=checkpoint(model)
        log={"epoch":ep+1,"train_weighted_ce":total/len(train),"dev_weighted_ce":dev_loss,
             "epoch_seconds":time.perf_counter()-tick}
        logs.append(log);print("support",json.dumps(log),flush=True)
    assert best is not None
    model.load_state_dict(best)
    values=support_logits(model,dev,SUPPORT_BATCH)
    temp=min(TEMPS,key=lambda t:weighted_mean(F.cross_entropy(values/t,dev.label,reduction="none"),dev.weight))
    return best,{"best_epoch":bestep,"best_dev_weighted_ce":bestloss,
                 "temperature":temp,"class_weights":cw.tolist(),"training_log":logs}


def train_candidate(model,train,dev,dev_records,start):
    optim=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0.01)
    rng=torch.Generator().manual_seed(CANDIDATE_SEED+1)
    logs=[];best=None;bestkey=None;bestep=None
    for ep in range(EPOCHS):
        if time.perf_counter()-start>TIME_LIMIT:
            raise RuntimeError("Fixed training budget exceeded; do not shorten protocol")
        tick=time.perf_counter();model.train();total=0.0
        order=torch.randperm(len(train),generator=rng)
        for i in range(0,len(train),CANDIDATE_BATCH):
            b=train.select(order[i:i+CANDIDATE_BATCH])
            optim.zero_grad(set_to_none=True)
            rank,validity=model(b)
            loss=(candidate_loss(rank,validity,b)*b.source.weight).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optim.step()
            total+=float(loss.detach())*len(b)
        r,v=candidate_logits(model,dev,CANDIDATE_BATCH)
        top,wins,denom=conditional_rank(r,dev,dev_records)
        ce=validity_bce(v,dev)
        key=(top,wins,-ce)
        if bestkey is None or key>bestkey:
            bestkey=key;bestep=ep+1;best=checkpoint(model)
        log={"epoch":ep+1,"train_weighted_objective":total/len(train),"dev_conditional_gold_top1":top,
             "dev_same_bag_wins":wins,"dev_same_bag_pairs":denom,"dev_balanced_validity_bce":ce,
             "epoch_seconds":time.perf_counter()-tick}
        logs.append(log);print("candidate",json.dumps(log),flush=True)
    assert best is not None
    model.load_state_dict(best)
    _,v=candidate_logits(model,dev,CANDIDATE_BATCH)
    temp=min(TEMPS,key=lambda t:validity_bce(v,dev,t))
    return best,{"best_epoch":bestep,"checkpoint_key":list(bestkey),
                 "validity_temperature":temp,"training_log":logs}


def summarize(sm,cm,full,all_records,support_t=1.0,validity_t=1.0,ablate=False):
    b=full.without_context() if ablate else full
    rs,vs=candidate_logits(cm,b,CANDIDATE_BATCH)
    ss=support_logits(sm,b.source,SUPPORT_BATCH)
    rows=to_scored(all_records,rs.tolist(),(vs/validity_t).sigmoid().tolist(),(ss/support_t).softmax(-1).tolist())
    return rows,rank_summary(rows)


def save(name,state,model,meta):
    p=OUTPUT/(name+".safetensors")
    save_file({k:v.contiguous() for k,v in state.items()},str(p))
    return {**meta,"parameters":sum(p.numel() for p in model.parameters()),
            "weights_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"weights_bytes":p.stat().st_size}


def run():
    if OUTPUT.exists():raise RuntimeError("Refusing to overwrite frozen local models")
    torch.set_num_threads(THREADS);torch.set_num_interop_threads(1)
    random.seed(SUPPORT_SEED)
    sources,manifest=developer_corpus()
    assert set(sources)=={"train","development"} and manifest==json.loads(MANIFEST.read_text(encoding="utf-8"))
    vocab=Vocab.from_training(sources["train"])
    st=source_batch(sources["train"],vocab);sd=source_batch(sources["development"],vocab)
    tr_records=tuple(r for r in records(sources["train"]) if r.gold is not None)
    dv_records=tuple(r for r in records(sources["development"]) if r.gold is not None)
    tr=candidate_batch(tr_records,vocab);dv=candidate_batch(dv_records,vocab)
    dev_all_records=records(sources["development"]);dev_all=candidate_batch(dev_all_records,vocab)
    assert len(tr_records)==480 and len(dv_records)==96
    torch.manual_seed(SUPPORT_SEED);sm=SupportModel(vocab.size).to("cpu")
    torch.manual_seed(CANDIDATE_SEED);cm=CandidateModel(vocab.size).to("cpu")
    OUTPUT.mkdir(parents=True)
    start=time.perf_counter()
    _,before=summarize(sm,cm,dev_all,dev_all_records)
    sw,smeta=train_support(sm,st,sd,start)
    cw,cmeta=train_candidate(cm,tr,dv,dv_records,start)
    rows,after=summarize(sm,cm,dev_all,dev_all_records,smeta["temperature"],cmeta["validity_temperature"])
    _,ablation=summarize(sm,cm,dev_all,dev_all_records,smeta["temperature"],cmeta["validity_temperature"],ablate=True)
    grid_result=grid(rows,select=False) # engineering feasibility only; no threshold selection
    assert after["explicit"]==96 and after["same_bag_pairs"]==148
    gates={"conditional_gold_top1":after["conditional_gold_top1"]>=36,
           "same_bag_wins":after["same_bag_wins"]>=89,
           "zero_wrong_nonzero_gold_dev_grid":grid_result["feasible_grid_count"]>0}
    models={"support":save("support",sw,sm,smeta),"candidate":save("candidate",cw,cm,cmeta)}
    code=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    bundle={"device":"cpu","threads":THREADS,"vocabulary":vocab.chars,"source_commit":code,
            "source_data_hashes":{s:m["source_data_sha256"] for s,m in manifest.items()},
            "models":{k:{x:v[x] for x in ("weights_sha256","weights_bytes","parameters","best_epoch")
                         + (("temperature",) if k=="support" else ("validity_temperature",))}
                      for k,v in models.items()},"threshold_selected":False}
    (OUTPUT/"bundle.json").write_text(json.dumps(bundle,ensure_ascii=False,indent=2),encoding="utf-8")
    report={"scope":"AI-authored A/B train and already-consumed C development, no D, no real model or action",
            "source_commit":code,"cpu_threads":THREADS,"elapsed_seconds":time.perf_counter()-start,"vocab_size":vocab.size,
            "manifest":manifest,"models":models,"before":before,"after":after,"context_ablation":ablation,
            "development_grid":grid_result,"engineering_gates":gates,"eligible_to_request_independent_D":all(gates.values()),
            "threshold_selected":False}
    (OUTPUT/"developer_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({"gates":gates,"conditional_gold_top1":after["conditional_gold_top1"],"same_bag_wins":after["same_bag_wins"],
                      "dev_feasible_grids":grid_result["feasible_grid_count"],"max_dev_gold":grid_result["max_zero_wrong_dev_gold"],
                      "eligible_to_request_D":all(gates.values())}),flush=True)


if __name__=="__main__":
    run()
