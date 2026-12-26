"""Fixed-protocol synthetic CPU training for a navigation plan verifier.

Only local ignored weights and a report are written. No GPU/model download,
desktop, Qwen or execution interface. Do not run this on spent blind sets.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import time

import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from openskydive.duplex.learned_navigation_data import LABELS, generate_sources, split_manifest
from openskydive.duplex.learned_navigation_verifier import (
    BAG_SIZE, CONTEXT_ID, EXACT_ID, N_CONTEXT, BagVerifier, Batch,
    SequenceVerifier, Vocab, dataset,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "duplex" / "learned_navigation_verifier_5429957"
MANIFEST = ROOT / "research" / "duplex_learned_verifier_manifest.json"
BATCH = 128
THREADS = 4
EPOCHS = {"bag":12, "sequence":8}
LRS = {"bag":0.002, "sequence":0.0015}
SEEDS = {"bag":621071, "sequence":621072}
TEMPS = (0.5,0.75,1.0,1.25,1.5,2.0,3.0)
TIME_LIMIT_S = 300


@torch.no_grad()
def logits(model, batch):
    model.eval()
    output = []
    for a in range(0,len(batch),BATCH):
        output.append(model(batch.select(slice(a,min(a+BATCH,len(batch))))))
    return torch.cat(output)


def probabilities(values, temperature=1.0):
    return (values/temperature).softmax(-1)


def summary(probs, records, threshold=None):
    p = probs.tolist()
    predicted = [max(range(3),key=lambda j: row[j]) for row in p]
    expected = [LABELS.index(c.label) for _,c in records]
    accepted = [pred==EXACT_ID if threshold is None else row[EXACT_ID]>=threshold
                for pred,row in zip(predicted,p)]
    counts = Counter()
    confusion = [[0]*3 for _ in range(3)]
    wrong_sources,wrong_groups = set(),set()
    sources = {}
    gold = {}
    mutation = defaultdict(lambda:[0,0])
    group_scores = defaultdict(dict)
    for (s,c),row,y,pred,ready in zip(records,p,expected,predicted,accepted):
        sources[s.id] = s
        confusion[y][pred] += 1
        counts["candidates"] += 1
        counts["accepted"] += int(ready)
        counts["candidate_correct"] += int(y==pred)
        if c.label=="exact":
            gold[s.id] = ready
            counts["correct_ready"] += int(ready)
            group_scores[(s.skeleton,c.plan)]["valid" if s.context=="valid" else "explicit"] = (row[0],ready)
        else:
            counts["incorrect_candidates"] += 1
            counts["wrong_ready"] += int(ready)
            if ready:
                wrong_sources.add(s.id)
                wrong_groups.add(s.skeleton)
            for m in c.mutations:
                mutation[m][0] += int(ready)
                mutation[m][1] += 1
            if c.label=="wrong" and Counter(c.plan)==Counter(s.expected):
                counts["same_bag_wrong"] += 1
                counts["same_bag_wrong_ready"] += int(ready)
            if s.semantic_label=="unresolved_context" and c.plan==s.plausible:
                group_scores[(s.skeleton,c.plan)]["invalid"]=(row[0],ready)
    paired = [pair for pair in group_scores.values() if "valid" in pair and "invalid" in pair]
    strata = {}
    for label in sorted({s.semantic_label for s in sources.values()}):
        ids = {s.id for s in sources.values() if s.semantic_label==label}
        strata[label]={"wrong_ready_sources":len(ids & wrong_sources),"sources":len(ids)}
    groups=len({s.skeleton for s in sources.values()})
    n=len(sources)
    upper=lambda count,total: (1-0.05**(1/total)) if count==0 and total else None
    recall=[confusion[i][i]/sum(confusion[i]) if sum(confusion[i]) else 0.0 for i in range(3)]
    return {
        "total_candidates":counts["candidates"],
        "candidate_argmax_accuracy":counts["candidate_correct"]/counts["candidates"],
        "candidate_macro_recall":sum(recall)/3,
        "argmax_confusion":confusion,
        "accepted":counts["accepted"],
        "correct_ready":counts["correct_ready"],"exact_sources":len(gold),
        "wrong_ready_candidates":counts["wrong_ready"],"incorrect_candidates":counts["incorrect_candidates"],
        "wrong_ready_sources":len(wrong_sources),"sources":n,
        "wrong_ready_groups":len(wrong_groups),"groups":groups,
        "zero_wrong_source_95pct_upper_descriptive":upper(len(wrong_sources),n),
        "zero_wrong_group_95pct_upper_descriptive":upper(len(wrong_groups),groups),
        "accepted_candidate_precision":(counts["correct_ready"]/counts["accepted"] if counts["accepted"] else None),
        "source_strata":strata,
        "same_bag_wrong_ready":counts["same_bag_wrong_ready"],"same_bag_wrong_candidates":counts["same_bag_wrong"],
        "wrong_ready_by_mutation":dict(mutation),
        "same_text_context_pairs":len(paired),
        "context_valid_rank_higher":sum(pair["valid"][0]>pair["invalid"][0] for pair in paired),
        "context_pair_selective_success":sum(pair["valid"][1] and not pair["invalid"][1] for pair in paired),
    }


def choose_threshold(probs, records):
    """Frozen source-level zero-wrong-ready gate; reject all if needed."""
    rows = probs.tolist()
    wrong = [r[EXACT_ID] for r,(_,c) in zip(rows,records) if c.label!="exact"]
    gold = [r[EXACT_ID] for r,(_,c) in zip(rows,records) if c.label=="exact"]
    safe_min = max(0.5,math.nextafter(max(wrong,default=0.0),math.inf))
    feasible = [x for x in gold if x>=safe_min]
    threshold = min(feasible) if feasible else 1.000001
    outcome = summary(probs,records,threshold)
    assert outcome["wrong_ready_sources"]==0 and threshold>=0.5
    return threshold


def temperature(values,labels):
    return min(TEMPS,key=lambda t: float(F.cross_entropy(values/t,labels)))


def ablate_order(batch):
    p = batch.plan.clone()
    for i,n in enumerate(batch.plan_len.tolist()):
        p[i,:n] = p[i,:n].sort().values
    return Batch(batch.source,batch.source_len,p,batch.plan_len,batch.context,batch.bag,batch.labels)


def ablate_context(batch):
    ctx = torch.full_like(batch.context,CONTEXT_ID["none"])
    bag = batch.bag.clone()
    bag[:,-N_CONTEXT:] = 0
    bag[:,-N_CONTEXT+CONTEXT_ID["none"]] = 1
    return Batch(batch.source,batch.source_len,batch.plan,batch.plan_len,ctx,bag,batch.labels)


def train_one(name, vocab, splits, started):
    torch.manual_seed(SEEDS[name])
    model = BagVerifier() if name=="bag" else SequenceVerifier(vocab.size)
    model.to("cpu")
    train,dev,cal = [splits[key][0] for key in ("train","development","calibration")]
    train_records,dev_records,cal_records = [splits[key][1] for key in ("train","development","calibration")]
    class_counts=torch.bincount(train.labels,minlength=3).float()
    weights=len(train)/(3*class_counts)
    initial = {
        "development_argmax":summary(probabilities(logits(model,dev)),dev_records),
        "calibration_argmax":summary(probabilities(logits(model,cal)),cal_records),
    }
    # Initialization calibration metrics are descriptive only, never used to
    # choose the trained checkpoint, architecture, temperature or threshold.
    optimizer=torch.optim.AdamW(model.parameters(),lr=LRS[name],weight_decay=0.01)
    rng=torch.Generator().manual_seed(SEEDS[name]+1)
    log=[];best=None;best_loss=float("inf");best_epoch=None
    for e in range(EPOCHS[name]):
        if time.perf_counter()-started>TIME_LIMIT_S:
            raise RuntimeError("Fixed bounded CPU training budget exceeded; do not silently shorten protocol")
        tick=time.perf_counter()
        model.train()
        total=0.0
        order=torch.randperm(len(train),generator=rng)
        for i in range(0,len(train),BATCH):
            b=train.select(order[i:i+BATCH])
            optimizer.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(b),b.labels,weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()
            total+=float(loss.detach())*len(b)
        dev_values=logits(model,dev)
        dev_loss=float(F.cross_entropy(dev_values,dev.labels,weight=weights))
        if dev_loss<best_loss:
            best_loss=dev_loss;best_epoch=e+1
            best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        record={"epoch":e+1,"train_weighted_ce":total/len(train),"development_weighted_ce":dev_loss,
                "epoch_seconds":time.perf_counter()-tick}
        log.append(record)
        print(name,json.dumps(record),flush=True)
    assert best is not None
    model.load_state_dict(best)
    dv,cv=logits(model,dev),logits(model,cal)
    temp=temperature(dv,dev.labels)
    dp,cp=probabilities(dv,temp),probabilities(cv,temp)
    threshold=choose_threshold(cp,cal_records)
    after={
        "development_argmax":summary(probabilities(dv),dev_records),
        "calibration_argmax":summary(probabilities(cv),cal_records),
        "calibrated_calibration":summary(cp,cal_records,threshold),
        "calibrated_development":summary(dp,dev_records,threshold),
        "calibration_threshold_curve":{str(t):summary(cp,cal_records,t) for t in sorted({0.5,0.7,0.9,0.95,0.99,threshold})},
        "sorted_order_calibration_argmax":summary(probabilities(logits(model,ablate_order(cal))),cal_records),
        "no_context_calibration_argmax":summary(probabilities(logits(model,ablate_context(cal))),cal_records),
        "sorted_order_calibrated":summary(probabilities(logits(model,ablate_order(cal)),temp),cal_records,threshold),
        "no_context_calibrated":summary(probabilities(logits(model,ablate_context(cal)),temp),cal_records,threshold),
    }
    path=OUTPUT/(name+".safetensors")
    save_file({k:v.contiguous() for k,v in best.items()},str(path))
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "seed":SEEDS[name],"epochs":EPOCHS[name],"lr":LRS[name],"parameters":sum(p.numel() for p in model.parameters()),
        "best_epoch":best_epoch,"best_development_weighted_ce":best_loss,
        "temperature":temp,"threshold":threshold,"weights_sha256":sha,"weights_bytes":path.stat().st_size,
        "class_weights":weights.tolist(),"training_log":log,"before":initial,"after":after,
    }


def run():
    if OUTPUT.exists():
        raise RuntimeError("Refusing to overwrite frozen local verifier outputs")
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    random.seed(621070)
    sources=generate_sources()
    manifest=split_manifest(sources)
    assert manifest==json.loads(MANIFEST.read_text(encoding="utf-8")), "Pre-registered corpus drift"
    vocab=Vocab.from_training(sources["train"])
    splits={key:dataset(rows,vocab) for key,rows in sources.items()}
    OUTPUT.mkdir(parents=True)
    start=time.perf_counter()
    results={name:train_one(name,vocab,splits,start) for name in ("bag","sequence")}
    bundle={
        "device":"cpu","threads":THREADS,"vocab":vocab.chars,"source_commit":subprocess.check_output(
            ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        "manifest_sha256":{k:v["sha256"] for k,v in manifest.items()},
        "models":{name:{k:r[k] for k in ("temperature","threshold","weights_sha256","parameters","weights_bytes")}
                  for name,r in results.items()},
    }
    (OUTPUT/"bundle.json").write_text(json.dumps(bundle,ensure_ascii=False,indent=2),encoding="utf-8")
    report={"scope":"self-authored synthetic injected OPEN candidates; no actual model proposal, desktop, execution or blind test",
            "device":"cpu","threads":THREADS,"batch":BATCH,"elapsed_seconds":time.perf_counter()-start,
            "source_commit":bundle["source_commit"],"manifest":manifest,"vocab_size":vocab.size,"models":results}
    (OUTPUT/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({name:{"threshold":r["threshold"],"temperature":r["temperature"],
                           "before_dev":r["before"]["development_argmax"]["candidate_argmax_accuracy"],
                           "after_dev":r["after"]["development_argmax"]["candidate_argmax_accuracy"],
                           "cal_argmax_gold":r["after"]["calibration_argmax"]["correct_ready"],
                           "cal_argmax_wrong_sources":r["after"]["calibration_argmax"]["wrong_ready_sources"],
                           "cal_selected_gold":r["after"]["calibrated_calibration"]["correct_ready"],
                           "cal_selected_wrong_sources":r["after"]["calibrated_calibration"]["wrong_ready_sources"]}
                      for name,r in results.items()}),flush=True)


if __name__=="__main__":
    run()
