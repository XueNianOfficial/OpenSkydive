"""CPU development-only diagnostics and a loadable single-example command."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .memory import METHODS, SEEDS, load_memory
from .scenario import T, make_prefix
from .train_memory import OUT, ROOT, dump, sha

ALL = (*METHODS, "privileged")


def evaluate_answers(target, answer, covered, duplicated):
    hit = target == answer
    both = hit.all(1)
    same = target[:, 0] == target[:, 1]
    result = {"histories": len(target), "covered": int(covered.sum()),
              "duplicated": int(duplicated.sum()), "both": int(both.sum()),
              "both_given_cover": int((both & covered).sum()),
              "both_without_cover": int((both & ~covered).sum()),
              "each": hit.sum(0).tolist(), "same_both": int((same & both).sum()),
              "other_both": int((~same & both).sum()),
              "all_history": int(both.reshape(-1,4).all(1).sum())}
    for key, relevant in [("relevant",True),("irrelevant",False)]:
        changed, passed = [], []
        for q in range(2):
            bit = (2,1)[q if relevant else 1-q]
            rows = np.arange(len(target))
            i = rows[(rows & bit) == 0]
            j = i ^ bit
            assert ((target[i,q] != target[j,q]) == relevant).all()
            changed.extend(answer[i,q] != answer[j,q])
            passed.extend(hit[i,q] & hit[j,q])
        x,y = np.asarray(changed), np.asarray(passed)
        result[key] = {"pairs":len(x),"both":int(y.sum()),"changed":int(x.sum()),
                       "changed_not_both":int((x & ~y).sum())}
    return result


def score_variant(variant, model, samples):
    frames = np.stack([p.frames for p in samples])
    times = np.stack([p.times_ms for p in samples])
    elapsed = np.stack([p.elapsed_ms for p in samples])
    assert np.array_equal(elapsed, times-times[:,:1])
    current = np.stack([p.current for p in samples])
    assert np.all(current.reshape(-1,4,*current.shape[1:]) == current[::4,None])
    truth = np.array([p.sides for p in samples])
    evidence = np.array([p.evidence for p in samples])
    table = {}
    for m in ALL:
        start = time.monotonic()
        if m == "privileged":
            keep = np.array([p.cue_indices for p in samples])
        else:
            keep = model.batch_select(frames,elapsed,method=m)
        assert (np.diff(keep,axis=1)>0).all() and keep.min()>=0 and keep.max()<T
        inside = (keep[:,:,None,None] == evidence[:,None]).any(-1)
        cover = inside.any(1).all(1)
        dup = (inside.sum(1)>1).any(1) if keep.shape[1]==2 else np.zeros(len(keep),bool)
        batch = np.arange(len(samples))[:,None]
        value = model.batch_read(frames[batch,keep],times[batch,keep],current)
        table[m] = evaluate_answers(truth,value.argmax(-1),cover,dup)
        table[m]["batch_seconds"] = round(time.monotonic()-start,5)
        if m in ("random","periodic","recent"):
            assert (keep==keep[0]).all()
            table[m]["fixed_indices"] = keep[0].tolist()
        if m in ("full","privileged","pixel"):assert cover.all()
    return table


def probe(path,history,example_seed):
    checkpoint = torch.load(path,map_location="cpu",weights_only=True)
    variant = checkpoint["variant"]
    model = load_memory(path)
    p = make_prefix(example_seed,history,split="dev",repeat=variant=="repeat")
    writer = model.new_writer()
    for frame,stamp in zip(p.frames,p.elapsed_ms):
        writer.push(frame[None],np.array([stamp]))
    images,times,indices = writer.snapshot()
    assert np.array_equal(images[0],p.frames[indices[0]])
    logits,confidence = model.read_details(images[0],times[0],p.current)
    print(json.dumps(dict(split="dev",variant=variant,seed=example_seed,history=history,
                          indices=indices[0].tolist(),cached_bytes=writer.state_bytes(),
                          logits=logits.tolist(),predicted=logits.argmax(-1).tolist(),
                          uncalibrated_confidence=confidence.tolist(),actual=p.sides),
                     ensure_ascii=False,indent=2))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--checkpoint",type=Path)
    ap.add_argument("--history",type=int,default=1,choices=range(4))
    ap.add_argument("--example-seed",type=int,default=0,choices=range(32))
    args=ap.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if args.checkpoint:
        probe(args.checkpoint,args.history,args.example_seed)
        return
    train=json.loads((OUT/"trained.json").read_bytes())
    assert train["lock"]==sha(OUT/"lock.json")
    assert all(sha(OUT/name)==h for name,h in train["weights"].items())
    assert all(sha(ROOT/name)==h for name,h in json.loads((OUT/"lock.json").read_bytes())["source"].items())
    result={"trained":sha(OUT/"trained.json"),"source":sha(Path(__file__)),
            "split":"dev","base_scenes":32,"methods":ALL,"results":{}}
    for variant in ("single","repeat"):
        samples=[make_prefix(k,h,split="dev",repeat=variant=="repeat")
                 for k in range(32) for h in range(4)]
        for seed in SEEDS:
            tag=f"{variant}/{seed}"
            model=load_memory(OUT/(tag+".pt"))
            table=score_variant(variant, model,samples)
            result["results"][tag]=table
            print(tag,{m:(r["covered"],r["both"],r["all_history"]) for m,r in table.items()},flush=True)
    dump(OUT/"dev.json",result)

if __name__=="__main__":
    main()
