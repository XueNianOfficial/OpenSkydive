"""Controlled owned-window RGB localization/foreground training only.

Never trains or releases a causal action verifier from passive reset pair labels.
Train and validation layouts must be distinct; runtime still requires independent
native action traces. Output is a scoped checkpoint, never the default vision.pt.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from openskydive.duplex import (
    OUT, ROOT, DATASET_DIR, TARGETS, TARGET_INDEX, APP_CODES, APP_TO_TARGET,
    FOREGROUND_APPS, STATES, ARENA_SHAPE,
)
from openskydive.duplex.model import SpatialBackbone, GRID_W, STRIDE, HALF_STRIDE
from openskydive.duplex.train import _build_gaussian_targets, _focal_heatmap_loss, augment_desktop_batch

SEED=151601
NAV_TARGETS=[APP_TO_TARGET[x] for x in APP_CODES]+["page_flip","slider_start","slider_end","slider_knob","modal_dismiss"]

def file_digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""):
            h.update(chunk)
    return h.hexdigest()

def load_data(dataset):
    files=[dataset/"train.pt",dataset/"val.pt"]
    rows=[torch.load(p,map_location="cpu",weights_only=True) for p in files]
    for split,row in zip(("train","val"),rows):
        if row.get("capture_backend")!="owned_hwnd_printwindow":
            raise ValueError(f"{split}: not verified owned-window native capture")
        if row.get("editor_backend")!="owned_tk_editor":
            raise ValueError(f"{split}: unexpected editor backend")
        if tuple(row["rgb"].shape[1:])!=ARENA_SHAPE:
            raise ValueError(f"{split}: incorrect raster shape")
        if not row.get("meta"):
            raise ValueError(f"{split}: missing layout metadata")
    def seeds(row):
        found={int(m["seed"]) for m in row["meta"] if "seed" in m}
        if not found:
            raise ValueError("No layout seed identities")
        return found
    train_ids,val_ids=map(seeds,rows)
    if train_ids&val_ids:
        raise ValueError("Layout seed overlap in train and validation")
    # Layout seeds are independent, and exact duplicate pixel frames may
    # not inflate validation. A repeated bitmap with conflicting oracle labels
    # indicates stale capture/mispaired metadata, so do not fit through it.
    names=("rgb","target_present","target_xy","target_boxes","foreground_idx","state_idx")
    claimed: dict[str,str] = {}
    unique_indices=[]
    duplicate_counts=[]
    for split,row in zip(("train","val"),rows):
        kept=[];duplicates=0
        for i,frame in enumerate(row["rgb"]):
            image_hash=hashlib.sha256(frame.contiguous().numpy().tobytes()).hexdigest()
            lab=hashlib.sha256(b"".join(row[key][i].contiguous().numpy().tobytes() for key in names[1:])).hexdigest()
            if image_hash in claimed:
                if claimed[image_hash] != lab:
                    raise ValueError(f"{split} frame {i}: identical RGB with conflicting oracle geometry/state")
                duplicates+=1
                continue
            claimed[image_hash]=lab;kept.append(i)
        unique_indices.append(torch.tensor(kept,dtype=torch.long));duplicate_counts.append(duplicates)
    tensors=[tuple(row[k].index_select(0,ids) for k in names)
             for row,ids in zip(rows,unique_indices)]
    if min(map(len,unique_indices))<8:
        raise ValueError("Too few unique real native captures")
    return tensors, {"backend":rows[0]["capture_backend"],"editor":rows[0]["editor_backend"],
                     "input_backend":rows[0].get("input_backend","not_recorded"),
                     "raw_train_frames":len(rows[0]["rgb"]),"raw_val_frames":len(rows[1]["rgb"]),
                     "train_frames":len(unique_indices[0]),"val_frames":len(unique_indices[1]),
                     "duplicate_train_frames_excluded":duplicate_counts[0],
                     "duplicate_val_frames_excluded":duplicate_counts[1],
                     "train_seed_count":len(train_ids),"val_seed_count":len(val_ids),
                     "train_seed_range":[min(train_ids),max(train_ids)],
                     "val_seed_range":[min(val_ids),max(val_ids)],
                     "layout_seed_overlap":0,
                     "train_sha256":file_digest(files[0]),"val_sha256":file_digest(files[1]),
                     "reset_pairs_excluded":True,"receipt_pairs_excluded":True}

@torch.inference_mode()
def measure(net,data,device):
    net.eval()
    score_parts=[];coord_parts=[];coarse_parts=[];fg_parts=[];st_parts=[]
    for rgb in data[0].split(12):
        o=net(rgb.to(device))
        peak,idx=o["target_logits"].flatten(2).max(2)
        coarse=torch.stack([(idx%GRID_W)*STRIDE+HALF_STRIDE,(idx//GRID_W)*STRIDE+HALF_STRIDE],dim=2)
        off=o["offsets"].flatten(3).gather(3,idx[:,:,None,None].expand(-1,-1,2,1)).squeeze(-1)
        score_parts.append(peak.sigmoid().cpu());coord_parts.append((coarse+off).cpu());coarse_parts.append(coarse.cpu())
        fg_parts.append(o["fg_logits"].softmax(1).cpu());st_parts.append(o["state_logits"].softmax(1).cpu())
    scores=torch.cat(score_parts);coords=torch.cat(coord_parts);coarse=torch.cat(coarse_parts)
    fg=torch.cat(fg_parts);st=torch.cat(st_parts)
    pres=data[1].bool();points=data[2].float();boxes=data[3].float()
    pred=scores>=.45
    err=(coords-points).norm(dim=2)
    coarse_err=(coarse-points).norm(dim=2)
    box_valid=(boxes[:,:,2]>boxes[:,:,0])&(boxes[:,:,3]>boxes[:,:,1])
    inbox=(coords[:,:,0]>=boxes[:,:,0])&(coords[:,:,0]<=boxes[:,:,2])&(coords[:,:,1]>=boxes[:,:,1])&(coords[:,:,1]<=boxes[:,:,3])
    per={}
    qualified=[]
    for i,name in enumerate(TARGETS):
        n=int(pres[:,i].sum());tp=int((pred[:,i]&pres[:,i]).sum());fp=int((pred[:,i]&~pres[:,i]).sum())
        valid=pres[:,i]&box_valid[:,i]
        n_box=int(valid.sum());in_box=int((inbox[:,i]&valid&pred[:,i]).sum())
        precision=tp/max(1,tp+fp);recall=tp/max(1,n)
        click_rate=in_box/max(1,n_box)
        # Slider center uses coordinate accuracy, not hitbox area alone.
        near=int(((err[:,i]<=8)&pres[:,i]&pred[:,i]).sum())/max(1,n)
        qualifies=(n>=3 and precision>=.95 and recall>=.80 and
                   (near>=.85 if name.startswith("slider_") else
                    (n_box>=3 and click_rate>=.90)))
        if name in NAV_TARGETS and qualifies:qualified.append(name)
        per[name]={"present":n,"true_positive":tp,"false_positive":fp,
                   "precision":precision,"recall":recall,
                   "valid_box_count":n_box,"detected_in_box":in_box,"detected_in_box_rate":click_rate,
                   "within_8px_rate":near,"qualified":qualifies,
                   "mean_px":float(err[:,i][pres[:,i]].mean()) if n else None}
    active=fg.argmax(1);state=st.argmax(1)
    fg_rows={name:{"count":int((data[4]==i).sum()),"accuracy":float((active[data[4]==i]==i).float().mean()) if (data[4]==i).any() else None}
             for i,name in enumerate(FOREGROUND_APPS)}
    st_rows={name:{"count":int((data[5]==i).sum()),"accuracy":float((state[data[5]==i]==i).float().mean()) if (data[5]==i).any() else None}
             for i,name in enumerate(STATES)}
    measured=err[pres].numpy()
    summary={"visible_targets":int(pres.sum()),"tp":int((pred&pres).sum()),"fp":int((pred&~pres).sum()),
             "mean_px":float(measured.mean()),"p50_px":float(np.median(measured)),"p95_px":float(np.percentile(measured,95)),
             "coarse_mean_px":float(coarse_err[pres].mean()),
             "foreground_accuracy":float((active==data[4]).float().mean()),"state_accuracy":float((state==data[5]).float().mean()),
             "eligible_visual_targets":qualified,"per_target":per,"foreground":fg_rows,"state":st_rows}
    return summary

def fit(train,val,device,steps,initial,tag):
    torch.manual_seed(SEED+1);torch.cuda.manual_seed_all(SEED+1)
    net=SpatialBackbone().to(device,memory_format=torch.channels_last)
    net.load_state_dict(initial)
    # same augmentation/batch schedule in both declared variants
    torch.manual_seed(SEED+2);torch.cuda.manual_seed_all(SEED+2)
    opt=torch.optim.AdamW(net.parameters(),lr=.0028,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00015)
    t=perf_counter()
    net.train()
    for i in range(steps):
        ids=torch.randint(len(train[0]),(12,),device=device)
        rgb,pr,xy=[x[ids] for x in train[:3]]
        rgb,pr,xy=augment_desktop_batch(rgb,pr,xy)
        heat,offs,mask=_build_gaussian_targets(pr,xy)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            o=net(rgb)
            hm=_focal_heatmap_loss(o["target_logits"].float(),heat)
            ex=mask.unsqueeze(2).expand_as(offs)
            off=F.smooth_l1_loss(o["offsets"].float()[ex],offs[ex],beta=1.5) if ex.any() else torch.zeros((),device=device)
            fg=F.cross_entropy(o["fg_logits"].float(),train[4][ids])
            st=F.cross_entropy(o["state_logits"].float(),train[5][ids])
            loss=hm+.35*off+.65*fg+.65*st
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.5);opt.step();sched.step()
        if i==steps-1 or (i+1)%100==0:print(tag,i+1,"loss",round(float(loss.detach()),4),flush=True)
    torch.cuda.synchronize()
    record=measure(net,val,device);record["training_seconds"]=round(perf_counter()-t,3)
    return net,record

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset",type=Path,default=DATASET_DIR)
    parser.add_argument("--steps",type=int,default=400)
    parser.add_argument("--variant",choices=["scratch","transfer","paired"],default="paired")
    opts=parser.parse_args()
    if opts.steps<1 or not torch.cuda.is_available():raise RuntimeError("Positive steps and CUDA required")
    torch.set_num_threads(2);torch.manual_seed(SEED)
    (train,val),provenance=load_data(opts.dataset)
    print("owned capture corpus",provenance,flush=True)
    device=torch.device("cuda");train=tuple(x.to(device) for x in train)
    initial={k:v.clone() for k,v in SpatialBackbone().state_dict().items()}
    transfer_path=OUT/"relay_localization_candidate.pt"
    transfer={k:v.clone() for k,v in initial.items()}
    # Do not inherit arbitrary synthetic label-channel heads; transfer feature extractor only.
    if transfer_path.is_file():
        src=torch.load(transfer_path,map_location="cpu",weights_only=True)["backbone"]
        prefixes=("stem.","stage2.","stage3.","stage4.","fpn_lat3.","fpn_fuse.")
        transfer.update({k:v for k,v in src.items() if k.startswith(prefixes) and k in transfer and v.shape==transfer[k].shape})
    options=[("scratch",initial),("transfer_feature_only",transfer)]
    if opts.variant!="paired":options=[options[0 if opts.variant=="scratch" else 1]]
    OUT.mkdir(exist_ok=True,parents=True)
    runs={}
    for label,init in options:
        net,metrics=fit(train,val,device,opts.steps,init,label)
        eligible=metrics["eligible_visual_targets"]
        # Avoid input on any app class whose validation foreground recognition wasn't demonstrated.
        eligible=[x for x in eligible if not x.startswith("app_") or
                  (metrics["foreground"].get(x[4:],{}).get("count",0)>=3 and
                   (metrics["foreground"].get(x[4:],{}).get("accuracy") or 0)>=.85)]
        metrics["eligible_visual_targets"]=eligible
        path=OUT/f"vision_native_localization_{label}.pt"
        torch.save({"backbone":{k:v.detach().cpu() for k,v in net.state_dict().items()},
                    "native_scope":"owned_tk_localization_only",
                    "eligible_visual_targets":eligible,"causal_verifier_trained":False,
                    "provenance":provenance},path)
        metrics["checkpoint"]=str(path.relative_to(ROOT));metrics["checkpoint_sha256"]=file_digest(path)
        runs[label]=metrics
        print(label,{k:v for k,v in metrics.items() if k not in ("per_target","foreground","state")},flush=True)
    # Selection prefers valid semantic scope, then recognition and spatial accuracy.
    best=max(runs,key=lambda name:(len(runs[name]["eligible_visual_targets"]),
                                  runs[name]["foreground_accuracy"],-runs[name]["mean_px"]))
    result={"scope":"actual owned-window native RGB; passive reset supervision only; no learned causal verifier",
            "seed":SEED,"steps_per_variant":opts.steps,"device":torch.cuda.get_device_name(0),
            "provenance":provenance,"selected_validation_candidate":best,"runs":runs}
    p=ROOT/"research"/"duplex_native_localization_training.json"
    p.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("selected",best,runs[best]["checkpoint"],flush=True)

if __name__=="__main__":main()
