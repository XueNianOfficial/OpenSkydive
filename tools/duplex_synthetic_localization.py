"""GPU ablation on existing Relay procedural renderer; no OS window or input.

The first eight Relay letter glyphs are arbitrary localization classes mapped to
the first eight Stage15 head channels, not learned semantics of native apps.
Only the launcher localization/offset head is trained. No effect, receipt,
foreground or action verification claim, and no default vision.pt is written.
"""
from __future__ import annotations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from openskydive.relay.desk import render, sample
from openskydive.duplex import OUT, ROOT, TARGETS, TARGET_INDEX, APP_CODES, APP_TO_TARGET
from openskydive.duplex.model import SpatialBackbone, GRID_H, GRID_W, STRIDE, HALF_STRIDE
from openskydive.duplex.train import _build_gaussian_targets, _focal_heatmap_loss

SEED=155015
MAPPING={**{letter:TARGET_INDEX[APP_TO_TARGET[code]] for letter,code in zip("ABCDEFGH",APP_CODES)},
         ">":TARGET_INDEX["page_flip"]}
CHANNELS=list(MAPPING.values())


def corpus(start,count):
    imgs=[]; pres=[]; xy=[]
    for i in range(start,start+count):
        rgb,hit,_=render(sample(i))
        rgb=np.pad(rgb,((0,24),(0,0),(0,0)),mode="edge")
        present=np.zeros(len(TARGETS),bool); points=np.zeros((len(TARGETS),2),np.float32)
        for letter,position in hit.items():
            if letter in MAPPING:
                k=MAPPING[letter]; present[k]=True; points[k]=position
        imgs.append(rgb);pres.append(present);xy.append(points)
    return torch.from_numpy(np.stack(imgs)),torch.from_numpy(np.stack(pres)),torch.from_numpy(np.stack(xy))


@torch.inference_mode()
def measure(net, data, device, offsets):
    net.eval()
    count=tp=fp=fn=0
    distances=[]; confident_distances=[]
    for rgb,pres,xy in zip(*(x.split(12) for x in data)):
        out=net(rgb.to(device))
        score,idx=out["target_logits"].flatten(2).max(2)
        score=score.sigmoid().cpu();idx=idx.cpu()
        row=idx//GRID_W;col=idx%GRID_W
        cx=col*STRIDE+HALF_STRIDE;cy=row*STRIDE+HALF_STRIDE
        if offsets:
            flat=out["offsets"].flatten(3).cpu()
            off=flat.gather(3,idx[:,:,None,None].expand(-1,-1,2,1)).squeeze(-1)
            cx=cx+off[:,:,0];cy=cy+off[:,:,1]
        dist=torch.stack([cx,cy],dim=-1).sub(xy).norm(dim=-1)
        mask=pres[:,CHANNELS];conf=score[:,CHANNELS]>=.45
        count+=int(mask.sum());tp+=int((mask&conf).sum());fp+=int((~mask&conf).sum());fn+=int((mask&~conf).sum())
        d=dist[:,CHANNELS]
        distances+=d[mask].tolist();confident_distances+=d[mask&conf].tolist()
    d=np.array(distances,dtype=float)
    return {"targets":count,"true_positive":tp,"false_positive":fp,"false_negative":fn,
            "recall":tp/max(1,tp+fn),"precision":tp/max(1,tp+fp),
            "mean_px_all_visible":float(d.mean()),"p50_px_all_visible":float(np.median(d)),
            "p95_px_all_visible":float(np.percentile(d,95)),
            "within_12px_all_visible":float((d<=12).mean()),
            "within_24px_all_visible":float((d<=24).mean()),
            "mean_px_confident":float(np.mean(confident_distances)) if confident_distances else None}


def main():
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("This bounded experiment expects local CUDA")
    device=torch.device("cuda")
    train=corpus(18000,192); val=corpus(27000,64)
    train=tuple(x.to(device) for x in train)
    torch.manual_seed(SEED)
    init=SpatialBackbone().state_dict()
    runs={}
    for label,weight in (("coarse_only",0.0),("learned_offsets",.35)):
        torch.manual_seed(SEED+1);torch.cuda.manual_seed_all(SEED+1)
        net=SpatialBackbone().to(device,memory_format=torch.channels_last)
        net.load_state_dict(init)
        # Re-seed after constructing network; identical sample order.
        g=torch.Generator(device=device).manual_seed(SEED+2)
        opt=torch.optim.AdamW(net.parameters(),lr=.0028,weight_decay=1e-4)
        steps=160
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00012)
        t=perf_counter()
        net.train()
        for i in range(steps):
            ids=torch.randint(len(train[0]),(8,),device=device,generator=g)
            rgb,pr,points=[x[ids] for x in train]
            heat,offs,mask=_build_gaussian_targets(pr,points)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                result=net(rgb)
                hm=_focal_heatmap_loss(result["target_logits"][:,CHANNELS].float(),heat[:,CHANNELS])
                exp=mask.unsqueeze(2).expand_as(offs)
                offset=F.smooth_l1_loss(result["offsets"].float()[exp],offs[exp],beta=1.5)
                loss=hm+weight*offset
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.5);opt.step();sched.step()
            if (i+1)%80==0:
                print(label,i+1,"loss",round(float(loss.detach()),4),flush=True)
        torch.cuda.synchronize()
        runs[label]={"seconds":round(perf_counter()-t,3),
                     "metrics_coarse":measure(net,val,device,False),
                     "metrics_offset":measure(net,val,device,True) if weight else None}
        if weight:
            OUT.mkdir(parents=True,exist_ok=True)
            torch.save({"backbone":{k:v.detach().cpu() for k,v in net.state_dict().items()},
                        "scope":"Relay synthetic glyph localization only; not for native deployment"},
                       OUT/"relay_localization_candidate.pt")
    report={"scope":"synthetic existing Relay renderer; arbitrary label-channel aliases; no native frames, no actions",
            "seed":SEED,"train_range":[18000,18191],"val_range":[27000,27063],
            "train_count":192,"val_count":64,"steps_each":160,"shared_initialization_and_batch_order":True,
            "classes":list(MAPPING),"device":torch.cuda.get_device_name(0),
            "candidate_checkpoint":"artifacts/duplex/relay_localization_candidate.pt","runs":runs}
    path=ROOT/"research"/"duplex_synthetic_localization.json"
    path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report,indent=2),flush=True)

if __name__=="__main__":main()
