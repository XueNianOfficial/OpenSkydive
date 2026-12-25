"""Frozen synthetic-passive localization experiment; no native data in training.

Generate and validate synthetic source-defined raster corpus first. Train one
SpatialBackbone candidate with periodic checkpoints. A distinct CPU command may
evaluate the frozen final candidate once on immutable owned native smoke frames.
Never writes default vision.pt or enables native action execution.
"""
from __future__ import annotations

import argparse, hashlib, json, os, subprocess, time
from pathlib import Path
import numpy as np

from openskydive.duplex import OUT, ROOT, TARGETS, FOREGROUND_APPS, STATES
from openskydive.duplex.passive_scene_synthetic import DOMAIN, corpus

KEYS=("rgb","target_present","target_xy","target_boxes","foreground_idx","state_idx")
TRAIN_N=144; VAL_N=48; STEPS=120; BATCH=6; SEED=151629
NATIVE_ROOT=OUT/"native_singlewindow_smoke_20261225_v1"
CONFIG=ROOT/"research"/"duplex_passive_synthetic_protocol.json"


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()


def write_new(path,obj):
    if path.exists():raise FileExistsError(path)
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("x",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def config():
    d=json.loads(CONFIG.read_text(encoding="utf-8"))
    files=d["source_sha256"]
    for path,expected in files.items():
        if digest(ROOT/path)!=expected:raise ValueError(f"Frozen source changed: {path}")
    return d


def generate(output):
    cfg=config(); output.mkdir(exist_ok=False)
    seen=set();report={"domain":DOMAIN,"protocol_sha256":digest(CONFIG),"splits":{}}
    for split,n in (("train",TRAIN_N),("val",VAL_N)):
        data,meta=corpus(split,n);assert tuple(data["rgb"].shape)==(n,600,960,3)
        hashes=[hashlib.sha256(x.tobytes()).hexdigest() for x in data["rgb"]]
        if len(set(hashes))!=n or seen.intersection(hashes):raise ValueError("Duplicate synthetic RGB across frozen folds")
        seen.update(hashes)
        counts=data["target_present"].sum(0).tolist()
        if min(counts)<1:raise ValueError("Synthetic fold missing target classes")
        path=output/f"{split}.npz"
        with path.open("xb") as f:np.savez_compressed(f,**data)
        report["splits"][split]={"count":n,"sha256":digest(path),"unique_rgb":len(set(hashes)),
            "seeds":[m["spec"]["seed"] for m in meta],"font_families":sorted({m["spec"]["font_family"] for m in meta}),
            "target_counts":dict(zip(TARGETS,counts)),"foreground_counts":dict(zip(FOREGROUND_APPS,np.bincount(data["foreground_idx"],minlength=len(FOREGROUND_APPS)).tolist())),
            "state_counts":dict(zip(STATES,np.bincount(data["state_idx"],minlength=len(STATES)).tolist())),"metadata":meta}
    write_new(output/"manifest.json",report)
    print("SYNTHETIC_FROZEN",[(k,v["count"],min(v["target_counts"].values())) for k,v in report["splits"].items()],flush=True)


def load_dataset(dataset):
    import torch
    m=json.loads((dataset/"manifest.json").read_text(encoding="utf-8"))
    if m["domain"]!=DOMAIN or m["protocol_sha256"]!=digest(CONFIG):raise ValueError("Wrong synthetic provenance")
    result=[]
    for split,n in (("train",TRAIN_N),("val",VAL_N)):
        p=dataset/f"{split}.npz"; info=m["splits"][split]
        if digest(p)!=info["sha256"] or info["count"]!=n:raise ValueError("Frozen synthetic corpus changed")
        with np.load(p,allow_pickle=False) as z:result.append(tuple(torch.from_numpy(z[k].copy()) for k in KEYS))
    return result,m


def telemetry():
    command=["nvidia-smi","--query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu","--format=csv,noheader,nounits"]
    raw=subprocess.run(command,capture_output=True,text=True,timeout=4,check=True,creationflags=subprocess.CREATE_NO_WINDOW).stdout.strip()
    line=raw.splitlines()
    if len(line)!=1:raise RuntimeError("Expected one local GPU telemetry row")
    temp,used,total,util=(float(x.strip()) for x in line[0].split(','))
    cmd="@(Get-WinEvent -FilterHashtable @{LogName='System';StartTime=(Get-Date).AddSeconds(-90);Level=1,2,3} -ErrorAction SilentlyContinue | Where-Object {$_.ProviderName -match 'WHEA|Display|nvlddmkm|Kernel-Power'}).Count"
    events=int(subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",cmd],capture_output=True,text=True,timeout=5,check=True,creationflags=subprocess.CREATE_NO_WINDOW).stdout.strip())
    row={"temperature_c":temp,"memory_used_mib":used,"memory_total_mib":total,"utilization_percent":util,"recent_gpu_kernel_warning_count":events}
    if temp>=80 or total-used<3072 or events:raise RuntimeError(f"GPU/system telemetry abort: {row}")
    return row


def save_candidate(net,path,step,provenance):
    import torch
    if path.exists():raise FileExistsError(path)
    tmp=path.with_suffix('.tmp.pt')
    torch.save({"backbone":{k:v.detach().cpu() for k,v in net.state_dict().items()},"domain":DOMAIN,
                "native_scope":"none_synthetic_research_only","causal_verifier_trained":False,
                "step":step,"protocol_sha256":digest(CONFIG),"provenance":provenance},tmp)
    os.replace(tmp,path)
    return digest(path)


def _measure(net,data,device):
    from tools.duplex_native_localization_train import measure
    result=measure(net,data,device)
    result.pop('eligible_visual_targets',None)
    for item in result['per_target'].values():item.pop('qualified',None)
    result["qualified_for_native_execution"]=False
    return result


def train(dataset,output):
    cfg=config()
    import torch
    from torch.nn import functional as F
    from openskydive.duplex.model import SpatialBackbone
    from openskydive.duplex.train import _build_gaussian_targets,_focal_heatmap_loss,augment_desktop_batch
    if not torch.cuda.is_available():raise RuntimeError("Local CUDA unavailable")
    torch.set_num_threads(1);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    (train,val),m=load_dataset(dataset);output.mkdir(exist_ok=False)
    initial_telemetry=telemetry();print('GPU_PRE',initial_telemetry,flush=True)
    if initial_telemetry['utilization_percent']>35 or initial_telemetry['memory_used_mib']>6000:raise RuntimeError("GPU not quiet for this bounded run")
    device=torch.device('cuda');train=tuple(x.to(device) for x in train)
    net=SpatialBackbone().to(device,memory_format=torch.channels_last)
    provenance={"dataset_manifest_sha256":digest(dataset/'manifest.json'),"train_sha256":m['splits']['train']['sha256'],"val_sha256":m['splits']['val']['sha256'],"training_domain":DOMAIN,"native_data_used":False}
    initial=_measure(net,val,device)
    torch.cuda.synchronize();measurements=[{'step':0,**telemetry()}]
    opt=torch.optim.AdamW(net.parameters(),lr=.0028,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00015)
    rng=torch.Generator(device=device).manual_seed(SEED+1)
    checkpoints=[];losses=[];t=time.perf_counter();net.train()
    for step in range(1,STEPS+1):
        ids=torch.randint(TRAIN_N,(BATCH,),device=device,generator=rng)
        rgb,pres,xy=[x[ids] for x in train[:3]]
        rgb,pres,xy=augment_desktop_batch(rgb,pres,xy)
        heat,offs,mask=_build_gaussian_targets(pres,xy)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            o=net(rgb);hm=_focal_heatmap_loss(o['target_logits'].float(),heat)
            valid=mask.unsqueeze(2).expand_as(offs)
            loc=F.smooth_l1_loss(o['offsets'].float()[valid],offs[valid],beta=1.5)
            fg=F.cross_entropy(o['fg_logits'].float(),train[4][ids]);st=F.cross_entropy(o['state_logits'].float(),train[5][ids]);loss=hm+.35*loc+.65*fg+.65*st
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.5);opt.step();sched.step()
        if step%40==0:
            torch.cuda.synchronize();check=output/f'candidate_step_{step:03d}.pt';h=save_candidate(net,check,step,provenance)
            checkpoints.append({'step':step,'file':check.name,'sha256':h});losses.append({'step':step,'loss':float(loss.detach())});measurements.append({'step':step,**telemetry()});print('CHECKPOINT',step,round(losses[-1]['loss'],5),measurements[-1],flush=True)
    final=_measure(net,val,device);torch.cuda.synchronize();measurements.append({'step':'post_eval',**telemetry()})
    report={"scope":"actual CUDA training on synthetic source-defined raster only; separate held-out synthetic seeds; native data absent; no causal or native deployment claim","domain":DOMAIN,"protocol_sha256":digest(CONFIG),"provenance":provenance,"steps":STEPS,"batch":BATCH,"device":torch.cuda.get_device_name(0),"training_and_eval_seconds":round(time.perf_counter()-t,3),"initial_val":initial,"final_val":final,"losses":losses,"checkpoints":checkpoints,"telemetry":measurements,"frozen_candidate":checkpoints[-1]}
    write_new(output/'synthetic_report.json',report);print('FROZEN_SYNTHETIC_RESULT',{k:final[k] for k in ('visible_targets','tp','fp','mean_px','p95_px','foreground_accuracy','state_accuracy')},flush=True)


def evaluate_native(output,report_file):
    cfg=config()
    import torch
    from openskydive.duplex.model import SpatialBackbone
    torch.set_num_threads(1)
    if report_file.exists():raise FileExistsError('Native pilot already evaluated; no repeat')
    training=json.loads((output/'synthetic_report.json').read_text(encoding='utf-8'))
    if training['protocol_sha256']!=digest(CONFIG):raise ValueError('Frozen protocol mismatch')
    ref=training['frozen_candidate'];candidate=output/ref['file']
    if digest(candidate)!=ref['sha256'] or ref['step']!=STEPS:raise ValueError('Frozen candidate mismatch')
    manifest_path=NATIVE_ROOT/'manifest.json'
    if digest(manifest_path)!=cfg['native_smoke_manifest_sha256']:raise ValueError('Native pilot manifest changed')
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if not manifest['complete'] or manifest['domain']!='native_singlewindow_passive_v1' or manifest['accepted_count']!=4:raise ValueError('Unexpected pilot scope')
    rows=[]
    for r in manifest['accepted_frames']:
        f=NATIVE_ROOT/r['frame_ref']
        if digest(f)!=r['file_sha256']:raise ValueError('Native pilot frame artifact mismatch')
        with np.load(f,allow_pickle=False) as z:
            if hashlib.sha256(z['rgb'].tobytes()).hexdigest()!=r['rgb_sha256']:raise ValueError('Native pilot raw RGB mismatch')
            rows.append({k:z[k].copy() for k in KEYS})
    data=tuple(torch.from_numpy(np.stack([r[k] for r in rows])) for k in KEYS)
    checkpoint=torch.load(candidate,map_location='cpu',weights_only=True)
    if checkpoint['domain']!=DOMAIN or checkpoint['native_scope']!='none_synthetic_research_only' or checkpoint['causal_verifier_trained']:raise ValueError('Candidate scope invalid')
    net=SpatialBackbone();net.load_state_dict(checkpoint['backbone']);metrics=_measure(net,data,torch.device('cpu'))
    outcome={"scope":"one frozen synthetic-only candidate on four immutable owned native singlewindow frames; cross-domain pilot only (no native tuning/training, actions or generalization claim)","protocol_sha256":digest(CONFIG),"checkpoint_sha256":ref['sha256'],"native_manifest_sha256":digest(manifest_path),"native_domain":manifest['domain'],"frame_count":4,"frame_rgb_hashes":[r['rgb_sha256'] for r in manifest['accepted_frames']],"metrics":metrics,"native_default_promoted":False}
    write_new(report_file,outcome);print('NATIVE_PILOT_ONCE',{k:metrics[k] for k in ('visible_targets','tp','fp','mean_px','p95_px','foreground_accuracy','state_accuracy')},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['generate','train','native-eval']);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path);p.add_argument('--native-report',type=Path)
    a=p.parse_args()
    if a.mode=='generate':generate(a.dataset)
    elif a.mode=='train':train(a.dataset,a.output)
    else:evaluate_native(a.output,a.native_report)

if __name__=='__main__':main()
