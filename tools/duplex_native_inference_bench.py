"""CUDA inference latency on real owned-window validation captures, no live desktop.

Graph/eager operate on identical checkpoint and RGB frames; this is offline
native-capture inference, not actual capture or end-to-end motor performance.
"""
import argparse,hashlib,json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from openskydive.duplex import ROOT
from openskydive.duplex.model import DuplexVision

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--samples",type=int,default=200)
    opts=parser.parse_args()
    torch.set_num_threads(1)
    raw=torch.load(opts.dataset/"val.pt",map_location="cpu",weights_only=True)
    if raw.get("capture_backend")!="owned_hwnd_printwindow":raise ValueError("not owned native captures")
    rgbs=raw["rgb"].numpy()
    graph=DuplexVision.load(opts.checkpoint,device="cuda",use_cuda_graph=True)
    eager=DuplexVision.load(opts.checkpoint,device="cuda",use_cuda_graph=False)
    if graph.native_scope!="owned_tk_localization_only":raise ValueError("wrong model scope")
    for i in range(20):
        graph.see(rgbs[i%len(rgbs)]);eager.see_eager(rgbs[i%len(rgbs)])
    # Randomized within each pair controls order effects.
    order=np.random.default_rng(151603).integers(0,2,size=opts.samples)
    times={"graph":[],"eager":[]};diffs=[];xy_diff=[]
    for i,flip in enumerate(order):
        rgb=rgbs[i%len(rgbs)]
        outputs={}
        for key in (("eager","graph") if flip else ("graph","eager")):
            t=perf_counter()
            outputs[key]=graph.see(rgb) if key=="graph" else eager.see_eager(rgb)
            times[key].append((perf_counter()-t)*1e3)
        a,b=outputs["graph"],outputs["eager"]
        diffs.append(float((a.raw_scores-b.raw_scores).abs().max()))
        xy_diff.append(max(float(np.linalg.norm(np.asarray(a.target_xy[k])-np.asarray(b.target_xy[k])))
                           for k in a.target_xy if k in b.target_xy))
    result={"scope":"offline inference on actual owned HWND capture frames; no desktop live capture/input",
            "checkpoint":opts.checkpoint.name,"checkpoint_sha256":hashlib.sha256(opts.checkpoint.read_bytes()).hexdigest(),
            "val_frames":len(rgbs),"samples_each":opts.samples,"paired_order_seed":151603,
            "timer_scope":"synchronous host inference return, includes execution/synchronization",
            "graph_active":graph.cuda_graph_active,"max_packed_abs_diff":max(diffs),"max_coordinate_diff":max(xy_diff),
            "latency":{k:{"p50_ms":float(np.median(v)),"p95_ms":float(np.percentile(v,95)),"mean_ms":float(np.mean(v))}
                       for k,v in times.items()}}
    (ROOT/"research"/"duplex_native_inference_bench.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":main()
