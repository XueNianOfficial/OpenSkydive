"""Incremental passive native localization corpus, one owned GUI session only.

Not a causal training set: no motor input or synthetic transitions are emitted.
Each complete owned-window RGB+oracle frame is saved atomically before proceeding.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import ARENA_H, ARENA_W, TARGETS, STATES, FOREGROUND_APPS, TARGET_INDEX, STATE_INDEX
from .desktop_env import RealDesktopEnv, SAMPLE_NOTES, SAMPLE_CALCS
from .native_guard import SafetyViolationError
from .win32_driver import MssArenaFeed

APPS=("calc","calendar","mail","files","terminal","notes","settings","notepad")


def collect(out_dir: Path, train_per_app: int=6, val_per_app: int=3) -> dict:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("Refusing to overwrite prior native corpus artifacts")
    if not (1<=train_per_app<=12 and 1<=val_per_app<=6):
        raise ValueError("Bounded native collector supports train_per_app 1..12, val_per_app 1..6")
    out_dir.mkdir(parents=True,exist_ok=True)
    frame_dir=out_dir/"frames"
    frame_dir.mkdir()
    torch.set_num_threads(2)
    run_id=out_dir.name
    groups={ "train":[], "val":[] }
    planned={"train":len(APPS)*train_per_app,"val":len(APPS)*val_per_app}
    start=perf_counter()
    failure=""
    try:
        with RealDesktopEnv(seed=41000,input_backend="targeted_native") as env:
            feed=env.attach_feed(MssArenaFeed(continuous=False))
            try:
                for app_i,app in enumerate(APPS):
                    for k in range(max(train_per_app,val_per_app)):
                        for split,n,base in (("train",train_per_app,41000),("val",val_per_app,91000)):
                            if k>=n:
                                continue
                            seed=base+100*app_i+k
                            rng=random.Random(seed)
                            # Seed-disjoint layouts; same owned Tk domain, no
                            # claim of a held-out screenshot renderer.
                            st=("ready","saved","busy")[k%3]
                            theme=(app_i+k+int(split=="val"))%3
                            env.capture_guard.require_live_session()
                            env.reset(seed=seed,active_app=app,flipped=bool((k+app_i)%2),
                                      page=(k//2+app_i)%2,theme=theme,
                                      initial_calc=rng.choice(SAMPLE_CALCS),
                                      initial_note=rng.choice(SAMPLE_NOTES),
                                      initial_slider=(17+13*k+11*app_i)%101,
                                      initial_toggles={"toggle_sync":bool(k%2),
                                                       "toggle_notify":bool(app_i%2),
                                                       "toggle_turbo":bool((k+app_i)%2)},
                                      state_override=st)
                            oracle=env.evaluator.snapshot()
                            if oracle.active_app!=app:
                                raise SafetyViolationError("Independent owned oracle differs from requested active app")
                            frame=feed.grab_once()
                            env.capture_guard.require_live_session()
                            if frame.rgb.shape!=(ARENA_H,ARENA_W,3) or not frame.rgb.any():
                                raise SafetyViolationError("Native owned surface frame invalid")
                            n_target=len(TARGETS)
                            present=np.zeros(n_target,dtype=np.bool_)
                            xy=np.full((n_target,2),-1.,dtype=np.float32)
                            boxes=np.zeros((n_target,4),dtype=np.float32)
                            for name,center in oracle.target_centers.items():
                                if name in TARGET_INDEX:
                                    i=TARGET_INDEX[name]; present[i]=True;xy[i]=center
                            for name,box in oracle.target_boxes.items():
                                if name in TARGET_INDEX: boxes[TARGET_INDEX[name]]=box
                            meta={"seed":seed,"group_id":f"{split}:{seed}","run_id":run_id,
                                  "active_app":oracle.active_app,"state":oracle.state,
                                  "page":oracle.page,"flipped":oracle.flipped,"theme":theme,
                                  "layout_family":f"{split}:{seed}", "font_family":"Microsoft YaHei UI",
                                  "capture_backend":"owned_hwnd_printwindow","input_backend":"targeted_native",
                                  "capture_seq":frame.seq,"capture_start":frame.start,"capture_end":frame.end}
                            row={"rgb":frame.rgb,"target_present":present,"target_xy":xy,"target_boxes":boxes,
                                 "state_idx":np.int64(STATE_INDEX[oracle.state]),
                                 "foreground_idx":np.int64(FOREGROUND_APPS.index(oracle.active_app))}
                            path=frame_dir/f"{split}-{seed}.npz"
                            tmp=path.with_suffix(".tmp.npz")
                            np.savez_compressed(tmp,**row,meta=json.dumps(meta,ensure_ascii=False))
                            os.replace(tmp,path)
                            groups[split].append((path,meta))
                            print(f"PASSIVE {split} {len(groups[split])}/{planned[split]} app={app} seed={seed}",flush=True)
            finally:
                feed.stop()
    except Exception as exc:
        failure=f"{type(exc).__name__}: {exc}"
        print("PASSIVE_STOP "+failure,flush=True)
    for split,entries in groups.items():
        if not entries: continue
        arrays=[]
        for path,_ in entries:
            with np.load(path,allow_pickle=False) as data:
                arrays.append({k:data[k] for k in ("rgb","target_present","target_xy","target_boxes","state_idx","foreground_idx")})
        blob={k:torch.from_numpy(np.stack([r[k] for r in arrays])) for k in arrays[0]}
        blob.update({"meta":[m for _,m in entries],"capture_backend":"owned_hwnd_printwindow",
                     "editor_backend":"owned_tk_editor","input_backend":"targeted_native",
                     "pair_provenance":"none_passive_localization",
                     "transitions":{k:torch.empty(0,dtype=torch.int64) for k in
                         ("before_idx","after_idx","action_idx","target_idx","verdict_idx")},
                     "receipts":{"before_idx":torch.empty(0,dtype=torch.int64),
                                 "after_idx":torch.empty(0,dtype=torch.int64),
                                 "roi_boxes":torch.empty((0,4),dtype=torch.float32),
                                 "changed":torch.empty(0),"corrupted":torch.empty(0)}})
        tmp=out_dir/f"{split}.tmp.pt";torch.save(blob,tmp);os.replace(tmp,out_dir/f"{split}.pt")
    manifest={"run_id":run_id,"capture_backend":"owned_hwnd_printwindow","editor_backend":"owned_tk_editor",
              "input_backend":"targeted_native","pair_provenance":"none_passive_localization",
              "train_frames":len(groups["train"]),"val_frames":len(groups["val"]),
              "planned":planned,"complete":not failure,"abort_reason":failure,
              "train_seeds":[m["seed"] for _,m in groups["train"]],
              "val_seeds":[m["seed"] for _,m in groups["val"]],
              "train_apps":[m["active_app"] for _,m in groups["train"]],
              "val_apps":[m["active_app"] for _,m in groups["val"]],
              "elapsed_seconds":perf_counter()-start,"transition_pairs_train":0,"transition_pairs_val":0,
              "receipt_pairs_train":0,"receipt_pairs_val":0}
    tmp=out_dir/"manifest.tmp.json";tmp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8");os.replace(tmp,out_dir/"manifest.json")
    return manifest


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--train-per-app",type=int,default=6)
    p.add_argument("--val-per-app",type=int,default=3)
    a=p.parse_args()
    print("PASSIVE_RESULT "+json.dumps(collect(a.output,a.train_per_app,a.val_per_app),ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()

