"""Chunked training and development collection. Does not construct reserved scenes."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .margin import RANGES, CONTROL, MEMORY, ROOT, observe, enumerate_all, frozen


BASE = ROOT/"artifacts/margin"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature():
    home = Path(__file__).resolve().parent
    files = [home/n for n in ("margin.py","margin_collect.py","scenario.py","benchmark.py",
                              "control.py","memory.py")]
    return {str(p.relative_to(ROOT).as_posix()):sha(p)
            for p in [*files,MEMORY,CONTROL,ROOT/"research/REVISION_MARGIN_REGISTER.zh-CN.md"]}


def collection_digest():
    return hashlib.sha256(str(sorted(signature().items())).encode()).hexdigest()


def gather(subset, first, limit):
    if subset not in ("train","dev"):
        raise ValueError("Collector accepts only training and development")
    memory, factory = frozen()
    output = BASE/subset
    output.mkdir(exist_ok=True,parents=True)
    start = perf_counter()
    fingerprint = collection_digest()
    for i in range(first,min(first+limit,RANGES[subset][2])):
        if (BASE/"pause").exists():
            print("Stopped cleanly between complete families",flush=True)
            return
        file = output/f"{i:03d}.npz"
        if file.exists():
            with np.load(file,allow_pickle=False) as found:
                assert found["signature"].item()==fingerprint
            continue
        snapshot = observe(memory,factory,subset,i)
        outcomes = enumerate_all(snapshot,factory)
        with file.open("xb") as f:
            np.savez_compressed(f,features=snapshot.features,sent=snapshot.sent,
                                signature=fingerprint,index=i,partition=subset,**outcomes)
        if i==first or (i+1)%4==0 or (i+1)==min(first+limit,RANGES[subset][2]):
            print(subset,"completed through",i,"elapsed seconds",round(perf_counter()-start,2),flush=True)


def load(subset):
    if subset not in ("train","dev"):
        raise ValueError("Training process cannot open a reserved partition")
    inputs = []
    fingerprint=collection_digest()
    for i in range(RANGES[subset][2]):
        with np.load(BASE/subset/f"{i:03d}.npz",allow_pickle=False) as record:
            assert record["signature"].item()==fingerprint
            assert record["index"].item()==i and record["partition"].item()==subset
            inputs.append({k:record[k] for k in record.files if k not in ("signature","index","partition")})
    return {k:np.stack([row[k] for row in inputs]) for k in inputs[0]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset",choices=("train","dev"),required=True)
    parser.add_argument("--first",type=int,default=0)
    parser.add_argument("--limit",type=int,default=64)
    parser.add_argument("--threads",type=int,choices=range(1,5),default=2)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    gather(args.subset,args.first,args.limit)


if __name__=="__main__":
    main()
