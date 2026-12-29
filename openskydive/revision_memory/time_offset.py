"""T1 training-only, post-development fixed-offset diagnostic. Never used by the runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .language_run import sha
from .memory_robust import load_robust
from .time_gate import ROOT,TRAINED,VISUAL
from .time_train import table,training_contract


TRAIN_HASH="5912ab9f55737b9186c18ec78824cdba060d6952c06fcfc4eb3ace3ac09e0336"
LOCK_HASH="0f856213cea0581b728c7ee0660bdce62f6b902505899a33069de0816dc2988e"
GRID=tuple(range(-250,251))
OUT=ROOT/"artifacts/time/offset01.json"


def select_offset(x,y):
    """Maximize single-branch hits. Break ties by smallest absolute, then signed offset."""
    x=np.asarray(x,dtype=np.float64)
    y=np.asarray(y)
    if (x.shape!=(len(y),2) or y.ndim!=1 or not len(y) or not np.isfinite(x).all()
        or not np.isin(y,(0,1)).all()):
        raise ValueError("Need n pairs of training offsets and binary targets")
    counts={b:int((np.abs(x-b).argmin(-1)==y).sum()) for b in GRID}
    b=min(GRID,key=lambda v:(-counts[v],abs(v),v))
    return dict(offset_ms=b,rows=len(y),hits=counts[b],unshifted_hits=counts[0],
                tied_offsets=sum(v==counts[b] for v in counts.values()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-lock",type=Path,default=TRAINED/"train-lock.json")
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    assert sha(args.train_lock)==LOCK_HASH
    assert json.loads(args.train_lock.read_text(encoding="utf8"))==training_contract()
    if args.out.exists():
        raise FileExistsError("New output required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    memory=load_robust(VISUAL,"full_aug")
    x,y,_=table(memory,"train")
    assert len(y)==1920 and hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()==TRAIN_HASH
    result=dict(train_lock=LOCK_HASH,training_input=TRAIN_HASH,method=sha(Path(__file__)),**select_offset(x,y))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")
    print(json.dumps(result))


if __name__=="__main__":
    main()
