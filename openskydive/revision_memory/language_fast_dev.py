"""L3 development. Generate fresh synthetic inputs and reuse anonymous L1 delay measurements only."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch

from .control import load_controller
from .language import BRANCHES, INTENTS, RECEIPTS, freeze
from .language_fast import DEFER, ROLES, TRAINED, Previews
from .language_fast_run import FastBatch
from .language_fast_train import development
from .language_run import MEMORY, CONTROL, ROOT, sha
from .memory import load_memory
from .scenario import HORIZON, TICK_MS, FIRST, Episode

DELAYS = ROOT/"research/revision_evidence/language/messages.csv"
OUT = ROOT/"research/revision_evidence/language_fast_dev"
COLUMNS = ("sample","role","label","side","oracle","delay_ms","receipt","activation","success",
           "moves","terminals","wrong","missing","late","extras","final_terminal")


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with args.delays.open(encoding="utf8",newline="") as source:
        durations=[float(row["latency_ms"]) for row in csv.DictReader(source)]
    if len(durations)!=184 or min(durations)<=0:
        raise ValueError("Expected the 184 anonymous L1 timings")
    durations=np.random.default_rng(731305).permutation(durations)
    memory=load_memory(MEMORY)
    factory=load_controller(CONTROL)
    preview=Previews(args.weights)
    output=io.StringIO()
    writer=csv.writer(output,lineterminator="\n")
    writer.writerow(COLUMNS)
    roles=ROLES+("oracle",)
    for rank,(text,label) in enumerate(development()):
        lag=math.ceil(durations[rank]/TICK_MS)
        sides,_,_=preview.predict(text)
        truth=INTENTS[label]
        sides["oracle"]=truth if truth in (0,1) else DEFER
        frozen=freeze(memory,65000+rank)
        for r in RECEIPTS:
            batch=FastBatch(memory,factory,frozen,r,roles)
            for t in range(HORIZON):
                batch.step(sides if t==r else None,label if t==r+lag else None)
            for arm in roles:
                episodes=[e for e in batch.episodes() if e["role"]==arm]
                moves=term=correct=wrong=missing=late=extras=terminal=0
                for ep in episodes:
                    history=ep["history"]
                    env=Episode(frozen[history][0],FIRST,ep["swap"])
                    for t,act in enumerate(ep["actions"]):
                        if t==r and truth is not None:
                            env.revise(truth)
                        env.advance(act)
                    actual=ep["actions"]
                    moves+=sum(a in (1,2) for a in actual[r:r+lag])
                    term+=sum(a in (3,4) for a in actual[r:r+lag])
                    terminal+=sum(a in (3,4) for a in actual[r:])
                    if truth is None:
                        continue
                    result=env.finish()
                    correct+=int(result.success)
                    wrong+=int(result.wrong)
                    missing+=int(result.held and truth!=2)
                    late+=int(result.late)
                    extras+=result.stop_extras
                assert term==0 and len(episodes)==len(BRANCHES)
                writer.writerow([rank,arm,label,sides[arm],sides["oracle"],float(durations[rank]),r,
                                 r+lag,correct if truth is not None else -1,
                                 moves,term,wrong,missing,late,extras,terminal])
    args.out.mkdir(parents=True,exist_ok=False)
    payload=gzip.compress(output.getvalue().encode("ascii"),mtime=0)
    (args.out/"development.csv.gz").write_bytes(payload)
    training=json.loads((args.weights/"train.json").read_text(encoding="utf8"))
    record=dict(sha256=hashlib.sha256(payload).hexdigest(),durations_sha256=sha(args.delays),training=training)
    (args.out/"design.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")
    from .language_fast_compact import report
    report(args.out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,default=TRAINED)
    parser.add_argument("--delays",type=Path,default=DELAYS)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args())


if __name__=="__main__":
    main()
