"""Freeze, commit causal choices, then score. No look at the reserved images during lock."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from .margin import RANGES, SEEDS, observe, frozen, enumerate_all
from .margin_collect import BASE, signature, sha
from .margin_fit import models, decide
from .margin_score import score


def lock_record():
    home = Path(__file__).resolve().parent
    files = [home/n for n in ("margin_seal.py","margin_score.py","margin_fit.py")]
    files.extend(BASE/"models"/f"{seed}.pt" for seed in SEEDS)
    files.append(BASE/"models"/"fit.json")
    return dict(base=signature(),frozen={f.name:sha(f) for f in files},partition=list(RANGES["sealed"]))


def write_json(file,values):
    with file.open("x",encoding="utf8") as f:
        json.dump(values,f,indent=2)
        f.write("\n")


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def choose(out):
    memory,factory = frozen()
    bundle = models(BASE/"models")
    n = RANGES["sealed"][2]
    # Before exploring any continuation, save a prediction for every reserved prefix.
    inputs = np.stack([observe(memory,factory,"sealed",i).features for i in range(n)])
    choices,when,later = decide(bundle,inputs)
    with (out/"choices.npz").open("xb") as stream:
        np.savez_compressed(stream,features=inputs,when=when,later=later,
                            **{"pick_"+k:v for k,v in choices.items()})
    write_json(out/"decision.json",dict(locked=sha(out/"lock.json"),n=n,
                                        choice_digest=sha(out/"choices.npz")))
    print("Committed causal decisions only",n,flush=True)


def finish(out):
    signed = read(out/"decision.json")
    assert signed["locked"]==sha(out/"lock.json")
    assert signed["choice_digest"]==sha(out/"choices.npz")
    with np.load(out/"choices.npz",allow_pickle=False) as raw:
        chosen = {k[5:]:raw[k] for k in raw.files if k.startswith("pick_")}
        features,when,later=raw["features"],raw["when"],raw["later"]
    assert signed["n"]==len(features)==RANGES["sealed"][2]
    memory,factory = frozen()
    all_data = []
    for i in range(len(features)):
        if (BASE/"pause").exists():
            print("Paused after",i,"families",flush=True)
            return
        path = out/f"family{i:03d}.npz"
        if not path.exists():
            snapshot = observe(memory,factory,"sealed",i)
            assert np.array_equal(snapshot.features,features[i])
            outcomes = enumerate_all(snapshot,factory)
            with path.open("xb") as fd:
                np.savez_compressed(fd,sent=snapshot.sent,signature=signed["choice_digest"],**outcomes)
        with np.load(path,allow_pickle=False) as raw:
            assert raw["signature"].item()==signed["choice_digest"]
            all_data.append({k:raw[k] for k in raw.files if k!="signature"})
        if (i+1)%8==0:
            print("Replayed",i+1,"families",flush=True)
    stacked = {k:np.stack([v[k] for v in all_data]) for k in all_data[0]}
    report = score(stacked,chosen,when,later)
    path = out/"results.json"
    if path.exists():
        assert read(path)==report
        print("Aggregate verification passed")
    else:
        write_json(path,report)
        for key,item in report["methods"].items():
            print(key,item["normal_correct"],item["edit_correct"],item["normal_ms_mean"],
                  round(item["utility"],5),item["choices"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("lock","choose","score"))
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    out=BASE/"sealed"
    if args.phase=="lock":
        out.mkdir(exist_ok=False)
        models(BASE/"models")
        write_json(out/"lock.json",lock_record())
        print("Model and evaluator locked",sha(out/"lock.json"))
        return
    assert read(out/"lock.json")==lock_record()
    if args.phase=="choose":
        choose(out)
    else:
        finish(out)


if __name__=="__main__":
    main()
