"""Independent, standard-library check for one archived T3 export. No model, action or timing replay."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path


BASE = Path("research/revision_evidence")
ARCHIVE = "d0c4b970cddf78a850a283fb73cc9091f9b1d3b9f7b93fcb24a16c134cee05b2"
SOURCE = "5934398efc9613979602356881f5eb0f9b26e76a35d7db9a4a299bb93405bb36"
FIELD = "same_as_true_outcome"


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encoded(value):
    return (json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()


def binary(v):
    if type(v) is int and v in (0,1):
        return v
    if type(v) is str and v in ("0","1"):
        return int(v)
    raise ValueError("Expected an exact binary outcome")


def differences(old,corrected):
    require(set(old)==set(corrected) and all(type(x) is int for x in (*old.values(),*corrected.values())),
            "Unexpected summary schema")
    require({k for k in old if old[k]!=corrected[k]}=={FIELD},"The auxiliary equality count is not the only change")


def match(records,role):
    items = {}
    for r in records:
        if r["role"]!=role or r["truth"]!="time":
            continue
        key = tuple(int(r[k]) for k in ("rank","history","clock","swap","receipt"))
        require(key not in items,"Duplicate timed branch")
        require(0<=key[0]<96 and key[1] in (1,2) and key[2] in (0,1) and key[3] in (0,1)
                and key[4] in (2,4),"Bad timed key")
        require(len(r["issued"])==16 and set(r["issued"])<=set("01234"),"Damaged action tape")
        items[key] = (binary(r["ok"]),r["issued"],int(r["available"]),binary(r["target"]))
    require(len(items)==768 and len({k[0] for k in items})==48,"Missing timed branches")
    return items


def load(path,role):
    with gzip.open(path,"rt",encoding="utf-8",newline="") as f:
        return match(csv.DictReader(f),role)


def recompute():
    record = BASE/"clock_action_erratum"
    out = BASE/"clock_action"
    past = BASE/"clock"
    require(sha(record/"archive.json")==ARCHIVE,"Wrong T3 archive")
    entry = json.loads((record/"archive.json").read_bytes())
    require(entry["source"]==SOURCE==sha(Path(__file__).with_name("clock_audit_action.py")),
            "Frozen T3 source changed")
    for name,value in entry["files"].items():
        path = record/name.replace(".json",".original.json") if name in ("selection.json","verified.json") else out/name
        require(sha(path)==value, f"Original file changed: {name}")
    original = json.loads((record/"verified.original.json").read_bytes())
    require(original["source"]==SOURCE and original["lock"]==entry["lock"] and
            original["split"]=="formal" and original["t1"]==sha(past/"verified.json"), "Wrong preregistered inputs")
    t1 = json.loads((past/"verified.json").read_bytes())
    require(sha(past/"branches.csv.gz")==t1["files"]["branches.csv.gz"],"Changed T1 records")
    measured, reference = load(out/"branches.csv.gz","onset"),load(past/"branches.csv.gz","ideal_admission")
    require(measured.keys()==reference.keys(),"Unpaired scenes")
    require(all(x[2:]==reference[k][2:] for k,x in measured.items()),"Reference target or admission changed")
    old = json.loads((record/"selection.original.json").read_bytes())
    same_tape = sum(x[1]==reference[k][1] for k,x in measured.items())
    same_result = sum(x[0]==reference[k][0] for k,x in measured.items())
    require(same_tape==old["same_as_true_tape"] and same_tape<=same_result,
            "Inconsistent command equality")
    mistaken = sum(x[0]==str(reference[k][0]) for k,x in measured.items())
    require(old[FIELD]==mistaken,"Mismatch does not follow the documented numeric/text bug")
    updated = dict(old,**{FIELD:same_result})
    differences(old,updated)
    files = dict(original["files"])
    files["selection.json"] = hashlib.sha256(encoded(updated)).hexdigest()
    cert = dict(original,files=files,erratum=dict(archive=ARCHIVE,field=FIELD,comparisons=len(measured)))
    return {out/"selection.json":encoded(updated),out/"verified.json":encoded(cert)},entry,updated


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply-original-export",action="store_true",
                        help="One-time repair. Refuses any files except the exact original 12307ff export.")
    opts=parser.parse_args()
    outputs,archive,stats = recompute()
    if opts.apply_original_export:
        require(all(sha(path)==archive["files"][path.name] for path in outputs),
                "Only the already archived, uncorrected original export can be repaired")
        for path,blob in outputs.items():
            path.write_bytes(blob)
    require(all(path.read_bytes()==expected for path,expected in outputs.items()),"Corrected export differs")
    print("Compared 768 T3 branches with T1 ideal admission, equal outcome count:",stats[FIELD])


if __name__=="__main__":
    main()
