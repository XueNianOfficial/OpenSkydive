"""Check compact M6 and T1 training records with the standard library. No learned weights required."""
from __future__ import annotations

from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2] / "research/revision_evidence"
PERMIT = {
    "hard-dev.json": "cf54541005a4dd6b9cfe03970f037ff9c5cbb5cadf29044f8edb0ed5874f6dd6",
    "hard-lock.json": "d516e327cecce8565a5e3cf3134c8d0f970763905ee60d16f75a679ed6d28450",
    "hard-trained.json": "dc877cfa7e634335bca5fc288877da0cfd40498a87b71a5517562fc19318f20c",
    "m5-check.json": "f755bcf5f26151af64a2744eff85036b2f6001218a7c716e7a32425036d740f0",
    "smooth-dev.json": "ec643b20abda468e1f02f6d04e6d59a3361c0c4ed9da608de1ac017223af5cdd",
    "smooth-lock.json": "0d0f9fb84d6f2b27e46e07f6cac713f4b1e2dce0ea1513ca855bed9d06edc31d",
    "smooth-trained.json": "7f2f70728209bdd2dd0717dc4c79a379996f8596bd15eb0b7c15e3007cf3180e",
}
CLOCK = {
    "dev.csv.gz": "d62b555be5fe4a6b1794947f3098f74ef3bb3f3225b0a2c03b8ba89c32ae6f63",
    "offset.json": "5576bc7a92f8312aa3d0b959a6c16ff668c03e2dcb0b8e7fdb8cf0f1e7920844",
    "protocol.json": "f3bafc02a478d746ed8948cc57adfa303a6e1b00fe7416b7f3e61e70053cf7cc",
    "summary.json": "8422b68e0f3ae879ca65340aa8cfb95a6a9201221e4ba2a43558dd024335a691",
    "train-lock.json": "0f856213cea0581b728c7ee0660bdce62f6b902505899a33069de0816dc2988e",
    "training.json": "cccbc87abcd986110f5e68e629d47528f2af7a8abca853e56f802d75c65f6420",
}


def check(value, field):
    if not value:
        raise ValueError("Training summary mismatch: " + field)


def evidence(folder, expected):
    report = {}
    for name, digest in expected.items():
        data = (folder / name).read_bytes()
        # Five T1 JSON files were first written with CRLF. Git checks them out
        # as LF. Recover the original bytes only for this exact audited set.
        if name.endswith(".json") and CLOCK.get(name) == digest and b"\r" not in data:
            data = data.replace(b"\n", b"\r\n")
        check(hashlib.sha256(data).hexdigest() == digest, name)
        if name.endswith(".json"):
            report[name] = json.loads(data)
    return report


def permit(folder):
    d = evidence(folder, PERMIT)
    old = d["m5-check.json"]
    early = [x for x in old["groups"] if not x["permit"] and x["up"]]
    check(old["n"] == 4608 and len(old["groups"]) == 12, "old cohort")
    check(all(not x["swap"] for x in early), "unswapped only")
    n = sum(x["up"] for x in early)
    veto = sum(x["seen"]["negative"] for x in early)
    shadow = sum(x["clean_shadow"]["negative"] for x in early)
    check((n,veto,shadow) == (old["early"],old["sent_negative"],old["shadow_negative"]), "M5 early")
    check(all(x["up"] == x["seen"]["negative"] + x["seen"]["nonnegative"] for x in early), "M5 split")
    soft = d["smooth-lock.json"]
    config = d["hard-lock.json"]
    check(soft["shared"] == config and soft["baseline"] == PERMIT["hard-lock.json"], "one training contrast")
    hit = {}
    support = {}
    for design in ("hard", "smooth"):
        dev = d[f"{design}-dev.json"]
        fit = d[f"{design}-trained.json"]
        check(fit["seeds"] == config["seeds"] and fit["lock"] == PERMIT[f"{design}-lock.json"], "fit")
        hit[design] = {}
        for arm in config["models"]:
            totals = defaultdict(int)
            for condition in ("plain", "decoy"):
                table = dev[arm][condition]
                check(table["n"] == 64, "per-condition n")
                check([x["seed"] for x in table["rows"]] == [*config["seeds"],"mean"], "seeds")
                for x in table["rows"]:
                    check(x["correct"] + x["false_open"] + x["false_veto"] == table["n"], "dev errors")
                    totals[str(x["seed"])] += x["correct"]
            hit[design][arm] = dict(totals)
    for seed, entry in d["smooth-trained.json"]["initial"].items():
        for arm, cases in entry.items():
            for case in cases.values():
                check(case["pairs"] == 192 and 0 <= case["equal_neither"] <= case["equal"] <= 192, "initial pairs")
            support[arm,seed] = sum(c["equal_neither"] for c in cases.values())
    check(len(support) == 9 and all((hit["hard"][a][s] == 64) == (v == 384)
                                   for (a,s),v in support.items()), "initial-vs-dev association")
    return dict(early=n, negative=veto, nonnegative=n-veto, clean_negative=shadow, development=hit,
                all_ties_outside_lamp=sum(v == 384 for v in support.values()))


def clock(folder):
    d = evidence(folder, CLOCK)
    fit, proto, offset = d["training.json"], d["protocol.json"], d["offset.json"]
    check(proto["train"] == d["train-lock.json"], "train setup")
    check(fit["lock"] == offset["train_lock"] == proto["train_sha256"] == CLOCK["train-lock.json"], "train lock")
    check(fit["rows"] == offset["rows"] == 1920 and fit["data"] == offset["training_input"], "training input")
    check(all(fit["models"][s]["sha256"] == w for s,w in proto["gate"].items()), "clock weights")
    check(d["summary.json"]["worker"]["prompt_sha256"] == proto["prompt_sha256"], "prompt")
    check(fit["dev"]["sha256"] == CLOCK["dev.csv.gz"], "development digest")
    with gzip.open(folder / "dev.csv.gz", "rt", encoding="ascii", newline="") as src:
        rows = [{k:int(v) for k,v in row.items()} for row in csv.DictReader(src)]
    check(len(rows) == fit["dev"]["total"] == 256, "development size")
    pairs = defaultdict(dict)
    for row in rows:
        query = row["receipt"]*50-1000
        for source, name in (("start","truth"), ("stamp","nearest")):
            a,b = row[source+"0"], row[source+"1"]
            check(int(abs(a-query)>abs(b-query)) == row[name], "target or direct nearest")
        pairs[row["scene"],row["history"],row["receipt"]][row["clock"]] = row
    check(len(pairs) == fit["dev"]["pairs"] == 128, "pairs")
    check(all(set(p) == {0,1} and p[0]["truth"] != p[1]["truth"] for p in pairs.values()), "switches")
    totals = {}
    for key, recorded in fit["dev"]["choices"].items():
        hits = sum(r["truth"] == r[key] for r in rows)
        changed = sum(p[0][key] != p[1][key] for p in pairs.values())
        double = sum(all(r["truth"] == r[key] for r in p.values()) for p in pairs.values())
        check(dict(hits=hits, double=double, changed=changed) == recorded, key)
        totals[key] = double
    return dict(training=fit["rows"], development=len(rows), pairs=len(pairs), double=totals,
                offset_ms=offset["offset_ms"], measured=d["summary.json"]["messages"])


def main():
    result = dict(permit=permit(ROOT/"permit_train"), clock=clock(ROOT/"clock_train"))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
