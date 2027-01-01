"""Publish and verify Tempo's paired counts. Default verification needs only NumPy.

  python -m tools.tempo_evidence
  python -m tools.tempo_evidence --ledger PATH_TO_ACCEPTED_REPLAY
  python -m tools.tempo_evidence --export JUDGE_ROOT --evidence NEW_FOLDER

No Qwen, checkpoints, network access or individual GPU logs enter the public check.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TAGS = ("A", "A95137", "A95141", "B")
LABELS = ("first", "second", "hold", "cancel", "time", "unsure")
ARMS = ("raw", "confidence", "lexical", "learned", "agree", "reject")
BASIS = ("success", "strict", "wrong", "wrong_cancel", "terminal", "new_up", "new_esc",
         "new_actions", "presigned", "precompleted", "new_moves", "extras", "overdue",
         "cancel", "up", "held", "possible", "instant", "delay_limited", "understood")
RAW = (*BASIS, "time_cost", "both_clocks")
NCOUNTS = dict(A=404352, A95137=89856, A95141=89856, B=165888)
WEIGHTS = {"aligned": (1, 3, 5), "independent": (3, 3, 3), "reversed": (5, 3, 1)}
OUT = ROOT/"research/tempo_evidence/results"


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _load(path):
    return json.loads(path.read_text(encoding="utf8"))


def _save(path, data):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, indent=2, ensure_ascii=False)
        f.write("\n")


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _pack(path, data):
    with path.open("xb") as f:
        f.write(gzip.compress(data, compresslevel=9, mtime=0))


def _rows(ledger):
    """Keep integer counts under every combination that receives a different weight."""
    from openskydive.tempo.score_summary import matrix
    manifest = _load(ledger/"sealed.json")
    _require(manifest["paired_foreground"] == 4608 and manifest["scenes"] == 144, "Missing live checks")
    for tag in TAGS:
        ref = manifest["files"][tag]
        path = ledger/f"{tag}.csv.gz"
        _require(ref["n"] == NCOUNTS[tag] and ref["sha256"] == _sha(path), "Changed branch ledger")
        methods, truths = matrix(path, tag, 144)
        for method, fields in methods.items():
            for kind in (("ordinary", "revision") if tag != "B" else ("revision",)):
                sl = slice(0, 1) if kind == "ordinary" else slice(int(tag != "B"), None)
                data = {f: fields[f][:, sl] for f in BASIS}
                s = data["success"]
                data["time_cost"] = (np.where(s, fields["effect"][:, sl], 16)
                                      if kind == "ordinary" else np.zeros_like(s))
                totals = [v.sum(axis=(1, 3, 4)) for v in data.values()]
                totals.append(s.all(axis=4).sum(axis=(1, 3)))
                counts = np.stack(totals, axis=-1)
                for i, b, swap in np.ndindex(144, 3, 2):
                    yield (tag, method, kind, i, truths[i], b, swap, s.shape[1]*4, *counts[i,b,swap])


def _csv(ledger):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(("experiment", "method", "trial", "rank", "assigned", "history", "swap", "n", *RAW))
    writer.writerows(_rows(ledger))
    return buf.getvalue().encode()


def export(judge, output):
    recovered, source = judge/"recovery01", judge/"sealed01"
    accepted = recovered/"accepted01"
    output.mkdir(parents=True, exist_ok=False)
    for key in ("items", "labels", "scene", "separation"):
        shutil.copyfile(source/f"{key}.json", output/f"{key}.json")
    for key in ("inventory", "recovered"):
        shutil.copyfile(recovered/f"{key}.json", output/f"{key}.json")
    for name in ("semantic.json", "calls.csv"):
        shutil.copyfile(accepted/"language"/name, output/name)
    _pack(output/"foreground.csv.gz", (accepted/"language/foreground.csv").read_bytes())
    _pack(output/"groups.csv.gz", _csv(accepted/"replay"))
    for name in ("decisions.json", *(f"{tag}-summary.json" for tag in TAGS)):
        shutil.copyfile(accepted/"summary"/name, output/name)
    for tag in TAGS:
        name = f"{tag}-counts.csv"
        _pack(output/(name+".gz"), (accepted/"summary"/name).read_bytes())
    # Public timing and language records omit per-tick RGB features and duplicate commands.
    calls = []
    for rank in range(144):
        data = (source/"live"/f"{rank:03}.json.gz").read_bytes()
        row = json.loads(gzip.decompress(data))
        row.pop("episodes")
        row["steps"] = [v["stamps"] for v in row["steps"]]
        calls.append(json.dumps(row, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
    _pack(output/"responses.jsonl.gz", ("\n".join(calls)+"\n").encode())
    _save(output/"manifest.json", dict(schema="tempo.counts.v1", branch_counts=NCOUNTS,
                                      files={p.name: _sha(p) for p in sorted(output.iterdir())}))


def _check_language(folder):
    with (folder/"calls.csv").open(encoding="utf8", newline="") as f:
        calls = list(csv.DictReader(f))
    with gzip.open(folder/"responses.jsonl.gz", "rt", encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    items = _load(folder/"items.json")
    labels = _load(folder/"labels.json")
    _require(len(calls) == len(rows) == len(items) == len(labels) == 144, "Unexpected language count")
    _require(Counter(v["truth"] for v in labels) == dict(zip(LABELS, (16, 16, 16, 16, 32, 48))),
             "Changed class counts")
    spans, overrun = [], 0
    for rank, (c, r, item, key) in enumerate(zip(calls, rows, items, labels, strict=True)):
        a = r["answer"]
        _require(c["id"] == r["id"] == item["id"] == key["id"] and r["rank"] == rank == int(c["rank"])
                 and c["truth"] == key["truth"] and c["text"] == item["text"]
                 and a["serial"] == rank+4 and r["receipt"] == item["receipt"]
                 and r["band"] == item["band"], "Changed language assignment")
        logits = [float(c[f"logit_{k}"]) for k in LABELS]
        _require(logits == a["logits"] and LABELS[np.argmax(logits)] == c["raw"] == a["prediction"]
                 and r["decisions"] == {arm: c[arm] for arm in ARMS}
                 and all(c[arm] in ("unsure", c["raw"]) for arm in ARMS), "Invalid recorded language")
        t = r["receipt"]+r["delay"]
        _require(r["edges_ns"][t-1] < r["ready_ns"] <= r["edges_ns"][t], "Adoption time changed")
        for j, stamps in enumerate(r["steps"]):
            spans.append(stamps[-1] - r["edges_ns"][j])
            overrun += int(stamps[-1] > r["start_ns"] + (j+1)*50_000_000)
    semantic = _load(folder/"semantic.json")
    for arm in (*ARMS, "small"):
        _require(semantic[arm]["correct"] == sum(c[arm] == c["truth"] for c in calls)
                 and semantic[arm]["unclear_accepted"] == sum(
                     c[arm] != "unsure" and c["truth"] == "unsure" for c in calls), "Bad semantic counts")
    times = _load(folder/"recovered.json")
    for key, v in (("slot_ms", spans), ("host_ms", [r["answer"]["host_ready_ns"] for r in rows]),
                   ("guard_ready_ms", [r["ready_ns"] for r in rows]),
                   ("admitted_ms", [r["edges_ns"][r["receipt"]+r["delay"]] for r in rows])):
        np.testing.assert_allclose(times[key], np.percentile(v, (50,95,100))/1e6, rtol=0, atol=1e-9)
    _require(times["slots"] == len(spans) == 2304 and times["overruns"] == overrun, "Bad timing counts")
    with gzip.open(folder/"foreground.csv.gz", "rt", encoding="utf8", newline="") as f:
        visible = set()
        for v in csv.DictReader(f):
            i = int(v["rank"])
            c = calls[i]
            _require(v["receipt"] == c["receipt"] and v["ready"] == c["adopted"]
                     and v["answer"] == (c[v["arm"]] if c["adopted"] != "-1" else "none"),
                     "Changed foreground label")
            k = (i, v["policy"], v["arm"], v["h"], v["c"], v["swap"])
            _require(k not in visible, "Duplicate foreground key")
            visible.add(k)
        _require(len(visible) == 4608, "Incomplete foreground")
    return [v["truth"] for v in labels]


def _tables(folder, truths):
    result, totals = {}, Counter()
    with gzip.open(folder/"groups.csv.gz", "rt", encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            tag, name, kind = row["experiment"], row["method"], row["trial"]
            i, b, sw, n = (int(row[k]) for k in ("rank", "history", "swap", "n"))
            _require(0 <= i < 144 and b in range(3) and sw in range(2) and truths[i] == row["assigned"],
                     "Invalid grouped index")
            _require(kind in ("revision", "ordinary") and n == (16 if tag == "B" else
                     48 if kind == "revision" else 4), "Wrong denominator")
            key = (tag, name, kind)
            if key not in result:
                result[key] = np.full((144, 3, 2, len(RAW)+1), -1, dtype=np.int64)
            values = result[key]
            _require(values[i,b,sw,0] == -1, "Duplicate grouped observation")
            values[i,b,sw] = [n, *(int(row[k]) for k in RAW)]
            totals[tag] += n
    _require(totals == NCOUNTS, "Missing or extra branch family")
    for (tag, name, kind), v in result.items():
        _require(v.min() >= 0 and np.all(v[..., -2] <= 16*v[..., 0])
                 and np.all(v[..., 2] <= v[..., 1]) and np.all(v[..., -1]*2 <= v[..., 1]),
                 "Incomplete or inconsistent counts")
    return result


def _metrics(table, tag, name, regime):
    counts = table[tag, name, "revision"]
    k = {f: i+1 for i, f in enumerate(RAW)}
    def mean(data, field):
        # Integer masses 1:5, 3:3, 5:1. Apply them *before* averaging scenes.
        w = np.array(WEIGHTS[regime])
        mass = np.stack([6-w, w], axis=-1)
        return ((data[..., k[field]]*mass).sum(axis=(1,2)) /
                (data[..., 0]*mass).sum(axis=(1,2)))
    m = {f: mean(counts, f) for f in ("strict", "wrong", "wrong_cancel", "terminal", "new_actions")}
    m.update(R=mean(counts, "success"), new_terminal=mean(counts, "new_up")+mean(counts, "new_esc"))
    if tag != "B":
        normal = table[tag, name, "ordinary"]
        m.update(S=mean(normal, "success"), D=mean(normal, "time_cost"))
        m["U"] = (m["S"]-m["D"]/16+m["R"])/2
    return m


def _pair(record, x, y, seed=31122026):
    delta = x-y
    n = len(delta)
    draws = np.random.default_rng(seed).integers(n, size=(10000,n))
    lo, hi = np.quantile(delta[draws].mean(axis=1), (.025, .975))
    _require(record["n"] == n and record["positive"] == int((delta > 1e-12).sum())
             and record["negative"] == int((delta < -1e-12).sum()), "Paired sample changed")
    np.testing.assert_allclose([record[k] for k in ("difference", "low", "high")],
                               [delta.mean(), lo, hi], atol=1e-12, rtol=0)


def verify(folder, ledger=None):
    manifest = _load(folder/"manifest.json")
    _require(manifest["schema"] == "tempo.counts.v1" and manifest["files"] ==
             {p.name: _sha(p) for p in folder.iterdir() if p.name != "manifest.json"},
             "Public contents changed")
    if ledger:
        _require(_csv(ledger) == gzip.decompress((folder/"groups.csv.gz").read_bytes()),
                 "Local branch records do not reproduce public groups")
    truths = _check_language(folder)
    table = _tables(folder, truths)
    clear = np.asarray(truths) != "unsure"
    decisions = _load(folder/"decisions.json")
    for tag in TAGS:
        report = _load(folder/f"{tag}-summary.json")
        _require(decisions[tag] == report["aligned"]["comparison"], "Decision inconsistent")
        for regime in WEIGHTS:
            scores = report[regime]["methods"]
            comparison = report[regime]["comparison"]
            methods = {m: _metrics(table, tag, m, regime) for m in scores}
            for name, m in methods.items():
                aggregate = {k: float(v.mean()) for k, v in m.items()}
                aggregate.update(R_clear=m["R"][clear].mean(), strict_clear=m["strict"][clear].mean(),
                                 terminal_unsure=m["terminal"][~clear].mean(),
                                 new_terminal_unsure=m["new_terminal"][~clear].mean())
                _require(aggregate.keys() == scores[name].keys() and all(
                    math.isclose(v, scores[name][k], rel_tol=0, abs_tol=1e-12)
                    for k, v in aggregate.items()), "Weighted rates disagree")
            if tag == "B":
                a, b = methods["learned/agree"], methods["learned/raw"]
                for k, f, mask in (("terminal_unsure", "terminal", ~clear),
                                   ("new_terminal_unsure", "new_terminal", ~clear),
                                   ("strict_clear", "strict", clear)):
                    _pair(comparison[k], a[f][mask], b[f][mask])
                eligible = comparison["terminal_unsure"]["high"] < 0 and comparison["strict_clear"]["difference"] >= -.02
                _require(eligible == comparison["candidate"], "Changed language decision")
                continue
            a = methods["learned/oracle"]
            for name, b in methods.items():
                if name == "learned/oracle":
                    continue
                for field in ("S", "U", "D"):
                    _pair(comparison[name][field], a[field], b[field])
                _pair(comparison[name]["R_clear"], a["R"][clear], b["R"][clear])
            _require(comparison["history_better"] == (comparison["no_history/oracle"]["U"]["low"] > 0),
                     "Changed history comparison")
            if tag == "A":
                eligible = all(comparison[other]["U"]["low"] > 0 and
                               comparison[other]["S"]["difference"] >= 0 and
                               comparison[other]["R_clear"]["difference"] >= 0
                               for other in ("p3/oracle", "table/oracle"))
                _require(eligible == comparison["candidate"], "Changed motor decision")
    print(f"Verified {sum(NCOUNTS.values()):,} grouped branches, 144 calls, 4,608 foreground records, "
          f"three regimes. A candidate={decisions['A']['candidate']}, B candidate={decisions['B']['candidate']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=OUT)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--ledger", type=Path)
    args = parser.parse_args()
    if args.export:
        export(args.export, args.evidence)
    verify(args.evidence, args.ledger)


if __name__ == "__main__":
    main()
