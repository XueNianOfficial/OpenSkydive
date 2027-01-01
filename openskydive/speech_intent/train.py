"""Fit independent final and multi-layer vetoes. No language-model weights are updated."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
from time import perf_counter

import torch

from ..revision_memory.time_worker import LABELS
from .probe import (BATCH, EPOCHS, HEADS, SEEDS, VERSION, Probes, choose, scores,
                    threshold, train_head, veto)
from .train_data import OUT, check_policies, fixed_hash, load_corpus
from .train_store import (atomic_write, lock, read_json, source_ids, tensors, write_json)


def summarize(rows, decisions):
    counts = dict(total=len(rows), explicit=0, hit=0, rejected_clear=0, wrong_clear=0,
                  ambiguous=0, refused=0, false_selection=0, pairs=0, pair_hit=0)
    grouped = defaultdict(list)
    for row, action in zip(rows, decisions, strict=True):
        if action not in LABELS:
            raise ValueError("Missing candidate output")
        if row.label == "unsure":
            counts["ambiguous"] += 1
            counts["refused" if action == row.label else "false_selection"] += 1
        else:
            counts["explicit"] += 1
            result = "hit" if action == row.label else ("rejected_clear" if action == "unsure" else "wrong_clear")
            counts[result] += 1
        if row.pair:
            grouped[row.pair].append(action == row.label)
    if not all(len(v) == 2 for v in grouped.values()):
        raise ValueError("Incomplete diagnostic pair")
    counts["pairs"] = len(grouped)
    counts["pair_hit"] = sum(all(v) for v in grouped.values())
    return counts


def classify(rows, logits, features, states):
    raw = [LABELS[i] for i in logits.argmax(-1)]
    decisions = {"raw": raw, "conf90": [choose(line, dict.fromkeys(HEADS, 1.), dict.fromkeys(HEADS, 0.))[0]["conf90"]
                                        for line in logits.tolist()]}
    for seed in SEEDS:
        for name in HEADS:
            state = states[seed][name]
            key = f"{name}_{seed}"
            values = scores(state, features).tolist()
            decisions[key] = [veto(action, p, state["threshold"])
                              for action, p in zip(raw, values, strict=True)]
    result = {}
    for key, actions in decisions.items():
        summary = summarize(rows, actions)
        if key.startswith(HEADS):
            base = decisions[f"{key.split('_')[0]}_{SEEDS[0]}"]
            summary["changed_vs_primary"] = sum(a != b for a, b in zip(actions, base, strict=True))
            summary["lost_correct_explicit"] = sum(
                row.label != "unsure" and a == row.label and a != b
                for row, a, b in zip(rows, raw, actions, strict=True))
        result[key] = summary
    return result


def fit(rows, train_x, cal_rows, cal_x, cal_logits, out, run):
    y = torch.tensor([row.label != "unsure" for row in rows], dtype=torch.float32)
    targets = torch.tensor([LABELS.index(row.label) for row in cal_rows])
    clear_correct = (targets != LABELS.index("unsure")) & (targets == cal_logits.argmax(-1))
    states = {seed: {} for seed in SEEDS}
    records = {}
    for seed in SEEDS:
        for head in HEADS:
            started = perf_counter()
            path = out / f"{seed}_{head}.pt"
            index = path.with_suffix(".json")
            if not path.exists():
                if index.exists():
                    raise RuntimeError("Completed head missing weights")
                state = train_head(train_x, y, head, seed)
                values = scores(state, cal_x)
                state["threshold"] = threshold(values, clear_correct)
                state["run"] = run
                state["fit_seconds"] = perf_counter()-started
                atomic_write(path, lambda p: torch.save(state, p))
            sha = fixed_hash(path)
            if index.exists() and read_json(index)["sha256"] != sha:
                raise ValueError("Probe checksum mismatch")
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["seed"] != seed or state["head"] != head or state["run"] != run:
                raise ValueError("Probe run metadata mismatch")
            values = scores(state, cal_x)
            cutoff = threshold(values, clear_correct)
            if state["threshold"] != cutoff:
                raise ValueError("A calibration setting changed on resume")
            lost = int(((values.double() < cutoff) & clear_correct).sum())
            record = dict(sha256=sha, seed=seed, head=head, threshold=cutoff, losses=state["losses"],
                          fit_seconds=state["fit_seconds"], calibration_clear_raw_correct=int(clear_correct.sum()),
                          calibration_correct_lost=lost, parameters=state["weight"].numel()+1)
            if not index.exists():
                write_json(index, record)
            if read_json(index) != record:
                raise ValueError("Inconsistent calibration metadata")
            records[f"{head}_{seed}"] = record
            states[seed][head] = state
            print(f"{seed} {head} threshold={cutoff:.3f} "
                  f"lost={lost}/{int(clear_correct.sum())} fit={state['fit_seconds']:.2f}s", flush=True)
    return states, records


def run(corpus, features, out):
    check_policies()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if (out / "summary.json").exists():
        raise FileExistsError("Readout fitting complete")
    frozen = read_json(features / "lock.json")["preparation"]
    if frozen["corpus_sha256"] != fixed_hash(corpus / "manifest.json") or frozen["sources"] != source_ids():
        raise ValueError("Original feature extraction inputs have changed")
    training_files = {n: hashlib.sha256(Path(__file__).with_name(n).read_text(encoding="utf8").encode()).hexdigest()
                      for n in ("probe.py", "train.py")}
    key = lock(out, dict(version=VERSION, seeds=list(SEEDS), heads=list(HEADS), batch=BATCH, epochs=EPOCHS,
                         corpus_sha256=fixed_hash(corpus / "manifest.json"), torch=str(torch.__version__),
                         features_sha256=fixed_hash(features / "complete.json"), training_files=training_files))
    train = load_corpus(corpus, "train")
    cal = load_corpus(corpus, "cal")
    train_x, _ = tensors(features, "train", train)
    cal_x, cal_logits = tensors(features, "cal", cal)
    states, records = fit(train, train_x, cal, cal_x, cal_logits, out, key)
    del train_x
    weights = out / "probes.pt"
    if not weights.exists():
        atomic_write(weights, lambda p: torch.save(dict(version=VERSION, states=states), p))
    checksum = fixed_hash(weights)
    probes = Probes.from_path(weights, checksum)
    for seed, heads in states.items():
        for name, original in heads.items():
            recovered = probes.states[seed][name]
            for field, value in original.items():
                differs = (not torch.equal(value, recovered[field])) if torch.is_tensor(value) else value != recovered[field]
                if differs:
                    raise ValueError("Inconsistent consolidated checkpoint")
    summary = dict(version=VERSION, run=key, records=records, weights_sha256=checksum)
    # No development inputs are loaded until after all thresholds are locked.
    summary["cal"] = classify(cal, cal_logits, cal_x, states)
    dev = load_corpus(corpus, "dev")
    dev_x, dev_logits = tensors(features, "dev", dev)
    summary["dev"] = classify(dev, dev_logits, dev_x, states)
    write_json(out / "summary.json", summary)
    print(f"Frozen readout {checksum}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=OUT / "corpus")
    parser.add_argument("--features", type=Path, default=OUT / "features")
    parser.add_argument("--out", type=Path, default=OUT / "trained")
    a = parser.parse_args()
    run(a.corpus, a.features, a.out)
