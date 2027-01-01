"""Actual conditional execution on the original 60-row synthetic development subset."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from ..revision_memory.language_run import WARMUP
from ..speech_intent.backbone import encode
from ..speech_intent.cache import PREFIX_WIDTH
from ..speech_intent.probe_runtime import Service, services
from ..speech_intent.train_data import OUT as PROBE, development_ids, fixed_hash, load_corpus
from ..speech_intent.train_store import read_json, write_json
from .heads import DEPTHS, OUT, PROTOCOL, VERSION, registration
from .segments import Segmented, timed


ARMS = ("full", "forced", "early")


def load_heads(directory, probe):
    registration()
    summary = read_json(directory / "summary.json")
    path = directory / "heads.pt"
    if (fixed_hash(path) != summary["weights_sha256"] or summary["protocol"] != PROTOCOL
            or summary["baseline_sha256"] != fixed_hash(probe / "trained" / "probes.pt")
            or summary["corpus_sha256"] != fixed_hash(probe / "corpus" / "manifest.json")
            or summary["features_sha256"] != fixed_hash(probe / "features" / "complete.json")):
        raise ValueError("Conditional execution registration or feature mismatch")
    info = torch.load(path, map_location="cpu", weights_only=True)
    limits = {int(key): val for key, val in summary["thresholds"]["strict"].items()}
    if info["version"] != VERSION or info["limits"] != limits:
        raise ValueError("Only zero-budget strict limits are allowed in GPU execution")
    for depth in DEPTHS:
        model = info["models"][depth]
        if model["depth"] != depth or model["weight"].shape != (5120,) or model["head"] != "final":
            raise ValueError("Invalid early readout")
    return info, summary


def trial(text, full, segmented, order):
    outputs = {}
    offset = order % len(ARMS)
    for arm in ARMS[offset:] + ARMS[:offset]:
        actor = full if arm == "full" else segmented
        outputs[arm] = timed(actor, text, allow_exit=arm == "early")
    return outputs


def timing(rows):
    ms = np.asarray([r["elapsed_ns"] for r in rows], dtype=np.float64)*1e-6
    return dict(n=len(rows), mean_ms=float(ms.mean()), p50_ms=float(np.percentile(ms, 50)),
                p95_ms=float(np.percentile(ms, 95)), max_ms=float(ms.max()),
                depth=dict(Counter(x["depth"] for x in rows)),
                fallbacks=dict(Counter(x["answer"]["fallback"] for x in rows if x["answer"]["fallback"])),
                mean_layers=float(np.mean([x["depth"] for x in rows])))


def compare(rows, arm):
    data = [(x["full"], x[arm], x["explicit"]) for x in rows]
    completed = [(a["answer"], b["answer"]) for a, b, _ in data if b["depth"] == 32]
    return dict(
        paired=len(rows), complete=len(completed),
        raw_changed_if_complete=sum(a["raw"] != b["raw"] for a, b in completed),
        token_changed_if_complete=sum(a["raw_token_id"] != b["raw_token_id"] for a, b in completed),
        confidence_changed_if_complete=sum(a["conf90"] != b["conf90"] for a, b in completed),
        max_logit_difference=max((abs(x-y) for a, b in completed
                                  for x, y in zip(a["logits"], b["logits"], strict=True)), default=None),
        gate_changed=sum(a["answer"]["gates"]["multi"] != b["answer"]["gates"]["multi"] for a, b, _ in data),
        authorization_changed=sum(a["answer"]["authorized"]["multi"] != b["answer"]["authorized"]["multi"]
                                  for a, b, _ in data),
        action_changed=sum(a["decision"] != b["decision"] for a, b, _ in data),
        early_correct=sum(not explicit and b["reason"] == "early_unsure" for a, b, explicit in data),
        early_false=sum(explicit and b["reason"] == "early_unsure" for a, b, explicit in data),
        new_clear_rejection=sum(explicit and a["decision"] != "unsure" and b["decision"] == "unsure"
                                for a, b, explicit in data),
        seconds_saved=sum(a["elapsed_ns"]-b["elapsed_ns"] for a, b, _ in data)/1e9)


def decision_key(output):
    row = output["answer"]
    return output["depth"], output["readout_scores"], row["raw_token_id"], row["logits"], row["scores"], row["multi"]


def revisions(full, segmented, examples):
    short, long = min(examples, key=len), max(examples, key=len)
    half = long[:max(1, len(long)//2)]
    seq = [short, long, short, half, long, long]
    records = []
    for index, text in enumerate(seq):
        if index == len(seq)-1:
            full.reset()
            segmented.reset()
        records.append(trial(text, full, segmented, index))
    return {arm: dict(
        short_equal=decision_key(records[0][arm]) == decision_key(records[2][arm]),
        long_equal=decision_key(records[1][arm]) == decision_key(records[4][arm]),
        reset_equal=decision_key(records[1][arm]) == decision_key(records[5][arm]),
        depths=[r[arm]["depth"] for r in records]) for arm in ARMS}


def run(home, probe, directory, out):
    if out.exists():
        raise FileExistsError("Use a new exit benchmark path")
    heads, replay = load_heads(directory, probe)
    data = load_corpus(probe / "corpus", "dev")
    selected = development_ids(data)
    full = services(home, ("prefix",), directory=probe)["prefix"]
    full.guard()
    before_segments = full.net.stats()
    with torch.inference_mode():
        start = perf_counter_ns()
        prefix = encode(full.net.proc, WARMUP[0]).ids[:PREFIX_WIDTH]
        runner = Segmented(full.net, prefix, heads["models"], heads["limits"])
        torch.cuda.synchronize()
        ready = perf_counter_ns()
        runner.capture()
        captured = perf_counter_ns()
        segmented = Service(full.net, full.probes, "prefix", runner, {})
        warm = [trial(text, full, segmented, i) for i, text in enumerate(WARMUP)]
        setup = dict(build_ns=ready-start, capture_ns=captured-ready,
                     warmup_ns={arm: [r[arm]["elapsed_ns"] for r in warm] for arm in ARMS})
        records = []
        for i, idx in enumerate(selected):
            if i % 12 == 0:
                full.guard()
            row = data[idx]
            r = trial(row.text, full, segmented, i)
            records.append(dict(index=idx, explicit=row.label != "unsure", **r))
        stable = revisions(full, segmented, [data[i].text for i in selected])
        timing_report = {arm: timing([r[arm] for r in records]) for arm in ARMS}
        diff = {arm: compare(records, arm) for arm in ("forced", "early")}
        eligible = (
            timing_report["early"]["mean_ms"] < timing_report["full"]["mean_ms"]
            and diff["forced"]["gate_changed"] == diff["forced"]["action_changed"] == 0
            and diff["early"]["new_clear_rejection"] == 0
            and replay["dev"]["strict"]["new_clear_rejections"] == 0
            and all(v["short_equal"] and v["long_equal"] and v["reset_equal"] for v in stable.values())
            and all(r[arm]["depth"] > 0 for r in records for arm in ARMS)
        )
        report = dict(
            version=VERSION, protocol=PROTOCOL, checkpoint_sha256=replay["weights_sha256"],
            baseline_sha256=replay["baseline_sha256"], thresholds=heads["limits"],
            full_setup=full.info, segments_setup=setup, before_segments=before_segments,
            engine=full.net.stats(), timing=timing_report, comparisons=diff, revisions=stable,
            candidate_for_independent_test=eligible, records=records)
        write_json(out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--probe", type=Path, default=PROBE)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.model, args.probe, args.directory, args.out)
