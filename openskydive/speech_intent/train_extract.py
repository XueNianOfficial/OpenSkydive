"""Separate mechanical preflight and resumable, single-device feature extraction."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from ..revision_memory.language_run import CONTEXT
from ..revision_memory.language_worker import _gpu_ok
from ..revision_memory.time_worker import TemporalQwen
from ..tempo.intent_data import SPLITS
from .backbone import SHAPE, eager, encode
from .graph import prepare
from .train_data import OUT, check_policies, fixed_hash, load_corpus
from .train_store import (lock, pack, preparation, ranges, read_json, save, shard,
                          verify, write_json)


def run_one(net, runner, text):
    prompt = encode(net.proc, text)
    if runner is None:
        return eager(net, [prompt])[0], len(prompt.ids), "native"
    obs, reason = runner.run(prompt)
    return obs, len(prompt.ids), reason or ("prefix" if runner.prefix else "graph")


def equal(a, b):
    return a.raw_id == b.raw_id and a.logits == b.logits and torch.equal(a.features, b.features)


def sample(net, texts, runner):
    durations = []
    result = []
    for text in texts:
        start = perf_counter_ns()
        obs, length, route = run_one(net, runner, text)
        elapsed = perf_counter_ns()-start
        if tuple(obs.features.shape) != SHAPE or obs.features.dtype != torch.bfloat16:
            raise ValueError("Wrong layer readout geometry or dtype")
        result.append((obs, length, route))
        durations.append(elapsed)
    return result, durations


def stats(ns):
    stable = ns[1:]
    return dict(first_ms=ns[0]/1e6, p50_ms=float(np.percentile(stable, 50))/1e6,
                p95_ms=float(np.percentile(stable, 95))/1e6, max_ms=max(stable)/1e6,
                rows_per_s=1e9*len(stable)/sum(stable),
                estimate_36200_seconds=36200*sum(stable)/len(stable)/1e9)


def compare(a, b):
    x, y = a[0], b[0]
    return dict(reference=list(x.logits), path=list(y.logits),
                raw=[x.raw_id, y.raw_id], choice=[x.prediction, y.prediction],
                max_abs_feature=float((x.features.float()-y.features.float()).abs().max()),
                max_abs_logit=max(abs(l-r) for l, r in zip(x.logits, y.logits, strict=True)),
                length=a[1], route=b[2])


def probe_engine(net, texts):
    """Use only training rows. Scores cannot determine which execution path is selected."""
    reference, ns = sample(net, texts, None)
    original = net(CONTEXT, texts[0])
    if (original["raw_token_id"] != reference[0][0].raw_id or
            original["logits"] != list(reference[0][0].logits)):
        raise RuntimeError("Hooks did not reproduce the original T1 answer")
    result = {"native": dict(status="ok", time=stats(ns), first_identical_to_t1=True)}
    runners = {}
    for kind in ("graph", "prefix"):
        _gpu_ok()
        try:
            runner, info = prepare(net, kind, encode(net.proc, texts[0]))
            attempts, ns = sample(net, texts, runner)
            runner.reset()
            repeat, _, _ = run_one(net, runner, texts[0])
            stable = equal(attempts[0][0], repeat)
            result[kind] = dict(status="ok" if stable else "unstable_repeat", setup=info,
                                repeat_exact=stable, time=stats(ns),
                                differences=[compare(a, b) for a, b in zip(reference, attempts, strict=True)])
            if stable:
                runners[kind] = runner
        except (RuntimeError, ArithmeticError, ValueError) as err:
            # A failing CUDA context must surface on the next synchronization.
            result[kind] = dict(status="unavailable", failure=type(err).__name__, message=str(err)[:600])
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    selected = next((k for k in ("prefix", "graph") if k in runners), None)
    if selected is None:
        try:
            batch = eager(net, [encode(net.proc, t) for t in texts[:4]])
            result["batch"] = dict(status="ok",
                                   differences=[compare(a, (b, a[1], "batch"))
                                                for a, b in zip(reference[:4], batch, strict=True)])
            selected = "batch"
        except (RuntimeError, ArithmeticError, ValueError) as err:
            result["batch"] = dict(status="unavailable", failure=type(err).__name__, message=str(err)[:600])
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            selected = "native"
    return dict(selected=selected, routes=result)


def establish(net, kind, text):
    if kind in ("batch", "native"):
        return None
    runner, _ = prepare(net, kind, encode(net.proc, text))
    a, _, _ = run_one(net, runner, text)
    run_one(net, runner, "暂时按住。")
    b, _, _ = run_one(net, runner, text)
    if not equal(a, b):
        raise RuntimeError("State changed after an unrelated request")
    return runner


def collect(net, runner, kind, rows):
    if kind != "batch":
        return [run_one(net, runner, r.text) for r in rows]
    records = []
    for i in range(0, len(rows), 4):
        prompts = [encode(net.proc, r.text) for r in rows[i:i+4]]
        obs = eager(net, prompts)
        records.extend((o, len(p.ids), "batch") for o, p in zip(obs, prompts, strict=True))
    return records


def extract(net, corpus, folder, check, run_hash):
    if (folder / "complete.json").exists():
        raise FileExistsError("Completed feature extraction cannot be overwritten")
    kind = check["selected"]
    runner = establish(net, kind, load_corpus(corpus, "train")[0].text)
    manifest = dict(run=run_hash, route=kind, splits={})
    for split in SPLITS:
        rows = load_corpus(corpus, split)
        entries = manifest["splits"][split] = []
        cumulative = Counter()
        for start, end in ranges(len(rows)):
            _gpu_ok()
            path = shard(folder, split, start)
            reused = path.exists()
            if reused:
                _, entry = verify(path, rows, start, end, run_hash, recovering=True)
            else:
                if path.with_suffix(".json").exists():
                    raise RuntimeError("Missing shard with an existing checksum")
                begin = perf_counter_ns()
                measured = collect(net, runner, kind, rows[start:end])
                block = pack(measured, rows, start, end, run_hash)
                block["elapsed_ns"] = perf_counter_ns()-begin
                entry = save(path, block, rows, start, end, run_hash)
            entries.append(entry)
            cumulative.update(entry["routes"])
            rate = (end-start)*1e9/entry["elapsed_ns"]
            print(f"{split} {end}/{len(rows)}, {rate:.1f}/s, reused={reused}, "
                  f"peak reserved={torch.cuda.max_memory_reserved()/(1<<30):.2f} GiB", flush=True)
        if sum(cumulative.values()) != len(rows):
            raise RuntimeError("Incomplete extraction")
    manifest["engine"] = net.stats()
    write_json(folder / "complete.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "extract"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=OUT / "corpus")
    parser.add_argument("--check", type=Path, default=OUT / "preflight.json")
    parser.add_argument("--features", type=Path, default=OUT / "features")
    args = parser.parse_args()
    check_policies()
    info = preparation(args.model, args.corpus)
    train = load_corpus(args.corpus, "train")
    if args.stage == "preflight" and args.check.exists():
        raise FileExistsError("Use a fresh preflight file")
    if args.stage == "extract":
        check = read_json(args.check)
        if info != check["preparation"]:
            raise ValueError("Preparation changed since preflight")
        if (args.features / "complete.json").exists():
            raise FileExistsError("Feature set complete")
    started = perf_counter_ns()
    net = TemporalQwen(str(args.model))
    init_ns = perf_counter_ns()-started
    details = {k: v for k, v in net.stats().items() if not k.startswith("peak_")}
    with torch.inference_mode():
        if args.stage == "preflight":
            # Pick the first 24 training rows. No generated acceptance utterance can enter.
            texts = [r.text for r in train[:24]]
            result = probe_engine(net, texts)
            result.update(preparation=info, engine=details, peaks=net.stats(), init_ns=init_ns, prompts=len(texts))
            write_json(args.check, result)
            print("selected", result["selected"], flush=True)
            for k, v in result["routes"].items():
                print(k, v["status"], v.get("time"), flush=True)
            print(net.stats(), flush=True)
        else:
            if details != check["engine"]:
                raise ValueError("Device, software or policy differs from preflight")
            key = lock(args.features, dict(preparation=info, preflight_sha256=fixed_hash(args.check),
                                           selected=check["selected"], engine=details))
            extract(net, args.corpus, args.features, check, key)


if __name__ == "__main__":
    main()
