"""Read-only development checks for paired readers, plus optional full-controller smoke test."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .memory_dev import evaluate_answers
from .memory_episode import make_episode
from .memory_fit_reader import READERS
from .memory_reader import READER_ARMS, READER_SEEDS, load_reader
from .memory_shared import MIXED_SEEDS, load_shared
from .scenario import Episode, HORIZON, TICK_MS, FIRST, SECOND, WAIT
from .train_memory import ROOT, OUT, dump, sha

NAMES = ("shared", *READER_ARMS)
COMPARISONS = (("relative_aug", "flat_aug"), ("flat_aug", "flat"),
               ("relative_aug", "relative"), ("relative", "flat"))


def verify(base):
    bundle = json.loads((base/"trained.json").read_bytes())
    assert bundle["lock"] == sha(base/"lock.json")
    assert all(sha(base/key) == h for key, h in bundle["weights"].items())
    assert all(sha(ROOT/k) == h for k, h in json.loads((base/"lock.json").read_bytes())["source"].items())


def compare(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return dict(n=len(a), retained=int((a & b).sum()), gained=int((a & ~b).sum()),
                lost=int((~a & b).sum()), both_wrong=int((~a & ~b).sum()))


def bench(readers, args):
    times = {m: [] for m in NAMES}
    for i in range(45):
        for j in range(len(NAMES)):
            method = NAMES[(i+j) % len(NAMES)]
            reader = readers[method]
            begin = perf_counter_ns()
            result = reader.batch_read(*args)
            end = perf_counter_ns()
            assert result.shape == (32, 2, 2)
            if i >= 5:
                times[method].append((end-begin)/1e6)
    report = {}
    for key, values in times.items():
        p50, p95 = np.percentile(values, [50, 95])
        report[key] = {"batches": len(values), "batch_size": 32,
                       "p50_ms": round(float(p50), 5), "p95_ms": round(float(p95), 5)}
    return report


def smoke_control(model, args, p, checkpoint):
    from .control import load_controller
    assert p.split == "dev" and p.sides[0] != p.sides[1]
    cache, stamps, current = (x[0] for x in args)
    logits = model.read(cache, stamps, current)
    factory = load_controller(checkpoint, memory=model)
    motor = factory(cache, stamps, FIRST)
    env = Episode(p, FIRST, True)
    previous = WAIT
    for t in range(HORIZON):
        if t == 2:
            env.revise(SECOND)
            motor.revise(SECOND)
        image = env.rgb()
        previous = motor(image, t*TICK_MS, previous)
        assert np.array_equal(logits, motor.batch.logits[0])
        env.advance(previous)
    return {"control": sha(checkpoint), "dev_scene": p.seed, "history": p.history,
            "verdict": env.finish().as_dict()}


def count_parameters(readers):
    result = {}
    for name, reader in readers.items():
        model = reader.nets["direct"] if name == "shared" else reader.net
        result[name] = {"loaded": sum(p.numel() for p in model.parameters()),
                        "direction_path": sum(p.numel() for k, p in model.named_parameters()
                                              if not k.startswith(("single.", "fingerprint.")))}
    return result


def check_development(run_timer, control):
    verify(READERS)
    verify(OUT/"mixed")
    report = {"domain": "dev", "scenes": 32, "m3": sha(READERS/"trained.json"),
              "m2": sha(OUT/"mixed"/"trained.json"), "source": sha(Path(__file__)),
              "metrics": sha(Path(__file__).with_name("memory_dev.py")), "results": {}}
    samples = [make_episode(i, h, split="dev") for i in range(32) for h in range(4)]
    truth = np.asarray([p.sides for p in samples])
    frames = np.stack([p.frames for p in samples])
    elapsed = np.stack([p.elapsed_ms for p in samples])
    stamps = np.stack([p.times_ms for p in samples])
    fork = np.stack([p.current for p in samples])
    oracle = np.stack([p.cue_indices for p in samples])
    assert (fork.reshape(32, 4, *fork.shape[1:]) == fork[::4, None]).all()
    membership = np.zeros((*frames.shape[:2], 2), bool)
    for j, p in enumerate(samples):
        for e, indices in enumerate(p.evidence):
            membership[j, list(indices), e] = True
    rows = np.arange(len(samples))[:, None]
    for pair, seed in enumerate(READER_SEEDS):
        shared = load_shared(OUT/"mixed"/f"{MIXED_SEEDS[pair]}.pt")
        readers = {"shared": shared, **{m: load_reader(READERS/f"{seed}.pt", m) for m in READER_ARMS}}
        keep = shared.batch_select(frames, elapsed, "learned")
        per_seed = {}
        for mode, indices in (("actual", keep), ("privileged", oracle)):
            selected = membership[rows, indices]
            cover = selected.any(1).all(1)
            duplicate = (selected.sum(1) > 1).any(1)
            if mode == "privileged":
                assert cover.all()
            args = (frames[rows, indices], stamps[rows, indices], fork)
            results, correct = {}, {}
            for name, reader in readers.items():
                answer = reader.batch_read(*args).argmax(-1)
                correct[name] = (answer == truth).all(1)
                results[name] = evaluate_answers(truth, answer, cover, duplicate)
            compare_methods = {}
            for proposed, baseline in COMPARISONS:
                a, b = correct[proposed], correct[baseline]
                compare_methods[f"{proposed}-{baseline}"] = {
                    "histories": compare(a, b),
                    "scenes": compare(a.reshape(-1, 4).all(1), b.reshape(-1, 4).all(1))}
            per_seed[mode] = {"arms": results, "contrasts": compare_methods}
            if pair == 0 and mode == "actual":
                report["parameters"] = count_parameters(readers)
                if run_timer:
                    report["timing"] = bench(readers, tuple(x[:32] for x in args))
                if control is not None:
                    report["smoke"] = smoke_control(
                        readers["relative_aug"], tuple(x[1:2] for x in args), samples[1], control)
            print(seed, mode, {m: (x["covered"], x["both"], x["all_history"]) for m, x in results.items()},
                  flush=True)
        report["results"][str(seed)] = per_seed
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", type=Path, help="Optional CPU full.pt for one swapped dev revision")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = check_development(not args.verify_only, args.control)
    if args.verify_only:
        saved = json.loads((READERS/"dev.json").read_bytes())
        saved.pop("timing")
        if args.control is None:
            saved.pop("smoke", None)
        assert report == saved
        print("All reader development counts reproduced.")
    else:
        dump(READERS/"dev.json", report)
        print(report["parameters"], report["timing"])


if __name__ == "__main__":
    main()
