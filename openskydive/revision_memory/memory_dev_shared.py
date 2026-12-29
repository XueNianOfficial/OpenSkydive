"""CPU-only diagnostics, with a single-example command for the unlocked mixed dev partition."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from .memory_dev import evaluate_answers
from .memory_episode import make_episode
from .memory_fit_shared import MIXED_OUT
from .memory_shared import MIXED_SEEDS, MIXED_METHODS, load_shared
from .train_memory import ROOT, dump, sha

METHODS = (*MIXED_METHODS, "no_pair", "privileged")


def verify():
    manifest = json.loads((MIXED_OUT/"trained.json").read_bytes())
    assert manifest["lock"] == sha(MIXED_OUT/"lock.json")
    for name, digest in manifest["weights"].items():
        assert digest == sha(MIXED_OUT/name)
    for name, digest in json.loads((MIXED_OUT/"lock.json").read_bytes())["source"].items():
        assert sha(ROOT/name) == digest


def score(checkpoint, samples):
    assert all(p.split == "dev" for p in samples)
    model = load_shared(checkpoint)
    control = load_shared(checkpoint, ablation=True)
    frames = np.stack([p.frames for p in samples])
    stamps = np.stack([p.elapsed_ms for p in samples])
    current = np.stack([p.current for p in samples])
    times = np.stack([p.times_ms for p in samples])
    assert (stamps == times-times[:, :1]).all()
    assert (current.reshape(-1, 4, *current.shape[1:]) == current[::4, None]).all()
    truth = np.array([p.sides for p in samples])
    groups = np.zeros((*frames.shape[:2], 2), bool)
    adjacent = []
    for row, p in enumerate(samples):
        a, b = p.evidence
        groups[row, list(a), 0] = True
        groups[row, list(b), 1] = True
        adjacent.append(b[0]-a[-1] == 1)
    same = truth[:, 0] == truth[:, 1]
    contact = same & np.asarray(adjacent)
    table = {}
    rows = np.arange(len(samples))[:, None]
    for method in METHODS:
        reader = control if method == "no_pair" else model
        if method == "privileged":
            keep = np.stack([p.cue_indices for p in samples])
        else:
            key = "additive" if method == "no_pair" else method
            keep = reader.batch_select(frames, stamps, key)
        assert np.all(np.diff(keep, axis=1) > 0)
        evidence = groups[rows, keep]
        cover = evidence.any(1).all(1)
        dup = (evidence.sum(1) > 1).any(1) if keep.shape[1] == 2 else np.zeros(len(samples), bool)
        logits = reader.batch_read(frames[rows, keep], times[rows, keep], current)
        answers = logits.argmax(-1)
        both = (answers == truth).all(1)
        if method in ("full", "privileged", "pixel"):
            assert cover.all()
        assert not np.any(cover & dup)
        record = evaluate_answers(truth, answers, cover, dup)
        record.update(same_covered=int((same & cover).sum()),
                      other_covered=int((~same & cover).sum()),
                      same_correct_without_cover=int((same & ~cover & both).sum()),
                      other_correct_without_cover=int((~same & ~cover & both).sum()),
                      same_contact=int(contact.sum()), same_contact_covered=int((contact & cover).sum()),
                      same_contact_correct=int((contact & both).sum()))
        table[method] = record
    return table


def probe(path, seed, history):
    p = make_episode(seed, history, split="dev")
    memory = load_shared(path)
    writer = memory.new_writer()
    for image, stamp in zip(p.frames, p.elapsed_ms):
        writer.push(image[None], np.asarray([stamp]))
    cache, ms, ix = writer.snapshot()
    assert np.array_equal(p.frames[ix[0]], cache[0])
    logits = memory.read(cache[0], ms[0], p.current)
    print(json.dumps(dict(split=p.split, seed=seed, history=history, selected=ix[0].tolist(),
                          cached_bytes=writer.state_bytes(), evidence=p.evidence,
                          logits=logits.tolist(), predicted=logits.argmax(-1).tolist(),
                          actual=p.sides), indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--example-seed", type=int, default=0, choices=range(32))
    parser.add_argument("--history", type=int, default=1, choices=range(4))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if args.checkpoint:
        probe(args.checkpoint, args.example_seed, args.history)
        return
    verify()
    result = {"trained": sha(MIXED_OUT/"trained.json"), "split": "dev", "scenes": 32,
              "source": sha(Path(__file__)), "directions": sha(Path(__file__).with_name("memory_dev.py")),
              "methods": list(METHODS), "results": {}}
    samples = [make_episode(i, h, "dev") for i in range(32) for h in range(4)]
    for seed in MIXED_SEEDS:
        table = score(MIXED_OUT/f"{seed}.pt", samples)
        result["results"][str(seed)] = table
        print(seed, {m: (v["covered"], v["both"], v["all_history"]) for m, v in table.items()}, flush=True)
    if args.verify_only:
        assert json.loads((MIXED_OUT/"dev.json").read_bytes()) == result
        print("All mixed development counts reproduced.")
    else:
        dump(MIXED_OUT/"dev.json", result)


if __name__ == "__main__":
    main()
