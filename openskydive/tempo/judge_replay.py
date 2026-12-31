"""Causal motor replay for A and B, always after foreground records are sealed."""
from __future__ import annotations

import argparse
import csv
import gzip
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .audit import (SEEDS, check_registration, load, save, sha, unlocked, verified_records)
from .judge import WIDTH, Group, PixelMemo, Runtime, replay
from .live import ARMS, FRONT, LIVE_ARMS, read_record
from .pace import FITTED, POLICIES, load_pace
from .scene import BRANCHES, DELAYS, RECEIPTS, STREAMS
from .score import LABELS, score

DEV_TRUTHS = ("time", "first", "second", "hold", "cancel", "unsure")
A_TIMES = ((-1, -1), *product(RECEIPTS, DELAYS))
RAW = ("rank", "policy", "arm", "receipt", "delay", "band", "h", "c", "swap", "ready", "answer",
       "goal", "proposals", "guarded", "actions", "veto")
CHECK = ("proposals", "guarded", "actions", "veto")


def schedules(task, policy, truth, call):
    if task == "A":
        return [(Group(policy, b, "oracle"), r, d, "none" if r < 0 else truth)
                for r, d in A_TIMES for b in range(3)]
    if task == "B":
        return [(Group(policy, b, a), r, call["delay"], call["decisions"][a])
                for a, r, b in product(ARMS, RECEIPTS, range(3))]
    raise ValueError("Unknown replay")


def _prefix(r, s, stop):
    if any(r[k][:stop] != s[k][:stop] for k in CHECK):
        raise AssertionError(f"Divergence before tick {stop} at scene {r['rank']}")


def _confirm_bank(bank, call):
    if (bank.stamps.tolist() != call["stamps"] or bank.onsets.tolist() != call["onsets"]
            or bank.seen.tolist() != call["seen"]):
        raise AssertionError("Writer or visible history changed")
    for i in (0, 2):
        if not np.array_equal(bank.images[i], bank.images[i+1]):
            raise AssertionError("Clock intervention changed retained pixels")


def simulate(task, runtime, bank, memo, rank, truth, call, bundle, policies, reference=None):
    """All combinations, including continuations which can no longer succeed."""
    front = {(v["policy"], v["arm"], v["h"], v["c"], v["swap"]): v for v in call["episodes"]}
    if len(front) != 32:
        raise ValueError("Missing or repeated live trajectory")
    if task == "B" and not reference:
        raise ValueError("Need paired unedited paths")
    plain = {} if task == "A" else reference
    checks = 0
    records = []
    for policy in policies:
        trials = schedules(task, policy, truth, call)
        parts, receipts, delays, labels = zip(*trials, strict=True)
        ready = [r+d if r >= 0 else -1 for r, d in zip(receipts, delays, strict=True)]
        rows = replay(runtime, bank, rank, parts, receipts, ready, labels, bundle, memo)
        for i, row in enumerate(rows):
            k, j = divmod(i, WIDTH)
            h, c, swap = BRANCHES[j]
            p = bank.scenes[j//2]
            if swap:
                _prefix(row, rows[i-1], p.swap_tick)
            key = (policy, row["band"], h, c, int(swap))
            if row["receipt"] < 0:
                plain[key] = row
            else:
                _prefix(row, plain[key], row["receipt"])
            if (task == "B" and row["arm"] in LIVE_ARMS and row["receipt"] == call["receipt"]
                    and row["band"] == call["band"]):
                if row != front[(policy, row["arm"], h, c, int(swap))]:
                    raise AssertionError("Offline result differs from the live foreground")
                checks += 1
            row["delay"] = delays[k]
            summary = score(p, row, truth if row["receipt"] >= 0 else "none")
            records.append((*(row[field] for field in RAW), *summary.values()))
    if task == "B" and checks != len(front):
        raise AssertionError("Incomplete foreground alignment")
    return records, (*RAW, *summary), plain


class Archive:
    """One ordered CSV per experiment, with an independent hash and row count."""

    def __init__(self, path):
        self.path = path
        self.count = 0
        self.stream = gzip.open(path, "xt", encoding="utf8", newline="", compresslevel=2)
        self.writer = csv.writer(self.stream, lineterminator="\n")

    def append(self, rows, keys):
        if not self.count:
            self.writer.writerow(keys)
            self.fields = keys
        if keys != self.fields:
            raise AssertionError("Changed schema")
        self.writer.writerows(rows)
        self.count += len(rows)

    def finish(self):
        self.stream.close()
        return dict(n=self.count, sha256=sha(self.path), file=self.path.name)


def run(out, items, deck, paths, weights):
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    rt = Runtime()
    models = [load_pace(p) for p in weights]
    tags = ["A", "B", *(f"A{model['seed']}" for model in models[1:])]
    archives = {tag: Archive(out / f"{tag}.csv.gz") for tag in tags}
    for rank, (item, path) in enumerate(zip(items, paths, strict=True)):
        call = read_record(path)
        if rank != call["rank"] or item["id"] != call["id"]:
            raise ValueError("Foreground rank mismatch")
        if "band" in item and (item["receipt"], item["band"]) != (call["receipt"], call["band"]):
            raise AssertionError("Scheduled live branch changed")
        bank = rt.prepare(rank, deck)
        _confirm_bank(bank, call)
        memo = PixelMemo()
        args = rt, bank, memo, rank, item["truth"], call
        ordinary = None
        for tag in tags:
            index = max(0, tags.index(tag)-1)
            policies = POLICIES if tag == "A" else FRONT if tag == "B" else FITTED
            rows, keys, plain = simulate(tag[0], *args, models[index], policies, ordinary)
            if tag == "A":
                ordinary = plain
            archives[tag].append(rows, keys)
        if not rank % 8 or rank == len(items)-1:
            print(f"Checked {rank+1}/{len(items)} scenes, {perf_counter()-start:.2f}s", flush=True)
    result = {k: v.finish() for k, v in archives.items()}
    for tag in tags:
        units = 2808 if tag == "A" else 1152 if tag == "B" else 624
        if result[tag]["n"] != units * len(items):
            raise AssertionError("Unexpected physical branch count")
    stats = dict(files=result, elapsed_s=perf_counter()-start, paired_foreground=32*len(items),
                 weights={p.name: sha(p) for p in weights}, scenes=len(items))
    save(out / "sealed.json", stats)
    print(json.dumps(stats), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dev", "formal"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pace", type=Path)
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from .audit import PACE
    if args.mode == "formal":
        if args.pace or args.extra:
            raise ValueError("No checkpoint or schedule override in formal mode")
        check_registration(args.folder)
        items, deck = unlocked(args.folder, keys=True)
        paths = verified_records(args.folder/"live", 144)
        weights = [PACE / f"{seed}.npz" for seed in SEEDS]
    else:
        items = [dict(id=f"dev{i}", truth=truth) for i, truth in enumerate(DEV_TRUTHS)]
        deck = "dev"
        paths = verified_records(args.folder, len(items))
        if load(args.folder / "sealed.json")["worker"]["backend"] != "mock":
            raise ValueError("Development playback uses only mock calls")
        weights = [args.pace or PACE / "95131.npz"]
        if args.extra:
            weights.extend(PACE / f"{seed}.npz" for seed in SEEDS[1:])
    run(args.out, items, deck, paths, weights)


if __name__ == "__main__":
    main()
