"""Cross-fit V-Mem only against the audited local training manifest. No media exports."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np

from .memory_video import (
    BINS, POLICIES, RADIUS, VideoMemory, certify_cache, fit_component_ridge, training_moments,
)
from .memory_video_index import (
    APPS, PIN, CheckedFrames, fold_map, gaps, load_manifest, permitted_rows,
)

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ("research/REVISION_MEMORY_TRAIN_VMEM_PLAN.md", "tests/test_revision_memory_video.py",
           *("openskydive/revision_memory/memory_video"+end+".py"
             for end in ("", "_index", "_score", "_run", "_check")))
ENVS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
VIEWS = ("plain", "distorted")
TIME_SEED, TRAIN_SEED, QUERY_SEED = 946381, 946382, 946383
PRIMARY = ("distorted", "absent", "unique")
INDICES = {name: i for i, name in enumerate(POLICIES)}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_new(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")


def select(values, maximum, seed, recording, gap):
    """Independent RNG streams. Neither fold order nor queries that fail affect future times."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, recording, gap]))
    return sorted(rng.choice(values, size=min(maximum, len(values)), replace=False).tolist())


def training_buckets(length, recording, gap):
    return select(range(0, length-16, 8), 3, TRAIN_SEED, recording, gap)


def arrivals(length, recording, gap):
    return select(range(RADIUS-1, length), 2, TIME_SEED, recording, gap)


def learn(clips, fold, source):
    groups = defaultdict(list)
    buckets = total = 0
    for i in fold:
        clip = clips[i]
        xx = np.zeros((45, 45), np.float64)
        xy = np.zeros(45, np.float64)
        n = 0
        for g, gap in enumerate(gaps(len(clip.indices))):
            for a in training_buckets(len(gap), i, g):
                previous = source.read(clip.indices[gap[a-1]]) if a else None
                frames = np.stack([source.read(clip.indices[gap[t]]) for t in range(a, a+17)])
                p, q, count = training_moments(frames, previous)
                xx += p
                xy += q
                n += count
                buckets += 1
        groups[clip.group].append((xx, xy, n))
        total += n
    weights = fit_component_ridge(groups.values())
    assert np.isfinite(weights).all() and weights.shape == (45,) and total == buckets*64
    stats = dict(recordings=len(fold), components=len(groups), training_buckets=buckets,
                 candidates=total, checked_rows=source.count,
                 coefficient_norm=float(np.linalg.norm(weights)),
                 coefficient_sha256=sha256(np.ascontiguousarray(weights, dtype="<f8").tobytes()).hexdigest())
    return weights, stats


def compare(primary, clips, fold):
    """Summaries only. No per-recording or per-component arrays are serialized."""
    by_group = defaultdict(list)
    eligible = []
    total = np.zeros_like(primary[fold[0]])
    excluded = set()
    for i in fold:
        values = primary[i]
        total += values
        assert (values[:, 0] == values[0, 0]).all()
        if values[0, 0] == 0:
            excluded.add(clips[i].group)
            continue
        vector = values[:, [2, 3, 4, 5]]/values[0, 0]
        by_group[clips[i].group].append(vector)
        eligible.append(vector)
    components = [np.mean(v, axis=0) for v in by_group.values()]
    summary = dict(recordings=len(fold), components=len({clips[i].group for i in fold}),
                   empty_recordings=len(fold)-len(eligible), empty_components=len(excluded-set(by_group)),
                   totals=total.tolist())
    for level, observations in (("recording", eligible), ("component", components)):
        if not observations:
            summary[level] = None
            continue
        arr = np.stack(observations)
        delta = arr[:, INDICES["learned"], 1]-arr[:, INDICES["dedup"], 1]
        summary[level] = dict(values=arr.mean(0).tolist(),
                              win_tie_loss=[int((delta > 0).sum()), int((delta == 0).sum()),
                                            int((delta < 0).sum())])
    return summary


class Aggregate:
    """Anonymous statistics are accumulated in RAM until both directions finish."""
    def __init__(self, clips):
        from .memory_video_score import METRICS
        self.clips = clips
        self.primary = np.zeros((len(clips), len(POLICIES), len(METRICS)), np.int64)
        self.strata = defaultdict(lambda: np.zeros_like(self.primary[0]))
        self.allocations = np.zeros((len(POLICIES), 3), np.int64)
        self.attempts = Counter()
        self.missing = Counter()
        self.events = self.frames = 0
        self.write_seconds = np.zeros(len(POLICIES), np.float64)

    def event(self, recording, history, stores, rng):
        from .memory_video_score import (
            adjudicate, distorted, draw_questions, independent_scores, measure,
        )
        self.events += 1
        masks = []
        for k, memory in enumerate(stores):
            mask, duplicates = certify_cache(memory, history)
            masks.append(mask)
            self.allocations[k] += [mask.sum(), memory.slots.size-mask.sum(), duplicates]
        app = self.clips[recording].app
        for age, query in draw_questions(history, rng):
            self.attempts[age] += 1
            if query is None:
                self.missing[age] += 1
                continue
            current, kind, coverage = adjudicate(history, query)
            for view, image in zip(VIEWS, (query[-1], distorted(query[-1]))):
                scores = independent_scores(history, image)
                values = np.stack([measure(history, query, coverage, mask, scores) for mask in masks])
                self.strata[(app, age, current, kind, view)] += values
                if (view, current, kind) == PRIMARY:
                    self.primary[recording] += values

    def stream(self, fold, source, weights):
        for i in fold:
            clip = self.clips[i]
            for g, gap in enumerate(gaps(len(clip.indices))):
                stores = [VideoMemory(key, weights) for key in POLICIES]
                times = arrivals(len(gap), i, g)
                evaluator = deque(maxlen=RADIUS)
                rng = np.random.default_rng(np.random.SeedSequence([QUERY_SEED, i, g]))
                for t, absolute in enumerate(gap):
                    sampled = source.read(clip.indices[absolute])
                    self.frames += 1
                    for k, store in enumerate(stores):
                        start = time.perf_counter()
                        store.push(sampled)
                        self.write_seconds[k] += time.perf_counter()-start
                    evaluator.append(sampled)
                    if t in times:
                        self.event(i, np.stack(evaluator), stores, rng)

    def result(self, folds):
        from .memory_video_score import METRICS
        counts = Counter(c.group for c in self.clips)
        scopes = dict(all=list(range(len(self.clips))), A=folds[0], B=folds[1],
                      giant=[i for i, c in enumerate(self.clips) if counts[c.group] > 1],
                      singletons=[i for i, c in enumerate(self.clips) if counts[c.group] == 1])
        return dict(policies=list(POLICIES), metrics=list(METRICS),
                    opportunities=dict(self.attempts),
                    empty={k: self.missing[k] for k in self.attempts},
                    frames=self.frames, events=self.events,
                    storage_columns=["occupied", "empty", "repeated"], storage=self.allocations.tolist(),
                    primary_columns=["coverage", "hit", "without_coverage", "without_hit"],
                    primary={k: compare(self.primary, self.clips, v) for k, v in scopes.items() if v},
                    strata_columns=["app", "age", "visibility", "ambiguity", "view", "scores"],
                    strata=[list(k)+[v.tolist()] for k, v in sorted(self.strata.items())])


def execute(clips, folds, frame_factory, progress=False):
    first, second = folds
    assert set(first).isdisjoint(second) and sorted(first+second) == list(range(len(clips)))
    assert {clips[i].group for i in first}.isdisjoint({clips[i].group for i in second})
    assert permitted_rows(clips, first).isdisjoint(permitted_rows(clips, second))
    records, durations = {}, {}
    summary = Aggregate(clips)
    for label, train, evaluate in (("fit_A_score_B", first, second), ("fit_B_score_A", second, first)):
        begin, cpu = time.perf_counter(), time.process_time()
        with frame_factory(permitted_rows(clips, train)) as source:
            weights, stats = learn(clips, train, source)
        split, cpu_split = time.perf_counter(), time.process_time()
        if progress:
            print(label, "training completed", round(split-begin, 1), "s", flush=True)
        with frame_factory(permitted_rows(clips, evaluate)) as source:
            summary.stream(evaluate, source, weights)
            stats["scored_rows"] = source.count
        end, cpu_end = time.perf_counter(), time.process_time()
        del weights
        durations[label] = dict(fit_seconds=split-begin, fit_cpu=cpu_split-cpu,
                                score_seconds=end-split, score_cpu=cpu_end-cpu_split)
        records[label] = stats
        if progress:
            print(label, "replay completed", round(end-split, 1), "s", flush=True)
    durations["write_wall_seconds_in_order"] = summary.write_seconds.tolist()
    return dict(training=records, evaluation=summary.result(folds)), durations


def lock(clips, folds):
    import cv2
    return dict(sources={name: digest(ROOT/name) for name in SOURCES},
                train_manifest=PIN, numpy=np.__version__, opencv=cv2.__version__,
                folds=[dict(recordings=len(v), components=len({clips[i].group for i in v}),
                            rows=len(permitted_rows(clips, v)),
                            windows=sum(len(training_buckets(len(part), i, g)) for i in v
                                        for g, part in enumerate(gaps(len(clips[i].indices)))))
                       for v in folds],
                threads=1, apps=list(APPS), policies=list(POLICIES),
                time_seed=TIME_SEED, train_seed=TRAIN_SEED, query_seed=QUERY_SEED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path, help="Pinned local training cache root")
    ap.add_argument("--output", type=Path, default=ROOT/"artifacts"/"memory"/"vmem")
    commands = ap.add_mutually_exclusive_group(required=True)
    commands.add_argument("--lock-only", action="store_true")
    commands.add_argument("--run", action="store_true")
    args = ap.parse_args()
    if not __debug__ or any(os.environ.get(k) != "1" for k in ENVS):
        raise RuntimeError("Run with assertions enabled and all registered thread counts set to 1")
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    assert cv2.getNumThreads() == 1 and not cv2.ocl.useOpenCL()
    clips = load_manifest(args.root)
    folds = fold_map(clips)
    frozen = lock(clips, folds)
    file = args.output/"lock.json"
    if args.lock_only:
        args.output.mkdir(parents=True, exist_ok=True)
        write_new(file, frozen)
        print("Metadata-only lock", digest(file), frozen["folds"])
        return
    if json.loads(file.read_bytes()) != frozen:
        raise ValueError("The preregistered source or manifest changed")
    write_new(args.output/"started.json", dict(lock=digest(file)))
    result, timing = execute(clips, folds, lambda allowed: CheckedFrames(args.root, allowed), progress=True)
    assert lock(clips, folds) == frozen
    result["lock_sha256"] = digest(file)
    from .memory_video_check import verify
    verify(result)
    write_new(args.output/"results.json", result)
    write_new(args.output/"timing.json", timing)
    print("Two folds completed", digest(args.output/"results.json"))


if __name__ == "__main__":
    main()
