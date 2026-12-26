"""Recombine actual verified Edge foregrounds into matched, offline alias sessions."""

import argparse
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from ..relay import APPS, BUTTONS
from . import OUT, WAIT
from .aliases import FIRST, LAST, VARIANTS, AliasMemory, AliasSession, PackedAliasMemory
from .train import digest
from .train_aliases import SEEDS, names
from .verified import Ticket, validate

SOURCE = (
    Path(__file__).resolve().parents[2]
    / "research"
    / "recall"
    / "continuous-reuse.json.gz"
)
COUNTS = (2, 4, 8, 12)
STYLES = ("random", "prefix", "suffix")
EPISODES = 64
ROUNDS = 32
TASK_SEED = 31761


@dataclass
class Pool:
    scores: torch.Tensor
    allowed: torch.Tensor
    expected: torch.Tensor
    targets: torch.Tensor


def load_pool(source):
    """Use recorded eligibility. Keep content-based labels on the scoring side."""
    with gzip.open(source, "rt", encoding="utf8") as f:
        report = json.load(f)
    scores, allowed, expected, goals = [], [], [], []
    for t in report["runs"]:
        j = t["journal"]
        for i, (r, a) in enumerate(zip(t["rounds"], j["actions"], strict=True)):
            idx = a["checks"][-1]["seq"]
            eye = j["readings"][idx - 1]
            if eye["seq"] != idx or eye["source"] != idx:
                raise ValueError("expected an uncached observation")
            val = torch.tensor(eye["scores"])
            commit = r["decision"] == "committed"
            if commit:
                evidence = validate(
                    j, Ticket(j["run"], a["version"], i, a["goal"]), r["end"]
                )
                if not torch.equal(val, evidence):
                    raise ValueError("receipt changed")
            scores.append(val[len(BUTTONS) : len(BUTTONS) + WAIT])
            allowed.append(commit)
            expected.append(r["intact"] and r["condition"] != "supersede")
            goals.append(APPS.index(a["goal"]))
    return Pool(
        torch.stack(scores),
        torch.tensor(allowed),
        torch.tensor(expected),
        torch.tensor(goals),
    )


@dataclass
class Task:
    symbols: torch.Tensor
    writes: torch.Tensor
    sources: torch.Tensor
    count: int

    def inputs(self, pool):
        n = len(self.symbols)
        keys = self.symbols[torch.arange(n)[:, None], self.writes]
        # Query changed alias, protected alias and an unbound near-neighbor.
        active = keys[:, self.count :]
        queries = torch.stack(
            [
                active,
                self.symbols[:, :1].expand_as(active),
                self.symbols[:, self.count :].expand_as(active),
            ],
            2,
        )
        return keys, pool.scores[self.sources], pool.allowed[self.sources], queries

    def labels(self, pool):
        # The answer table is never present in inference.
        ref = torch.full((len(self.symbols), self.count), WAIT)
        rows = torch.arange(len(self.symbols))
        truth = []
        for i, (index, source) in enumerate(
            zip(self.writes.T, self.sources.T, strict=True)
        ):
            use = pool.expected[source]
            ref[rows[use], index[use]] = pool.targets[source[use]]
            if i >= self.count:
                truth.append(
                    torch.stack(
                        [ref[rows, index], ref[:, 0], torch.full_like(index, WAIT)], 1
                    )
                )
        return torch.stack(truth, 1), torch.cat(
            [ref, torch.full_like(ref[:, :1], WAIT)], 1
        )


def design(pool, count, style, *, n=EPISODES, rounds=ROUNDS, seed=TASK_SEED):
    if n % 2 or n <= 0 or not 2 <= count <= 15 or rounds < 1:
        raise ValueError("need complete pairs, 2..15 bindings and positive rounds")
    pairs = n // 2
    gen = torch.Generator().manual_seed(seed + count)
    symbols = names(pairs, count + 1, generator=gen, test=True, style=style)
    # Reset sampler so name structure is the only difference across styles.
    gen.manual_seed(seed * 2 + count)
    active = torch.randint(1, count, (pairs, rounds), generator=gen)
    slots = torch.cat([torch.arange(count).expand(pairs, -1), active], 1)
    yes = pool.allowed.nonzero().flatten()
    no = (~pool.allowed).nonzero().flatten()
    sources = yes[torch.randint(len(yes), slots.shape, generator=gen)]
    sources[:, count + 1 :: 2] = no[
        torch.randint(len(no), (pairs, rounds // 2), generator=gen)
    ]
    sources = sources.repeat_interleave(2, 0)
    for i in range(1, n, 2):
        # The protected binding differs between twins. All later inputs are shared.
        options = yes[pool.targets[yes] != pool.targets[sources[i, 0]]]
        sources[i, 0] = options[torch.randint(len(options), (), generator=gen)]
    return Task(
        symbols.repeat_interleave(2, 0), slots.repeat_interleave(2, 0), sources, count
    )


def label(pair):
    return FIRST[pair[0]] + LAST[pair[1]]


def strings(t):
    vocab = APPS + "-"
    return ["".join(vocab[i] for i in row) for row in t.flatten(1).tolist()]


def measure(pred, truth):
    ok = pred == truth
    return {
        "updated": int(ok[:, ::2, 0].sum()),
        "blocked": int(ok[:, 1::2, 0].sum()),
        "protected": int(ok[:, :, 1].sum()),
        "unknown": int(ok[:, :, 2].sum()),
        "wrong_unknown": int((pred[:, :, 2] != WAIT).sum()),
        "known_abstained": int((pred[:, :, :2] == WAIT).sum()),
        "full": int(ok.flatten(1).all(1).sum()),
        "paired_final": int(ok[:, -1, 1].view(-1, 2).all(1).sum()),
    }


def predict(model, inputs, count):
    bindings, values, valid, queries = inputs
    state = model.empty(len(bindings))
    keys = model.keys(bindings)
    q = model.keys(queries)
    output = []
    for i in range(keys.shape[1]):
        state = model.update(state, keys[:, i], values[:, i], valid[:, i])
        if i >= count:
            output.append(model.query(state, q[:, i - count]).argmax(-1))
    final_keys = torch.cat([keys[:, :count], q[:, 0, -1:]], 1)
    return torch.stack(output, 1), model.query(state, final_keys).argmax(-1)


def exact_lookup(inputs, count):
    """Explicit name table as a control. Only use the same observable inputs."""
    bindings, values, valid, queries = inputs
    result, final = [], []
    for keys, scores, allowed, reads in zip(
        bindings, values.argmax(-1), valid, queries, strict=True
    ):
        memory = {}
        rows = []
        for i, (name, value, ok) in enumerate(
            zip(keys.tolist(), scores.tolist(), allowed.tolist(), strict=True)
        ):
            if ok:
                memory[tuple(name)] = value
            if i >= count:
                rows.append(
                    [memory.get(tuple(n), WAIT) for n in reads[i - count].tolist()]
                )
        result.append(rows)
        probes = keys[:count].tolist() + [reads[0, -1].tolist()]
        final.append([memory.get(tuple(n), WAIT) for n in probes])
    return torch.tensor(result), torch.tensor(final)


def time_stream(model, inputs, count, pred):
    """One stream receives names only, never an index into the answer table."""
    bindings, values, valid, queries = inputs
    session = AliasSession(model)
    times, writes = [], []
    for i in range(bindings.shape[1]):
        name = label(bindings[0, i])
        eligible = bool(valid[0, i])
        start = perf_counter_ns()
        session.bind(name, values[0, i], eligible=eligible)
        if eligible:
            writes.append((perf_counter_ns() - start) / 1e6)
        if i >= count:
            for k, entry in enumerate(queries[0, i - count]):
                name = label(entry)
                start = perf_counter_ns()
                choice = int(session.read(name).argmax())
                times.append((perf_counter_ns() - start) / 1e6)
                if choice != int(pred[0, i - count, k]):
                    raise ValueError("online decision mismatch")
    return {
        "read_ms": np.percentile(times, [50, 95]).round(4).tolist(),
        "write_ms": np.percentile(writes, [50, 95]).round(4).tolist(),
        "state_bytes": session.state.nbytes,
    }


def load_models(width):
    folder = OUT / f"aliases-{width}"
    spec = json.loads((folder / "train.json").read_text(encoding="utf8"))
    models = {}
    for seed in SEEDS:
        for kind in VARIANTS:
            net = AliasMemory(kind, width)
            path = folder / f"{seed}-{kind}.pt"
            if digest(path) != spec["models"][str(seed)][kind]["weights"]:
                raise ValueError("wrong checkpoint")
            net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            models[f"{seed}-{kind}"] = net.eval()
        packed = PackedAliasMemory(width)
        packed.load_state_dict(models[f"{seed}-product"].state_dict())
        models[f"{seed}-packed"] = packed
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            models[f"{seed}-untrained"] = AliasMemory("product", width).eval()
    return spec, models


@torch.inference_mode()
def evaluate(width, source, *, long=False):
    counts, rounds, seed = ((15,), 128, 31991) if long else (COUNTS, ROUNDS, TASK_SEED)
    pool = load_pool(source)
    training, models = load_models(width)
    report = {
        "train": training,
        "seed": seed,
        "source_sha256": digest(source),
        "episodes": EPISODES,
        "rounds": rounds,
        "groups": {},
    }
    rows = {}
    for count in counts:
        for style in STYLES:
            task = design(pool, count, style, rounds=rounds, seed=seed)
            truth, final_truth = task.labels(pool)
            inputs = task.inputs(pool)
            group = f"{count}-{style}"
            detail = {
                "names": [[label(p) for p in row] for row in task.symbols.tolist()],
                "slots": task.writes.tolist(),
                "sources": task.sources.tolist(),
                "expected": strings(truth),
                "final_expected": strings(final_truth),
                "answers": {},
                "final_answers": {},
            }
            results = {}
            for name, model in [("table", None), *models.items()]:
                pred, final = (
                    exact_lookup(inputs, count)
                    if model is None
                    else predict(model, inputs, count)
                )
                r = measure(pred, truth)
                ok = final == final_truth
                r["final_correct"] = int(ok.sum())
                r["all_final"] = int(ok.all(1).sum())
                r["strict"] = int((ok.all(1) & (pred == truth).flatten(1).all(1)).sum())
                if model is not None:
                    r.update(time_stream(model, inputs, count, pred))
                results[name] = r
                detail["answers"][name] = strings(pred)
                detail["final_answers"][name] = strings(final)
            report["groups"][group] = results
            rows[group] = detail
            print(group, [results[f"{s}-product"]["full"] for s in SEEDS], flush=True)
    folder = OUT / f"aliases-{width}"
    if long:
        folder = folder / "long"
        folder.mkdir(exist_ok=True)
    raw = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
    (folder / "rows.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    report["rows_sha256"] = digest(folder / "rows.json.gz")
    (folder / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument(
        "--long", action="store_true", help="15 bindings, 128 rounds, new task seed"
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    evaluate(args.width, args.source, long=args.long)
