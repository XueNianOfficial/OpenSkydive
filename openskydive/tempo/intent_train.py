"""CPU-only fitting and source-side measurements. This process never calls Qwen."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from .intent import (
    LABELS, MAX_LENGTH, PROMPT_SHA, SEEDS, TAG_COUNT, TAG_SHA, TRAINED, VERSION,
    IntentGuard, IntentNet, file_sha, normalize, probabilities, tags,
)
from .intent_data import SPLITS, digest, examples

BATCH = 128
EPOCHS = 8
CHAR_MASK = .08
CUTOFFS = (.50, .60, .70, .80, .90, .95, .99, .995, .999)
CLEAR_TARGET = .99
EACH_TARGET = .97


@dataclass
class BatchData:
    ids: torch.Tensor
    spans: torch.Tensor
    y: torch.Tensor
    lengths: torch.Tensor

    def batch(self, indices):
        width = int(self.lengths[indices].max())
        return self.ids[indices, :width], self.spans[indices, :width], self.y[indices]


def vocabulary(rows):
    return {c: i for i, c in enumerate(sorted({c for e in rows for c in normalize(e.text)}), 2)}


def encode(rows, vocab):
    phrases = [normalize(e.text) for e in rows]
    lengths = torch.tensor([len(x) for x in phrases], dtype=torch.long)
    width = int(lengths.max())
    if width > MAX_LENGTH or int(lengths.min()) == 0:
        raise ValueError("Invalid corpus length")
    ids = torch.zeros((len(rows), width), dtype=torch.long)
    spans = torch.zeros((len(rows), width, TAG_COUNT), dtype=torch.float32)
    for i, text in enumerate(phrases):
        ids[i, :len(text)] = torch.tensor([vocab.get(c, 1) for c in text])
        spans[i, :len(text)] = torch.tensor(tags(text)[0], dtype=torch.float32)
    labels = torch.tensor([LABELS.index(e.label) for e in rows], dtype=torch.long)
    return BatchData(ids, spans, labels, lengths)


def loss_fn(out, y):
    clear = y.ne(len(LABELS) - 1)
    semantic = F.cross_entropy(out[:, :-1], y, ignore_index=len(LABELS) - 1, reduction="sum")
    return semantic / len(y) + F.binary_cross_entropy_with_logits(out[:, -1], clear.float())


def fit_one(data, size, seed, use_tags, epochs=EPOCHS):
    torch.manual_seed(seed)
    model = IntentNet(size, use_tags)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=.0003)
    history = []
    for _ in range(epochs):
        # Randomly mix lengths within a short band to reduce padding without a fixed curriculum.
        ordered = torch.argsort(data.lengths + torch.rand(len(data.y)) * 6)
        batches = ordered.split(BATCH)
        total = 0.
        for idx in torch.randperm(len(batches)).tolist():
            ids, spans, y = data.batch(batches[idx])
            ids = ids.masked_fill((torch.rand(ids.shape) < CHAR_MASK) & ids.ne(0), 1)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(ids, spans), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(y)
        history.append(total / len(data.y))
        schedule.step()
    return model.eval().requires_grad_(False), history


@torch.inference_mode()
def predict(model, data):
    ordered = torch.argsort(data.lengths)
    scores = torch.empty(len(data.y), len(LABELS))
    for idx in ordered.split(BATCH):
        ids, spans, _ = data.batch(idx)
        scores[idx] = probabilities(model(ids, spans))
    return scores


def calibrate(scores, y):
    """Retain maximum ambiguity rejection subject to a *clear-gate* coverage target."""
    active = y.ne(len(LABELS) - 1)
    table = []
    for cutoff in CUTOFFS:
        passed = 1. - scores[:, -1].double() >= cutoff
        by_class = {
            name: int(passed[y == i].sum()) / int((y == i).sum())
            for i, name in enumerate(LABELS[:-1])
        }
        overall = int(passed[active].sum()) / int(active.sum())
        table.append(dict(
            cutoff=cutoff, clear_pass=overall, clear_pass_by_class=by_class,
            unsure_pass=int(passed[~active].sum()) / int((~active).sum()),
            meets_target=overall >= CLEAR_TARGET and min(by_class.values()) >= EACH_TARGET,
        ))
    qualified = [r["cutoff"] for r in table if r["meets_target"]]
    return dict(cutoff=max(qualified, default=CUTOFFS[0]), feasible=bool(qualified), table=table)


def evaluate(rows, scores, data, cutoff):
    y = data.y
    pred = scores.argmax(-1)
    accepted = 1. - scores[:, -1].double() >= cutoff
    active = y.ne(len(LABELS) - 1)
    right = y.eq(pred)
    passed = pred.ne(len(LABELS) - 1) & accepted
    confusion = torch.bincount(y * len(LABELS) + pred, minlength=len(LABELS) ** 2)
    pairs = Counter()
    groups = {}
    for i, row in enumerate(rows):
        if row.pair:
            groups.setdefault(row.pair, []).append(i)
    for indices in groups.values():
        if len(indices) != 2:
            raise ValueError("Missing member of a contrastive pair")
        pairs[rows[indices[0]].family, bool(right[indices].all())] += 1
    return dict(
        total=len(rows), exact=int(right.sum()),
        clear=int(active.sum()), clear_exact=int((right & active).sum()),
        unsure=int((~active).sum()), unsure_exact=int((right & ~active).sum()),
        clear_pass=int((accepted & active).sum()), unsure_pass=int((accepted & ~active).sum()),
        agree_clear_upper_bound=int((right & active & accepted).sum()),
        eligible_on_unsure=int((passed & ~active).sum()),
        confusion=confusion.reshape(len(LABELS), len(LABELS)).tolist(),
        pairs=len(groups), both_exact=sum(n for (_, ok), n in pairs.items() if ok),
        pairs_by_family={k: dict(total=pairs[k, True] + pairs[k, False], both_exact=pairs[k, True])
                         for k in sorted({k for k, _ in pairs})},
    )


def smoke():
    """Short speed and interface check, no checkpoint, never reads cal/dev."""
    rows = examples("train")[:1024]
    vocab = vocabulary(rows)
    start = time.perf_counter()
    data = encode(rows, vocab)
    print("encode_s", time.perf_counter() - start, "vocab_partial", len(vocab), flush=True)
    for tagged in (True, False):
        start = time.perf_counter()
        model, _ = fit_one(data, len(vocab), 860000, tagged, epochs=2)
        elapsed = time.perf_counter() - start
        before = time.perf_counter()
        scores = predict(model, data)
        assert scores.shape == (len(rows), len(LABELS)) and scores.isfinite().all()
        assert torch.allclose(scores.sum(1), torch.ones(len(rows)), atol=1e-6)
        print("use_tags", tagged, "weights", sum(p.numel() for p in model.parameters()),
              "training_2048_s", elapsed, "inference_1024_s", time.perf_counter() - before, flush=True)

def _write(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def _timings(samples):
    ordered = sorted(samples)
    return dict(count=len(samples), first_ms=samples[0], p50_ms=ordered[(len(ordered) - 1) // 2],
                p95_ms=ordered[(len(ordered) * 95 - 1) // 100], max_ms=max(ordered))


def benchmark(folder, rows):
    """Probe on CPU, then time just the host-side decision arithmetic on dummy logits."""
    torch.set_num_threads(1)
    guard = IntentGuard(folder)
    order = list(rows)
    random.Random(861021).shuffle(order)
    probe_ms, decide_ms = [], []
    # Never reported as language quality or as Qwen latency.
    dummy = (3., 1., 0., 0., 0., -1.)
    for row in order:
        t0 = time.perf_counter_ns()
        local = guard.probe(row.text)
        t1 = time.perf_counter_ns()
        guard.decide(local, dummy)
        t2 = time.perf_counter_ns()
        probe_ms.append((t1 - t0) / 1e6)
        decide_ms.append((t2 - t1) / 1e6)
    return dict(first_probe_ms=probe_ms[0], first_decide_ms=decide_ms[0], warmup=32,
                probe=_timings(probe_ms[32:]), dummy_decide=_timings(decide_ms[32:]))


def fit(folder=TRAINED, ablation=None):
    folder = Path(folder)
    ablation = Path(ablation) if ablation is not None else folder.with_name("ablation01")
    if folder.exists() or ablation.exists() or ablation.resolve() == folder.resolve():
        raise FileExistsError("Refusing to overwrite an existing training run")
    train, cal = examples("train"), examples("cal")
    vocab = vocabulary(train)
    tr = encode(train, vocab)
    ca = encode(cal, vocab)
    trained = {}
    for use_tags, path in ((True, folder), (False, ablation)):
        path.mkdir(parents=True)
        results, weights, models = {}, {}, []
        for seed in SEEDS:
            start = time.perf_counter()
            model, history = fit_one(tr, len(vocab), seed, use_tags)
            elapsed = time.perf_counter() - start
            name = str(seed)
            dst = path / f"{seed}.pt"
            torch.save(dict(
                version=VERSION, use_tags=use_tags, seed=seed, state_dict=model.state_dict(),
            ), dst)
            weights[name] = file_sha(dst)
            results[name] = dict(training_seconds=elapsed, train_loss=history)
            models.append(model)
            print(json.dumps(dict(use_tags=use_tags, seed=seed, train_seconds=elapsed,
                                  final_train_loss=history[-1])), flush=True)
        cal_scores = torch.stack([predict(m, ca) for m in models]).mean(0)
        selection = calibrate(cal_scores, ca.y)
        manifest = dict(
            version=VERSION, labels=list(LABELS), seeds=list(SEEDS),
            use_tags=use_tags, tag_sha256=TAG_SHA, prompt_sha256=PROMPT_SHA,
            vocab=vocab, weights=weights, cutoff=selection["cutoff"],
            feasible=selection["feasible"], train_sha256=digest(train), cal_sha256=digest(cal),
            parameters_per_model=sum(p.numel() for p in models[0].parameters()),
            torch_version=str(torch.__version__), torch_threads=torch.get_num_threads(),
            batch=BATCH, epochs=EPOCHS, char_mask=CHAR_MASK,
            source_sha256={f.name: file_sha(f) for f in
                           (Path(__file__).with_name(s) for s in ("intent.py", "intent_data.py", "intent_train.py"))},
        )
        _write(path / "manifest.json", manifest)
        _write(path / "training.json", dict(
            runs=results, selection=selection, cal=evaluate(cal, cal_scores, ca, selection["cutoff"]),
        ))
        trained[path] = (models, selection["cutoff"])
    # Open the separate source-side challenge only after both manifests have been written.
    dev = examples("dev")
    de = encode(dev, vocab)
    for path, (models, cutoff) in trained.items():
        preds = torch.stack([predict(m, de) for m in models])
        direct = evaluate(dev, preds.mean(0), de, cutoff)
        _write(path / "development.json", dict(
            dev_sha256=digest(dev), ensemble=direct,
            per_seed={str(seed): evaluate(dev, pred, de, cutoff)
                      for seed, pred in zip(SEEDS, preds, strict=True)},
        ))
        print(path.name, "development", direct, flush=True)
    timing = benchmark(folder, dev)
    _write(folder / "benchmark.json", timing)
    print("CPU probe and fixed-logit decision only", timing, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--fit", action="store_true")
    parser.add_argument("--folder", type=Path, default=TRAINED)
    parser.add_argument("--ablation", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.smoke:
        smoke()
    else:
        fit(args.folder, args.ablation)


if __name__ == "__main__":
    main()
