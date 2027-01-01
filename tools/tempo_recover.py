"""Validate orphaned Tempo foreground records without rerunning the language model.

Run from the project root as python -m tools.tempo_recover. Recovery never reads
the labels or writes into the source directory. The later score subcommand is
separate and requires the SHA-256 of the accepted recovery report.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace
import zlib

import numpy as np

from openskydive.tempo import audit
from openskydive.tempo.scene import BRANCHES, RECEIPTS
from openskydive.tempo.score import LABELS, _check

N = 144
LOCK = "bce66339d0e88b842ae6277234ae8e8f8b8a3bfa9cb5086e9eaa8fdd145e32ec"
SEAL = "29a522a2aa14fcb4a6ecace44406ff1108ebb52fb57ad7542dd396e9e34bb12a"
INVENTORY = "0f82115528437101871950dc5ae0fbdf1052383ffe74fceccf194d93459e1e46"
MARKS = ("lock", "items", "scene", "separation", "seal")
ARMS = tuple(product(("p3", "learned"), ("raw", "agree")))
SLOT = 50_000_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def capture(source):
    paths = sorted((source / "live").iterdir())
    require([p.name for p in paths] == [f"{i:03}.json.gz" for i in range(N)],
            "Missing, surplus or already sealed foreground file")
    paths.extend(source / f"{k}.json" for k in MARKS)
    return {p.relative_to(source).as_posix(): audit.sha(p) for p in paths}


def read_payload(data):
    obj = zlib.decompressobj(16 + zlib.MAX_WBITS)
    raw = obj.decompress(data) + obj.flush()
    require(obj.eof and not obj.unused_data and not obj.unconsumed_tail, "Incomplete or extra gzip member")
    value = json.loads(raw.decode("utf8"))
    packed = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    require(raw == packed, "Not an original compact JSON record")
    return value


def finite(v, shape):
    a = np.asarray(v)
    require(a.shape == shape and a.dtype.kind in "ifu" and np.isfinite(a).all(), "Invalid score tensor")
    return a


def check_clock(row):
    receipt, delay, ready = row["receipt"], row["delay"], row["ready_ns"]
    edges = row["edges_ns"]
    start, end = row["start_ns"], row["start_ns"] + row["elapsed_ns"]
    arrival = receipt + delay
    require(0 < delay and len(edges) == max(16, arrival+1) and len(row["steps"]) == 16,
            "Incomplete timeline")
    require(row["adopted"] == (arrival if arrival < 16 else -1), "Invalid adoption tick")
    require(edges[receipt] == 0 and start <= edges[0] and start+16*SLOT <= end
            and all(a < b for a, b in zip(edges, edges[1:]))
            and all(t >= start + i*SLOT for i, t in enumerate(edges)), "Invalid tick calendar")
    answer = row["answer"]
    require(0 <= answer["worker_start_ns"] < answer["worker_done_ns"] <= answer["host_ready_ns"]
            <= row["decide_start_ns"] <= ready and 0 <= row["probe_start_ns"]
            <= row["probe_done_ns"] <= row["decide_start_ns"], "Noncausal semantic processing")
    require(edges[arrival-1] < ready <= edges[arrival], "Answer unavailable or missed edge")
    require(row["history_ns"] > 0 and row["write_ns"] > 0, "Missing prefix timing")
    for t, step in enumerate(row["steps"]):
        stamps = [edges[t], *step["stamps"], edges[t+1] if t < 15 else end]
        require(len(stamps) == 7 and all(a <= b for a, b in zip(stamps, stamps[1:])),
                "Invalid stage timing")


def check_language(row, text, cutoff, vocabulary, length):
    from openskydive.tempo.intent import IntentGuard, normalize, tags
    answer, probe = row["answer"], row["probe"]
    logits = finite(answer["logits"], (6,))
    require(answer["serial"] == row["rank"] + 4 and 0 < length <= 1024
            and length == answer["input_tokens"], "Mock, duplicate or mistokenized request")
    raw = answer["raw_token"]
    require(raw in tuple("ABCDEF") and vocabulary[raw] == answer["raw_token_id"]
            and logits[ord(raw)-65] == logits.max() and answer["prediction"] == LABELS[logits.argmax()],
            "Invalid raw token or candidate winner")
    votes = finite(probe["seed_probabilities"], (3, 6))
    p = finite(probe["probabilities"], (6,))
    require(np.all((votes >= 0) & (votes <= 1)) and np.allclose(votes.sum(1), 1, atol=2e-6, rtol=0)
            and np.allclose(votes.mean(0), p, atol=2e-7, rtol=0)
            and probe["seed_predictions"] == [LABELS[x] for x in votes.argmax(1)]
            and probe["prediction"] == LABELS[p.argmax()] and probe["clear_probability"] == 1. - p[-1],
            "Invalid ensemble result")
    _, targets, reasons = tags(normalize(text))
    require(targets == probe["lexical_targets"] and reasons == probe["lexical_reasons"],
            "Message and recorded text features disagree")
    # Only the persisted probabilities and configured threshold are used here.
    audit_result = IntentGuard.explain(SimpleNamespace(cutoff=cutoff), probe, logits)
    require(row["decisions"] == audit_result["decisions"], "Language guard disagrees")


def check_actions(row):
    from openskydive.tempo.pace import utility
    direction = finite(row["direction"], (4, 2, 2)).argmax(-1)
    starts = finite(row["onsets"], (4, 2))
    finite(row["stamps"], (4, 2))
    seen = np.asarray(row["seen"])
    require(seen.shape == (3, 6) and seen.dtype.kind == "b", "Missing history")
    require(len(row["episodes"]) == 32, "Incomplete foreground")
    scores = finite([v["scores"] for v in row["steps"]], (16, 32, 4, 5))
    finite([v["sensors"] for v in row["steps"]], (16, 32, 13))
    estimates = {}
    for t, step in enumerate(row["steps"]):
        a, b = step["estimates"]
        require(a is None, "Fixed policy has fitted estimates")
        if b is not None:
            require(t < min(row["receipt"], 5), "Estimates outside movement window")
            estimates[t] = utility(finite(b, (16, 2, 3)).astype(np.float32), t)
    for j, ep in enumerate(row["episodes"]):
        kind, arm = ARMS[j // 8]
        h, c, swap = BRANCHES[j % 8]
        i = (j % 8) // 2
        answer = row["decisions"][arm] if row["adopted"] >= 0 else "none"
        goal = -1 if answer in ("none", "unsure") else LABELS.index(answer)
        if answer == "time":
            goal = int(np.argmin(np.abs(starts[i] + 1000 - 50*row["receipt"])))
        expected = dict(rank=row["rank"], policy=kind, arm=arm, h=h, c=c, swap=int(swap),
                        receipt=row["receipt"], band=row["band"], ready=row["adopted"],
                        answer=answer, goal=goal)
        require(all(ep[k] == v for k, v in expected.items()), "Invalid branch identity or decision")
        acts = list(map(int, ep["actions"]))
        _check(ep, acts)
        committed = False
        for t, actual in enumerate(acts):
            req = goal if goal >= 0 and t >= row["adopted"] else 0
            head = direction[i, req] if req < 2 else req
            prop = int(scores[t, j, head].argmax())
            cmd = (0 if committed or req == 2 else 4 if req == 3 else 0 if prop == 4 else prop)
            veto = False
            if t < min(row["receipt"], 5) and cmd in (1, 2):
                if kind == "p3":
                    veto = t < 3
                else:
                    require(t in estimates, "Missing movement estimates")
                    left, right = estimates[t][j-16]
                    veto = right > left
            require((int(ep["proposals"][t]), int(ep["guarded"][t]), int(ep["veto"][t]))
                    == (prop, cmd, int(veto)), "Invalid proposal, guarded command or veto")
            committed |= actual in (3, 4)


def token_count(processor, text):
    from openskydive.revision_memory.language_run import CONTEXT
    from openskydive.revision_memory.time_worker import SYSTEM, PROMPT_FORMAT
    prompt = processor.apply_chat_template(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": PROMPT_FORMAT.format(context=CONTEXT, text=text)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return len(processor.tokenizer(prompt, add_special_tokens=False).input_ids)


def recover(source, inventory, model):
    from transformers import AutoProcessor
    from openskydive.tempo.live import timing
    require(audit.sha(inventory) == INVENTORY and capture(source) == audit.load(inventory),
            "Recovery inventory changed")
    require(audit.sha(source/"lock.json") == LOCK and audit.sha(source/"seal.json") == SEAL,
            "Registration changed")
    audit.check_registration(source, model)
    items, _ = audit.unlocked(source, keys=False)
    counts = Counter((v["receipt"], v["band"]) for v in items)
    require(counts == {p: 12 for p in product(RECEIPTS, range(3))}, "Schedule is unbalanced")
    proc = AutoProcessor.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    vocab = proc.tokenizer.get_vocab()
    cutoff = audit.load(audit.INTENT/"manifest.json")["cutoff"]
    hashes, rows = {}, []
    for rank, item in enumerate(items):
        path = source/"live"/f"{rank:03}.json.gz"
        data = path.read_bytes()
        hashes[path.name] = hashlib.sha256(data).hexdigest()
        row = read_payload(data)
        try:
            require(row["rank"] == rank and all(row[k] == item[k] for k in ("id", "receipt", "band")),
                    "Message order or schedule mismatch")
            check_clock(row)
            check_language(row, item["text"], cutoff, vocab, token_count(proc, item["text"]))
            check_actions(row)
        except Exception as exc:
            raise ValueError(f"Foreground record {rank} failed verification") from exc
        rows.append(row)
    require(capture(source) == audit.load(inventory), "Changed during recovery")
    return dict(schema="tempo.recovered.v1", inventory_sha256=INVENTORY, lock_sha256=LOCK, seal_sha256=SEAL,
                recovery="Derived after interruption, before unsealing. No language model rerun.",
                worker=None, load_s=None, warmup_s=None, elapsed_s=None, exit_status=None,
                hashes=hashes, first=timing(rows[:1]), steady=timing(rows[1:]), **timing(rows))


def score_recovered(source, inventory, report, digest, out):
    """Separate, explicit unblinding step. Never synthesize a worker status."""
    from openskydive.tempo import judge_replay, score_language, score_summary
    require(audit.sha(report) == digest, "Recovery report changed")
    meta = audit.load(report)
    require(meta["schema"] == "tempo.recovered.v1" and meta["calls"] == N
            and meta["inventory_sha256"] == INVENTORY and audit.sha(inventory) == INVENTORY
            and capture(source) == audit.load(inventory), "Wrong source files or inventory")
    audit.check_registration(source)
    items, deck = audit.unlocked(source, keys=False)
    paths = [source/"live"/f"{i:03}.json.gz" for i in range(N)]
    require(meta["hashes"] == {p.name: audit.sha(p) for p in paths}, "Original files changed")
    key = source/"labels.json"
    require(audit.sha(key) == audit.load(source/"seal.json")["labels"], "Answer file changed")
    labels = audit.load(key)
    for v, label in zip(items, labels, strict=True):
        require(v["id"] == label["id"], "Mismatched label order")
        v.update(label)
    require(Counter(v["truth"] for v in items) == audit.COUNTS, "Wrong class balance")
    out.mkdir(parents=True, exist_ok=False)
    audit.save(out/"origin.json", dict(recovery_sha256=digest, inventory_sha256=INVENTORY,
                                      labels_sha256=audit.sha(key), source_tsv_sha256=audit.sha(source/"source.tsv")))
    score_language.summarize([read_payload(p.read_bytes()) for p in paths], items, deck, out/"language")
    weights = [audit.PACE/f"{s}.npz" for s in audit.SEEDS]
    judge_replay.run(out/"replay", items, deck, paths, weights)
    score_summary.run(out/"replay", out/"summary", labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "recover", "score"))
    parser.add_argument("source", type=Path)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--report-sha256")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    for p in (args.inventory, args.report, args.out):
        if p is not None:
            require(not p.resolve().is_relative_to(source), "Keep outputs separate from originals")
    if args.mode == "capture":
        audit.save(args.inventory, capture(source))
        print("inventory sha256", audit.sha(args.inventory))
        return
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(args.report is not None, "Supply --report")
    if args.mode == "recover":
        require(args.model is not None, "Supply --model to check model files and tokenization")
        result = recover(source, args.inventory, args.model)
        audit.save(args.report, result)
        print("recovery sha256", audit.sha(args.report))
        print(json.dumps({k: v for k, v in result.items() if k not in ("hashes", "first", "steady")}))
    else:
        require(args.out and args.report_sha256 and args.model is None, "Supply --out and --report-sha256")
        score_recovered(source, args.inventory, args.report, args.report_sha256, args.out)


if __name__ == "__main__":
    main()
