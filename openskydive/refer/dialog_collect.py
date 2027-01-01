"""Record one first-turn read and one potential response read per unlabelled pair."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
from pathlib import Path
from time import perf_counter_ns
import unicodedata

import torch

from ..revision_memory.time_worker import LABELS, PROMPT_SHA
from ..tempo.intent import ARMS, MAX_LENGTH, TRAINED, IntentGuard
from ..tempo.intent_data import identity
from . import dialog_journal as journal
from .dialog import REPLY_LABELS
from .dialog_worker import (
    FIRST_CONTEXT_SHA, QUESTION, REPLY_PROMPT_SHA, WARMUP, DialogueProcess,
)

VERSION = "refer-dialog-v2"
N_PAIRS = 96
REGISTERED_GUARD = "9eea2a2bc0e0995425f5ad5687306eb42585699985eb5690f33503beda1aed7c"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _keys(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate key in dialog input")
    return data


def _utterance(s):
    return (isinstance(s, str) and bool(identity(s)) and len(s) <= MAX_LENGTH
            and "<|" not in s and "|>" not in s
            and not any(unicodedata.category(c).startswith("C") for c in s))


def read_items(path, *, mock=False):
    source = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_keys)
    if not isinstance(source, dict) or set(source) != {"items"}:
        raise ValueError("Expected only a list named items")
    rows = source["items"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= N_PAIRS or (not mock and len(rows) != N_PAIRS):
        raise ValueError("Unexpected number of dialog input pairs")
    ids, firsts = set(), set()
    warm = {identity(text) for pair in WARMUP for text in pair}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"id", "first", "reply"}:
            raise ValueError("Only an opaque id, first and reply are permitted")
        key = row["id"]
        if not isinstance(key, str) or not key.strip() or not key.isprintable() or len(key) > 128 or key in ids:
            raise ValueError("Invalid or duplicate dialog id")
        if not all(_utterance(row[k]) for k in ("first", "reply")):
            raise ValueError("Invalid dialog input")
        first, reply = identity(row["first"]), identity(row["reply"])
        if first in firsts or first in warm or reply in warm:
            raise ValueError("Duplicate first utterance or warmup overlap")
        firsts.add(first)
        ids.add(key)
    return rows


def model_files(home):
    """Fingerprint the exact offline model files before measuring, outside decision time."""
    home = Path(home).resolve(strict=True)
    files = [p for p in home.iterdir() if p.is_file() and (
        p.suffix in (".safetensors", ".json", ".jinja") or p.name == "merges.txt")]
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("Missing local weights")
    return {p.name: sha(p) for p in sorted(files)}


def _candidate(answer, labels, prompt_sha):
    scores = answer["logits"]
    if (answer["prompt_sha256"] != prompt_sha or len(scores) != len(labels)
            or not all(math.isfinite(value) for value in scores)
            or answer["prediction"] != labels[scores.index(max(scores))]):
        raise ValueError("Incompatible recorded candidate scores or prompt")


def _stamp(answer, received, submitted, ready):
    return dict(answer, received_ns=received, submitted_ns=submitted, ready_ns=ready,
                elapsed_ns=ready - received)


def _first(worker, guard, first_text):
    received = perf_counter_ns()
    future = worker.request_first(first_text)
    submitted = perf_counter_ns()
    local = guard.probe(first_text)
    local_ready = perf_counter_ns()
    answer = future.result(timeout=65)
    _candidate(answer, LABELS, PROMPT_SHA)
    audit = guard.explain(local, answer["logits"])
    raw = audit["decisions"]["raw"]
    agree = audit["decisions"]["agree"]
    ready = perf_counter_ns()
    first = _stamp(answer, received, submitted, ready)
    first.update(raw=raw, agree=agree, probe=local, probe_done_ns=local_ready, **audit)

    return first


def _reply(worker, first_text, reply_text):
    received = perf_counter_ns()
    future = worker.request_reply(first_text, reply_text)
    submitted = perf_counter_ns()
    answer = future.result(timeout=65)
    _candidate(answer, REPLY_LABELS, REPLY_PROMPT_SHA)
    ready = perf_counter_ns()
    return _stamp(answer, received, submitted, ready)


def measure_pair(worker, guard, first_text, reply_text):
    """The first read sees only the first sentence, never the potential answer."""
    return _first(worker, guard, first_text), _reply(worker, first_text, reply_text)


def _verify_pair(row, serial, mock, *, split_clock=False):
    if set(row) != {"id", "first", "reply"}:
        raise ValueError("Malformed pair")
    first, reply = row["first"], row["reply"]
    _candidate(first, LABELS, PROMPT_SHA)
    _candidate(reply, REPLY_LABELS, REPLY_PROMPT_SHA)
    for j, r in enumerate((first, reply)):
        if not (all(type(r[k]) is int for k in ("serial", "input_tokens", "raw_token_id", "received_ns",
                                                  "submitted_ns", "ready_ns", "worker_start_ns", "worker_done_ns",
                                                  "host_ready_ns", "elapsed_ns"))
                and r["serial"] == serial + j
                and r["received_ns"] <= r["submitted_ns"] <= r["ready_ns"]
                and r["received_ns"] <= r["worker_start_ns"] <= r["worker_done_ns"]
                <= r["host_ready_ns"] <= r["ready_ns"]
                and r["elapsed_ns"] == r["ready_ns"] - r["received_ns"]
                and (r["input_tokens"] == -1 if mock else 0 < r["input_tokens"] <= 1024)
                and (r["raw_token_id"] == -1 if mock else r["raw_token_id"] >= 0)):
            raise ValueError("Malformed language timing, serial or backend")
    if not (first["submitted_ns"] <= first["probe_done_ns"] <= first["ready_ns"]
            and (split_clock or first["ready_ns"] <= reply["received_ns"])):
        raise ValueError("Invalid foreground order")
    if (set(first["decisions"]) != set(ARMS) or set(first["reasons"]) != set(ARMS)
            or first["prediction"] != first["raw"] or first["decisions"]["raw"] != first["raw"]
            or first["decisions"]["agree"] != first["agree"]
            or first["decisions"]["reject"] != "unsure"
            or not set(first["decisions"].values()) <= {first["raw"], "unsure"}):
        raise ValueError("Guard contract inconsistent")


def _sources():
    here = Path(__file__).parent
    files = [here / s for s in ("dialog.py", "dialog_worker.py", "dialog_collect.py", "dialog_journal.py")]
    files += [here.parent / "revision_memory" / s for s in ("time_worker.py", "language_worker.py", "language_run.py")]
    files.extend(here.parent / "tempo" / s for s in ("intent.py", "intent_data.py"))
    return {p.name: sha(p) for p in files}


def _configuration(source_hash, guard, mock_ms, weights):
    metadata = guard.metadata()
    registered = metadata["manifest_sha256"] == REGISTERED_GUARD
    if mock_ms is None and not registered:
        raise ValueError("Official dialog evaluation requires the registered intent guard")
    return dict(
        version=VERSION, mock=mock_ms is not None, mock_ms=mock_ms,
        first_labels=list(LABELS), reply_labels=list(REPLY_LABELS), question=QUESTION,
        first_prompt_sha256=PROMPT_SHA, context_sha256=FIRST_CONTEXT_SHA,
        reply_prompt_sha256=REPLY_PROMPT_SHA, model_files_sha256=weights,
        source_sha256=_sources(), guard=metadata, registered_guard=registered,
        input_sha256=source_hash, torch_threads=torch.get_num_threads(),
        host=dict(system=platform.system(), architecture=platform.machine(), processor=platform.processor(),
                  logical_cpus=os.cpu_count(), torch=str(torch.__version__), python=platform.python_version()),
    )


def _finalize(input_path, out, items, config, previous=None):
    """Derive the public pair ledger from durable answers, never from a repeated call."""
    receipt = journal.read(out / journal.FILENAME, items)
    sessions = receipt.sessions
    if (config != receipt.config or config["input_sha256"] != sha(input_path)
            or config["source_sha256"] != _sources() or len(receipt.answers) != 2 * len(items)
            or not sessions or (previous is None and sessions[-1]["exitcode"] != 0)):
        raise RuntimeError("Changed sources, inputs, or incomplete measurement")
    split_pairs = [entry["offset"] // 2 for entry in sessions if entry["offset"] % 2]
    records = out / "records.jsonl"
    with records.open("x", encoding="utf8", newline="\n") as dest:
        for i, item in enumerate(items):
            first, reply = receipt.answers[2 * i:2 * i + 2]
            row = dict(id=item["id"], first=first, reply=reply)
            _verify_pair(row, 2 * (i + len(WARMUP)) + 1, config["mock"], split_clock=i in split_pairs)
            dest.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        dest.flush()
        os.fsync(dest.fileno())
    warmup_ns = [row for session in sessions for row in session["warmup_ns"]]
    manifest = dict(
        **config, backend=sessions[-1]["backend"], sessions=sessions, split_pairs=split_pairs,
        evaluated_pairs=len(items), evaluated_calls=2 * len(items),
        warmup_calls=2 * len(warmup_ns), warmup_ns=warmup_ns,
        total_requests=2 * (len(items) + len(warmup_ns)), records_sha256=sha(records),
        journal_sha256=sha(out / journal.FILENAME), recovered=previous is not None,
        previous_requests=len(previous.answers) if previous is not None else 0,
        previous_journal_sha256=hashlib.sha256(previous.data).hexdigest() if previous is not None else None,
    )
    with (out / "manifest.json").open("x", encoding="utf8", newline="\n") as dest:
        json.dump(manifest, dest, ensure_ascii=False, allow_nan=False, indent=2)
        dest.write("\n")
        dest.flush()
        os.fsync(dest.fileno())
    return manifest


def _previous(folder, items):
    folder = Path(folder)
    if (folder / "manifest.json").is_file():
        raise ValueError("This dialog collection already has a manifest")
    return journal.read(folder / journal.FILENAME, items)


def recover(input_path, previous, out):
    """Finish a full journal offline. This does not load a model or run a worker."""
    source_hash = sha(input_path)
    items = read_items(input_path, mock=True)
    prior = _previous(previous, items)
    config = prior.config
    if (config["input_sha256"] != source_hash or config["version"] != VERSION
            or len(prior.answers) != len(items) * 2 or config["source_sha256"] != _sources()):
        raise ValueError("Recovery requires all answers and unchanged sources and inputs")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    with journal.Journal(out / journal.FILENAME, config, prior):
        pass
    return _finalize(input_path, out, items, config, prior)


def collect(input_path, out, *, guard_folder=TRAINED, model_path=None, mock_ms=None, resume_from=None):
    if (model_path is None) == (mock_ms is None):
        raise ValueError("Choose a local model or an explicit CPU mock")
    mock = model_path is None
    source_hash = sha(input_path)
    items = read_items(input_path, mock=mock)
    prior = None if resume_from is None else _previous(resume_from, items)
    offset = len(prior.answers) if prior is not None else 0
    if offset == len(items) * 2:
        raise ValueError("All answers already exist. Use offline recovery.")
    if sha(input_path) != source_hash:
        raise ValueError("Dialog input changed while reading")
    guard = IntentGuard(guard_folder)
    config = _configuration(source_hash, guard, mock_ms, {} if mock else model_files(model_path))
    if prior is not None and config != prior.config:
        raise ValueError("Cannot resume under different inputs, model, source or runtime")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    with journal.Journal(out / journal.FILENAME, config, prior) as log:
        with DialogueProcess(model_path, mock_ms=mock_ms) as worker:
            warmup_ns = []
            for first, reply in WARMUP:
                a, b = measure_pair(worker, guard, first, reply)
                warmup_ns.append([a["elapsed_ns"], b["elapsed_ns"]])
            log.append("session", offset=offset, backend=worker.info, warmup_ns=warmup_ns)
            # Request serials are global version IDs. On recovery, keep evaluating
            # from the first unsent call. Each new process runs its own warmup.
            worker.serial += offset
            for j in range(offset, 2 * len(items)):
                if j == offset or j % 32 == 0:
                    worker.guard()
                item = items[j // 2]
                entry = dict(index=j, id=item["id"], turn=journal.TURNS[j % 2])
                # Both durable writes are outside the measured interval.
                log.append("dispatch", **entry)
                if j % 2 == 0:
                    answer = _first(worker, guard, item["first"])
                else:
                    answer = _reply(worker, item["first"], item["reply"])
                log.append("answer", **entry, answer=answer)
        log.append("closed", exitcode=worker.proc.exitcode, backend=worker.info)
    return _finalize(input_path, out, items, config, prior)


def read_records(folder, *, allow_mock=False, input_path=None, expected_manifest_sha256=None):
    """Validate the collection boundary, with no reread of the sentences by default."""
    folder = Path(folder)
    manifest_path = folder / "manifest.json"
    if expected_manifest_sha256 is not None and sha(manifest_path) != expected_manifest_sha256:
        raise ValueError("Unexpected external manifest checksum")
    manifest = json.loads(manifest_path.read_text(encoding="utf8"), object_pairs_hook=_keys)
    path = folder / "records.jsonl"
    mock = manifest["mock"]
    if mock and not allow_mock:
        raise ValueError("Mock dialog is not an evaluation")
    n = manifest["evaluated_pairs"]
    sessions = manifest["sessions"]
    journal_path = folder / journal.FILENAME
    warmups = 2 * len(WARMUP) * len(sessions)
    if (manifest["version"] != VERSION or sha(path) != manifest["records_sha256"]
            or (journal_path.exists() and sha(journal_path) != manifest["journal_sha256"])
            or not sessions or manifest["backend"] != sessions[-1]["backend"]
            or any(len(x["warmup_ns"]) != len(WARMUP) or x["exitcode"] not in (0, None) for x in sessions)
            or manifest["warmup_ns"] != [v for x in sessions for v in x["warmup_ns"]]
            or manifest["split_pairs"] != [x["offset"] // 2 for x in sessions if x["offset"] % 2]
            or (not manifest["recovered"] and (len(sessions) != 1 or sessions[0]["exitcode"] != 0))
            or manifest["registered_guard"] != (manifest["guard"]["manifest_sha256"] == REGISTERED_GUARD)
            or manifest["backend"]["prompt_sha256"] != PROMPT_SHA
            or manifest["backend"]["reply_prompt_sha256"] != REPLY_PROMPT_SHA
            or manifest["backend"]["context_sha256"] != FIRST_CONTEXT_SHA
            or manifest["first_prompt_sha256"] != PROMPT_SHA or manifest["reply_prompt_sha256"] != REPLY_PROMPT_SHA
            or manifest["context_sha256"] != FIRST_CONTEXT_SHA or manifest["question"] != QUESTION
            or tuple(manifest["first_labels"]) != LABELS or tuple(manifest["reply_labels"]) != REPLY_LABELS
            or manifest["evaluated_calls"] != n * 2 or manifest["warmup_calls"] != warmups
            or manifest["total_requests"] != warmups + 2 * n
            or manifest["backend"]["backend"] != ("mock" if mock else "qwen3.5-4b-bf16")
            or (not mock and (n != N_PAIRS or not manifest["model_files_sha256"] or not manifest["registered_guard"]))
            or (input_path is not None and sha(input_path) != manifest["input_sha256"])):
        raise ValueError("Dialog manifest or output checksum mismatch")
    rows = [json.loads(line, object_pairs_hook=_keys) for line in path.read_text(encoding="utf8").splitlines()]
    if len(rows) != n or len({r["id"] for r in rows}) != n:
        raise ValueError("Wrong dialog count or duplicate id")
    if input_path is not None and [r["id"] for r in rows] != [item["id"] for item in read_items(input_path, mock=mock)]:
        raise ValueError("Dialog input order differs from recorded answers")
    for i, row in enumerate(rows):
        _verify_pair(row, 2 * (i + len(WARMUP)) + 1, mock, split_clock=i in manifest["split_pairs"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--guard", type=Path, default=TRAINED)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--model", type=Path)
    backend.add_argument("--mock-ms", type=float)
    backend.add_argument("--recover", type=Path, help="Offline recovery from all saved responses")
    parser.add_argument("--resume-from", type=Path, help="Continue an interrupted prefix in a new output")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.recover is not None:
        if args.resume_from is not None:
            parser.error("Use either offline recovery or a resumed measurement")
        meta = recover(args.input, args.recover, args.out)
    else:
        meta = collect(args.input, args.out, guard_folder=args.guard, model_path=args.model, mock_ms=args.mock_ms,
                       resume_from=args.resume_from)
    read_records(args.out, input_path=args.input, allow_mock=meta["mock"])
    summary = {key: meta[key] for key in (
        "mock", "evaluated_pairs", "evaluated_calls", "warmup_calls", "registered_guard", "records_sha256",
        "recovered", "previous_requests", "journal_sha256",
    )}
    summary["manifest_sha256"] = sha(args.out / "manifest.json")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
