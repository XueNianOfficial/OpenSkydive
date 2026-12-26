"""Prepare hash-frozen inputs or score a vetted independent 48-source pilot once."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

from pretrained_nli_pilot_protocol import canonical_bytes, digest, metrics, prepare
from preflight_duplex_mdeberta_nli import (
    LABELS, MANIFEST, MODEL_REVISION, RSS_CAP, THREADS, TOKEN_CAP, WALL_CAP,
    loading_info_lists, verify_resources,
)

FREEZE_SCHEMA = "openskydive.mdeberta-nli-pilot-freeze.v1"
PREFLIGHT_REPORT_SHA = "9516f53ca9ae11845d2f0803be6a294ec40c6a9c75b10ec24efad89bc1b8dbf8"
BATCH_SIZE = 8


def read_json(path):
    def pairs_hook(rows):
        d = {}
        for key, value in rows:
            if key in d:
                raise ValueError("Duplicate JSON key")
            d[key] = value
        return d

    def reject_constant(value):
        raise ValueError("Nonfinite JSON constant")

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs_hook,
                      parse_constant=reject_constant)


def write_new_json(path, value):
    data = canonical_bytes(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def freeze_manifest(prepared):
    return {"schema": FREEZE_SCHEMA, "hashes": prepared["hashes"],
            "sources": len(prepared["indexed"]),
            "mothers": len({r["mother"] for r in prepared["indexed"].values()}),
            "lists": len(prepared["lists"]), "unique_pairs": len(prepared["pairs"]),
            "hard_strata": prepared["hard_strata"], "pilot_generated_by_developer": False}


def prepare_inputs(raw_path, candidates_path):
    return prepare(read_json(raw_path), read_json(candidates_path))


def prepare_only(args):
    ready = prepare_inputs(args.raw, args.candidates)
    manifest = freeze_manifest(ready)
    sha = write_new_json(args.out.resolve(), manifest)
    print(json.dumps({"freeze_manifest_sha256": sha, **manifest}, sort_keys=True), flush=True)
    return 0


def score_once(args):
    start = time.monotonic()
    prepared = prepare_inputs(args.raw, args.candidates)
    frozen = freeze_manifest(prepared)
    if read_json(args.frozen_manifest) != frozen:
        raise ValueError("Frozen raw/candidate/list/pair/payload manifest mismatch")
    model_dir = args.model_dir.resolve(strict=True)
    report_path = args.report.resolve()
    if report_path.exists() or model_dir in report_path.parents:
        raise ValueError("Report must be new and outside exact model cache")
    runtime = model_dir.parent / (model_dir.name + "_runtime")
    preflight = runtime / "preflight_once.json"
    with preflight.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != PREFLIGHT_REPORT_SHA:
            raise ValueError("Independent preflight report not the frozen approved result")
    marker = runtime / ("pilot_" + prepared["hashes"]["payload"] + ".started.json")
    if marker.exists():
        raise ValueError("This frozen pilot payload has already started; no repeat scoring")
    verify_resources(model_dir)
    for k, v in {
        "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": str(THREADS),
        "MKL_NUM_THREADS": str(THREADS), "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HOME": str(runtime / "hf_offline"),
        "TOKENIZERS_PARALLELISM": "false", "PYTHONDONTWRITEBYTECODE": "1",
    }.items():
        os.environ[k] = v
    import psutil
    proc = psutil.Process()
    done = threading.Event()
    peak = [proc.memory_info().rss]

    def monitor():
        while not done.wait(0.05):
            rss = proc.memory_info().rss
            peak[0] = max(peak[0], rss)
            if rss >= RSS_CAP or time.monotonic() - start > WALL_CAP:
                print("PILOT HARD STOP resource cap; started marker if inference began remains", flush=True)
                os._exit(75)

    threading.Thread(target=monitor, daemon=True).start()
    scored = []
    result = {"freeze": frozen, "preflight_report_sha256": PREFLIGHT_REPORT_SHA,
              "model_revision": MODEL_REVISION, "model_weights_sha256": MANIFEST["model.safetensors"][1],
              "threshold_selected": False, "commit_authorized": False}

    def finish(status, reason):
        done.set()
        result.update(status=status, reason=reason, scored_unique_pairs=len(scored),
                      elapsed_seconds=time.monotonic() - start, sampled_peak_rss_bytes=peak[0],
                      inference_started=marker.exists())
        report_sha = write_new_json(report_path, result)
        summary = {"status": status, "reason": reason, "report_sha256": report_sha,
                   "scored_unique_pairs": len(scored), "hashes": frozen["hashes"],
                   "commit_authorized": False}
        if "metrics" in result:
            summary["metrics"] = result["metrics"]
        print(json.dumps(summary, sort_keys=True, ensure_ascii=False, allow_nan=False), flush=True)
        return 0 if status == "evaluated_once" else 2

    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        torch.set_num_threads(THREADS)
        torch.set_num_interop_threads(1)
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir), use_fast=True, local_files_only=True, trust_remote_code=False)
        if not tokenizer.is_fast:
            raise ValueError("Expected frozen fast tokenizer")
        payload = prepared["payload"]
        # No gold, label, candidate tag, context category or source identity is passed to the model.
        encoded = tokenizer([p["premise"] for p in payload], [p["hypothesis"] for p in payload],
                            add_special_tokens=True, truncation=False, padding=False)
        lengths = [len(ids) for ids in encoded["input_ids"]]
        result["token_lengths"] = {"max": max(lengths), "min": min(lengths),
                                   "over_cap": sum(v > TOKEN_CAP for v in lengths)}
        if result["token_lengths"]["over_cap"]:
            # No subset scoring, truncation, source removal or marker/weight load.
            return finish("pilot_insufficient", "full untruncated pair exceeds frozen token cap")

        model, raw_info = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), dtype=torch.float32, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, output_loading_info=True)
        model = model.to("cpu").eval()
        info = loading_info_lists(raw_info)
        if (any(info.values()) or model.training or model.config.id2label != LABELS
                or not all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters())):
            raise ValueError("Model/config/load report mismatch")
        result.update(cpu_threads=int(torch.get_num_threads()), interop_threads=int(torch.get_num_interop_threads()),
                      device="cpu", dtype="float32", weight_loading_info=info, batch_size=BATCH_SIZE,
                      tokenizer_class=type(tokenizer).__name__, model_class=type(model).__name__)
        # Exclusive, payload-keyed marker immediately before the first model forward.
        marker_sha = write_new_json(marker, {"payload_sha256": frozen["hashes"]["payload"],
                                             "freeze": frozen, "model_revision": MODEL_REVISION,
                                             "planned_pairs": len(payload)})
        result["start_marker_sha256"] = marker_sha
        batch_times = []
        for a in range(0, len(payload), BATCH_SIZE):
            b = min(a + BATCH_SIZE, len(payload))
            tb = time.perf_counter()
            features = [{k: v[i] for k, v in encoded.items()} for i in range(a, b)]
            batch = tokenizer.pad(features, padding=True, return_tensors="pt")
            with torch.inference_mode():
                logits = model(**{k: v.to("cpu") for k, v in batch.items()}).logits
                prob = logits.softmax(-1)
            if (tuple(logits.shape) != (b - a, 3) or not torch.isfinite(logits).all()
                    or not torch.isfinite(prob).all()):
                raise ValueError("Nonfinite/incompatible pilot score")
            scored.extend({"id": payload[i]["id"], "logits": x, "probabilities": y}
                          for i, x, y in zip(range(a, b), logits.tolist(), prob.tolist()))
            batch_times.append(time.perf_counter() - tb)
        if len(scored) != len(payload) or len(batch_times) != 51:
            raise ValueError("One-pass cardinality mismatch")
        result["metrics"] = metrics(prepared, scored)
        result["score_tuples_sha256"] = digest(scored)
        result["scores"] = scored
        result["batch_seconds"] = batch_times
        return finish("evaluated_once", "all frozen unique pairs scored once; no deployment threshold")
    except Exception as exc:
        # Do not expose raw source text via exception messages or retry a partly scored payload.
        result["error_type"] = type(exc).__name__
        if marker.exists():
            result["partial_scores_sha256"] = digest(scored)
        print("PILOT BLOCKED", type(exc).__name__, "scored", len(scored), flush=True)
        return finish("blocked_after_start" if marker.exists() else "blocked_before_start",
                      "technical failure; do not rescore a started payload")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("prepare", "score-once"):
        p = sub.add_parser(name)
        p.add_argument("--raw", type=Path, required=True)
        p.add_argument("--candidates", type=Path, required=True)
        if name == "prepare":
            p.add_argument("--out", type=Path, required=True)
        else:
            p.add_argument("--frozen-manifest", type=Path, required=True)
            p.add_argument("--model-dir", type=Path, required=True)
            p.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        return prepare_only(args)
    return score_once(args)


if __name__ == "__main__":
    sys.exit(main())
