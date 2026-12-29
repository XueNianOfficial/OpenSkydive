"""Offline preflight for a single pinned NLI checkpoint; no navigation data."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time

MODEL_REVISION = "b5113eb38ab63efdd7f280f8c144ea8b13f978ce"
MANIFEST = {
    "LICENSE": (1035, "655d75c66aadf109f3e3fe6175810c977e642a027f1dcf227463a0ccb3873d2a"),
    "README.md": (11885, "0784c14bc6eb570eaba78dc8c6bb3c437e88e38dbf064e98023f28ff19397205"),
    "added_tokens.json": (23, "fb697283833d25e2c711f1bc37730ecd8b20f4bd5f015db1d84aefe0adc9155a"),
    "config.json": (1093, "bc7b85f164a17c1b007d87fb99d3676f4a4d2e6511d2288dd3f5334dc0f34e6b"),
    "special_tokens_map.json": (173, "311de3f4eed9d76a43bf0d71f10e62e086ca65ccce9f15d5da0d2098bf519ecc"),
    "tokenizer_config.json": (467, "25e9f84c6b43da7bff43a0aee8eeee2c8a39d246823d8464b9275ef704eab42f"),
    "tokenizer.json": (16316151, "e23095eb61ba944c7be3a5d3e8ec19e37ce7ced0daa03550bde03e83c21b3f8a"),
    "model.safetensors": (557652046, "7c8e29f1115986d032e92b0fbaa0bdef1062a46f658b08705f237c05014a8541"),
}
LABELS = {0: "entailment", 1: "neutral", 2: "contradiction"}
PREMISE = "蓝色袋子里有两枚铜币，桌面上没有钥匙。"
CONTROLS = (
    (PREMISE, "蓝色袋子里有两枚铜币。", 0),
    (PREMISE, "蓝色袋子的价格是十元。", 1),
    (PREMISE, "蓝色袋子里没有铜币。", 2),
)
PERMUTATION = (2, 0, 1)
LOGIT_TOLERANCE = 1e-4
LOAD_SENTENCE = "四季轮流变化，窗外的树枝随着微风轻轻摆动。"
LOAD_HYPOTHESIS = "这段文字提到树枝。"
TOKEN_CAP = 256
RSS_CAP = 6 * 1024**3
WALL_CAP = 900
THREADS = 4


def loading_info_lists(raw):
    return {
        k: sorted(str(v) for v in (raw.get(k) or []))
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    }


def strict_argmax(values):
    v = list(values)
    maximum = max(v)
    return v.index(maximum) if v.count(maximum) == 1 else None


def verify_resources(directory):
    if set(p.name for p in directory.iterdir()) != set(MANIFEST):
        raise ValueError("Unexpected model-directory file scope")
    for name, (size, expected) in MANIFEST.items():
        p = directory / name
        if not p.is_file() or p.is_symlink() or p.stat().st_size != size:
            raise ValueError(f"Resource type/size mismatch: {name}")
        with p.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Resource digest mismatch: {name}")
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    tok_config = json.loads((directory / "tokenizer_config.json").read_text(encoding="utf-8"))
    if (config.get("architectures") != ["DebertaV2ForSequenceClassification"]
            or config.get("id2label") != {str(k): v for k, v in LABELS.items()}
            or config.get("auto_map") or tok_config.get("auto_map")):
        raise ValueError("Unexpected fixed config/labels or remote code")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--run-fixed-controls", action="store_true", required=True)
    args = parser.parse_args()
    model_dir = args.model_dir.resolve(strict=True)
    report_path = args.report.resolve()
    if report_path.exists() or model_dir in report_path.parents:
        raise ValueError("Report must be a new path outside the exact resource cache")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    # Make the previous logger failure impossible before any model import.
    assert json.loads(json.dumps(loading_info_lists(
        {"missing_keys": set(), "unexpected_keys": {"b", "a"}}
    )))["unexpected_keys"] == ["a", "b"]
    assert strict_argmax([1.0, 1.0, 0.0]) is None
    assert strict_argmax([1.0, 0.0, 0.0]) == 0
    for k, v in {
        "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": str(THREADS),
        "MKL_NUM_THREADS": str(THREADS), "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HOME": str(report_path.parent / "hf_offline"),
        "TOKENIZERS_PARALLELISM": "false", "PYTHONDONTWRITEBYTECODE": "1",
    }.items():
        os.environ[k] = v
    t0 = time.monotonic()
    verify_resources(model_dir)
    import psutil
    proc = psutil.Process()
    done = threading.Event()
    rss_peak = [proc.memory_info().rss]

    def monitor():
        while not done.wait(0.05):
            rss = proc.memory_info().rss
            rss_peak[0] = max(rss_peak[0], rss)
            if rss >= RSS_CAP or time.monotonic() - t0 > WALL_CAP:
                print("PREFLIGHT HARD STOP resource cap", rss, flush=True)
                os._exit(75)

    threading.Thread(target=monitor, daemon=True).start()
    result = {
        "revision": MODEL_REVISION,
        "resource_manifest": {k: {"bytes": v[0], "sha256": v[1]} for k, v in MANIFEST.items()},
        "formal_pilot_pairs_scored": 0, "commit_authorized": False,
        "cpu_threads": THREADS, "rss_cap_bytes": RSS_CAP, "wall_cap_seconds": WALL_CAP,
    }

    def finish(status, reason):
        result.update(status=status, reason=reason,
                      sampled_peak_rss_bytes=rss_peak[0], elapsed_seconds=time.monotonic() - t0)
        done.set()
        serialized = json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False)
        print(serialized, flush=True)
        with report_path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(serialized + "\n")
        return 0 if status == "preflight_pass" else 2

    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        torch.set_num_threads(THREADS)
        torch.set_num_interop_threads(1)
        t_load = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir), use_fast=True, local_files_only=True, trust_remote_code=False)
        if not tokenizer.is_fast:
            raise ValueError("Expected fixed fast tokenizer")
        model, raw_info = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), dtype=torch.float32, use_safetensors=True,
            local_files_only=True, trust_remote_code=False, output_loading_info=True)
        model = model.to("cpu").eval()
        info = loading_info_lists(raw_info)
        if (any(info.values()) or model.training or model.config.id2label != LABELS
                or not all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters())):
            raise ValueError("Unexpected model parameters/config/load report")
        result.update(model_class=type(model).__name__, tokenizer_class=type(tokenizer).__name__,
                      fast_tokenizer=True, padding_side=str(tokenizer.padding_side),
                      id2label={str(k): v for k, v in LABELS.items()},
                      model_training=bool(model.training), device="cpu", dtype="float32",
                      actual_threads=int(torch.get_num_threads()),
                      interop_threads=int(torch.get_num_interop_threads()),
                      model_parameter_count=sum(p.numel() for p in model.parameters()),
                      weight_loading_info=info, load_seconds=time.perf_counter() - t_load)

        def score(pairs, capture_tokens=False):
            start = time.perf_counter()
            plain = tokenizer([p[0] for p in pairs], [p[1] for p in pairs],
                              add_special_tokens=True, truncation=False, padding=False)
            lengths = [len(ids) for ids in plain["input_ids"]]
            if max(lengths) > TOKEN_CAP:
                raise ValueError("Token cap exceeded without truncation")
            batch = tokenizer.pad(plain, padding=True, return_tensors="pt")
            before = time.perf_counter()
            with torch.inference_mode():
                logits = model(**{k: v.to("cpu") for k, v in batch.items()}).logits
                probs = logits.softmax(-1)
            stop = time.perf_counter()
            if (tuple(logits.shape) != (len(pairs), 3)
                    or not torch.isfinite(logits).all() or not torch.isfinite(probs).all()):
                raise ValueError("Unexpected or nonfinite scores")
            rows = {
                "logits": logits.detach().cpu().tolist(),
                "probabilities": probs.detach().cpu().tolist(),
                "tokens_per_pair": lengths, "tokenization_seconds": before - start,
                "forward_seconds": stop - before, "total_seconds": stop - start,
            }
            if capture_tokens:
                rows["input_keys"] = list(batch)
                rows["input_ids"] = batch["input_ids"].tolist()
                rows["attention_mask"] = batch["attention_mask"].tolist()
                if "token_type_ids" in batch:
                    rows["token_type_ids"] = batch["token_type_ids"].tolist()
                rows["tokens"] = [tokenizer.convert_ids_to_tokens(ids) for ids in rows["input_ids"]]
            return rows

        pairs = [(a, b) for a, b, _ in CONTROLS]
        rows = score(pairs, capture_tokens=True)
        pred = [strict_argmax(row) for row in rows["logits"]]
        result.update(control_pairs=[{"premise": a, "hypothesis": b, "expected": c}
                                     for a, b, c in CONTROLS],
                      control_scores=rows, control_argmax=pred)
        for i, (logits, probs, label) in enumerate(zip(rows["logits"], rows["probabilities"], pred)):
            print("CONTROL", i + 1, "expected", LABELS[CONTROLS[i][2]],
                  "logits", logits, "softmax", probs,
                  "argmax", LABELS.get(label, "tie"), flush=True)
        if pred != [c for _, _, c in CONTROLS]:
            return finish("rejected", "3/3 strict elementary semantic sanity failed")

        permuted = score([pairs[i] for i in PERMUTATION])
        restored = [permuted["logits"][PERMUTATION.index(i)] for i in range(len(pairs))]
        max_delta = max(abs(a - b) for x, y in zip(rows["logits"], restored) for a, b in zip(x, y))
        restored_pred = [strict_argmax(row) for row in restored]
        result.update(permutation=list(PERMUTATION), permutation_scores=permuted,
                      restored_argmax=restored_pred, max_logit_delta=max_delta)
        print("PERMUTATION max logit delta", max_delta, "argmax", restored_pred, flush=True)
        if max_delta > LOGIT_TOLERANCE or restored_pred != pred:
            return finish("rejected", "fixed numerical batch order sanity failed")

        premise = LOAD_SENTENCE
        while len(tokenizer(premise + LOAD_SENTENCE, LOAD_HYPOTHESIS,
                            add_special_tokens=True, truncation=False)["input_ids"]) <= TOKEN_CAP:
            premise += LOAD_SENTENCE
        length = len(tokenizer(premise, LOAD_HYPOTHESIS,
                               add_special_tokens=True, truncation=False)["input_ids"])
        if not 128 < length <= TOKEN_CAP:
            raise ValueError("Load diagnostic token length outside predeclared range")
        pair = (premise, LOAD_HYPOTHESIS)
        score([pair])  # fixed single-pair warm-up, no semantic comparison
        bench = {}
        for batch_size in (1, 8):
            times = [score([pair] * batch_size) for _ in range(3)]
            totals = [x["total_seconds"] for x in times]
            bench[str(batch_size)] = {
                "pairs_per_batch": batch_size, "tokens_per_pair": length,
                "tokenization_seconds": [x["tokenization_seconds"] for x in times],
                "forward_seconds": [x["forward_seconds"] for x in times],
                "total_seconds": totals, "median_total": statistics.median(totals),
                "max_total": max(totals),
            }
        projection = time.monotonic() - t0 + 2 * 51 * bench["8"]["max_total"] + 30
        result.update(resource_bench=bench, conservative_pilot_seconds_projection=projection)
        print("RESOURCE DIAGNOSTIC", bench, "projection_seconds", projection, flush=True)
        if projection > WALL_CAP or rss_peak[0] >= RSS_CAP:
            return finish("rejected", "predeclared CPU budget feasibility failed")
        return finish("preflight_pass", "all predeclared non-task and resource gates passed")
    except Exception as e:
        # A technical problem is not semantic success, and does not invite retries.
        print("PREFLIGHT TECHNICAL STOP", type(e).__name__, str(e), flush=True)
        result["error_type"] = type(e).__name__
        return finish("blocked", "technical preflight error")


if __name__ == "__main__":
    sys.exit(main())
