"""Recheck the registered corpus, model hashes, prompt positions and graph capacity on CPU."""

from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
from time import perf_counter

from ..revision_memory.language_run import CONTEXT
from ..revision_memory.time_worker import PROMPT_FORMAT, SYSTEM
from ..tempo.intent_data import SPLITS
from .backbone import REWRITE, encode
from .cache import PREFIX_WIDTH, fallback_reason
from .train_data import OUT, ROOT, check_policies, load_corpus
from .train_store import model_ids, write_json


def audit(model, corpus):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_HUB_KERNELS="0",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    from transformers import AutoProcessor

    check_policies()
    if REWRITE not in (ROOT / "research/SPEECH_PROBE_PROTOCOL.zh-CN.md").read_text(encoding="utf8"):
        raise ValueError("Mismatch in the registered rewrite")
    start = perf_counter()
    signature = model_ids(model)
    proc = AutoProcessor.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    prefix = encode(proc, "暂时按住。").ids[:PREFIX_WIDTH]
    summary = dict(model_sha256=signature, splits={})
    for split in SPLITS:
        lengths = []
        reasons, suffixes = Counter(), Counter()
        for row in load_corpus(corpus, split):
            p = encode(proc, row.text)
            messages = [dict(role="system", content=SYSTEM),
                        dict(role="user", content=PROMPT_FORMAT.format(context=CONTEXT, text=row.text))]
            actual = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            baseline = proc.tokenizer(actual, return_tensors="pt", add_special_tokens=False).input_ids
            if tuple(baseline[0].tolist()) != p.ids:
                raise RuntimeError("Offset-based tokenization changed the T1 prompt")
            reasons[fallback_reason(p, prefix) or "ok"] += 1
            lengths.append(len(p.ids))
            suffixes[len(p.ids)-p.user_end-1] += 1
        summary["splits"][split] = dict(length_range=[min(lengths), max(lengths)],
                                        suffixes=dict(suffixes), eligibility=dict(reasons),
                                        original_prompt_verified=len(lengths))
    summary["seconds"] = perf_counter()-start
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=OUT / "corpus")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Provide a fresh token audit path")
    write_json(args.out, audit(args.model, args.corpus))
