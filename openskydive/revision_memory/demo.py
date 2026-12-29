"""Build a standalone browser replay from fresh dev scenes and frozen CPU checkpoints."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .replay import DEV_SEEDS, Models, build_replay, example, record_memory
from .train_memory import ROOT

HERE = Path(__file__).resolve().parent
MARKER = "<!-- OpenSkydive local replay -->"
def examples(variant):
    # Deliberately seek adjacency by public generation settings, never test success.
    same = 47
    for k in DEV_SEEDS:
        p = example(k, 3, variant)
        if p.evidence[0][-1]+1 == p.evidence[1][0]:
            same = k
            break
    return ((32, 1), (35, 2), (34, 0), (same, 3))


def render(bundle):
    template = (HERE/"replay.html").read_text(encoding="utf-8")
    if MARKER not in template or template.count("__REPLAY_DATA__") != 1:
        raise ValueError("Missing replay template")
    payload = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return template.replace("__REPLAY_DATA__", payload.replace("<", "\\u003c"))


def list_examples(models):
    for seed in DEV_SEEDS:
        p = example(seed, 1, models.variant)
        variants = {}
        for method in ("learned", "additive"):
            summary, logits = record_memory(p, models, method)
            variants[method] = (summary["stream"][-1]["keep"], np.argmax(logits, axis=-1).tolist())
        print(seed, p.evidence, "lag", p.lag, "swap", p.swap_tick, "gate", p.gate_tick, variants)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("mixed", "single", "repeat"), default="mixed")
    ap.add_argument("--pair", type=int, choices=range(3), default=0)
    ap.add_argument("--seed", type=int, choices=DEV_SEEDS, help="One dev scene with all four histories")
    ap.add_argument("--list-examples", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT/"artifacts"/"demo"/"index.html")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    models = Models(args.variant, args.pair)
    if args.list_examples:
        list_examples(models)
        return
    cases = [(args.seed, h) for h in range(4)] if args.seed is not None else examples(args.variant)
    if args.out.suffix.lower() != ".html":
        ap.error("Expected an HTML path")
    if args.out.exists() and MARKER not in args.out.read_text(encoding="utf-8")[:512]:
        ap.error("Refusing to overwrite a different file")
    bundle = build_replay(models, cases)
    page = render(bundle)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(page, encoding="utf-8")
    print(args.out, args.out.stat().st_size, "bytes", len(bundle["images"]), "unique rasters")
    for c in bundle["cases"]:
        for method, w in c["writers"].items():
            ok = sum(b["verdict"]["success"] for b in w["branches"])
            print(c["seed"], c["history"], method, "stored", w["stream"][-1]["keep"],
                  "covered", w["covered"], "branches", ok, "/", len(w["branches"]))


if __name__ == "__main__":
    main()
