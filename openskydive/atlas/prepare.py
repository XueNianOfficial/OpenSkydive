"""Generate plans once for a reproducible replay, store held-out embeddings separately."""

import json
from time import perf_counter

import torch

from . import NAMES, OUT, ROOT
from .scenarios import PLANS, UPDATES
from .semantic import VISUAL_PREFIX, Qwen, fit_strings, parse


def batch(q, texts):
    return torch.cat([q.text(texts[i : i + 12]) for i in range(0, len(texts), 12)])


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    q = Qwen()
    desc = q.text(list(NAMES), VISUAL_PREFIX)
    data = fit_strings()
    x = batch(q, [v for v, _ in data])
    torch.save(
        {"names": desc, "train": x, "target": torch.tensor([k for _, k in data])},
        OUT / "text.pt",
    )
    torch.save(batch(q, [m for m, _ in UPDATES]), OUT / "eval_text.pt")
    print("features", desc.shape, flush=True)
    results = []
    for i in range(0, len(PLANS), 6):
        rows = PLANS[i : i + 6]
        t = perf_counter()
        plans = q.generate([v for v, _ in rows])
        elapsed = 1000 * (perf_counter() - t)
        print("batch ms", elapsed, plans)
        for (s, expected), raw in zip(rows, plans):
            try:
                plan = parse(raw) or "-"
            except ValueError:
                plan = None
            results.append(
                {
                    "instruction": s,
                    "raw": raw,
                    "expected": expected,
                    "code": plan,
                    "exact": plan == expected,
                    "batch_ms": elapsed,
                }
            )
    (ROOT / "research" / "atlas_language.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf8"
    )
    (OUT / "plans.json").write_text(
        json.dumps({r["instruction"]: r["raw"] for r in results}, ensure_ascii=False),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
