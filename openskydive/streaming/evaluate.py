"""Time full requests, appended fragments, and prefix rewrites. No action privileges."""

import json
import math
import random
from collections import Counter
from statistics import median
from time import perf_counter

import torch

from .data import OUT, samples
from .runtime import Engine, Session

MODES = ("eager", "graph", "exit", "reuse", "stream")


def dist(vals):
    return {"p50": median(vals), "p95": sorted(vals)[math.ceil(len(vals) * 0.95) - 1]}


def summary(rows):
    return {
        "n": len(rows),
        "correct": sum(r["pred"] == r["target"] for r in rows),
        "argmax_correct": sum(r["raw"] == r["target"] for r in rows),
        "hold_as_move": sum(r["target"] == 2 and r["pred"] != 2 for r in rows),
        "wrong_station": sum(
            r["target"] != 2 and r["pred"] not in (2, r["target"]) for r in rows
        ),
        "tokens": [min(r["tokens"] for r in rows), max(r["tokens"] for r in rows)],
        "chars": [min(r["chars"] for r in rows), max(r["chars"] for r in rows)],
        "depths": dict(Counter(r["depth"] for r in rows)),
        "final_ms": dist([r["ms"] for r in rows]),
        "total_ms": dist([r["total"] for r in rows]),
        "mean_reused": sum(r["reused"] for r in rows) / len(rows),
        "reused_user_blocks": sum(r["reused"] > 28 for r in rows),
        "extra_full_blocks": sum(r["blocks"] for r in rows),
    }


def run(engine):
    data = samples(2)
    rng = random.Random(517)
    order = list(range(len(data)))
    rng.shuffle(order)
    rows = []
    for count, i in enumerate(order):
        band, text, label = data[i]
        # The last fragment is short. No partial hypothesis is actionable.
        cut = max(1, len(text) - 5)
        modes = list(MODES)
        rng.shuffle(modes)
        for mode in modes:
            session = Session(engine, mode)
            t = perf_counter()
            session.append(text[:cut])
            middle = perf_counter()
            ans = session.append(text[cut:])
            prediction = ans.label
            end = perf_counter()
            rows.append(
                {
                    "index": i,
                    "mode": mode,
                    "kind": "append",
                    "band": band,
                    "chars": len(text),
                    "target": label,
                    "pred": prediction,
                    "raw": int(ans.probs.argmax()),
                    "confidence": float(ans.probs.max()),
                    "tokens": ans.tokens,
                    "depth": ans.depth,
                    "ms": (end - middle) * 1000,
                    "total": (end - t) * 1000,
                    "blocks": ans.blocks,
                    "reused": ans.reused,
                }
            )
            if mode in ("stream", "reuse"):
                # Fresh single-shot request, same text, same model.
                session.reset()
                t = perf_counter()
                fresh = session.replace(text)
                predicted = fresh.label
                elapsed = (perf_counter() - t) * 1000
                if not torch.allclose(fresh.probs, ans.probs, atol=0.0001, rtol=0.0001):
                    raise AssertionError((text, ans, fresh))
                rows.append(
                    {
                        **rows[-1],
                        "kind": "single",
                        "ms": elapsed,
                        "total": elapsed,
                        "pred": predicted,
                        "blocks": fresh.blocks,
                        "reused": fresh.reused,
                    }
                )
        if count % 24 == 0:
            print(count, flush=True)
    report = {}
    for mode in MODES:
        group = [r for r in rows if r["mode"] == mode and r["kind"] == "append"]
        report[mode] = [summary([r for r in group if r["band"] == b]) for b in range(3)]
        print(
            mode,
            [
                (
                    s["tokens"],
                    s["correct"],
                    s["hold_as_move"],
                    s["wrong_station"],
                    round(s["final_ms"]["p50"], 2),
                    s["depths"],
                )
                for s in report[mode]
            ],
            flush=True,
        )
        if mode in ("stream", "reuse"):
            report[mode + "_single"] = [
                summary(
                    [
                        r
                        for r in rows
                        if r["mode"] == mode
                        and r["kind"] == "single"
                        and r["band"] == b
                    ]
                )
                for b in range(3)
            ]
    rev = []
    for i in range(72, 108):
        session = Session(engine)
        session.replace(data[i][1])
        new = data[(i + 1) % len(data)][1]
        t = perf_counter()
        result = session.replace(new)
        elapsed = 1000 * (perf_counter() - t)
        direct = Session(engine).replace(new)
        rev.append(
            {
                "reused": result.reused,
                "ms": elapsed,
                "match": bool(
                    torch.allclose(result.probs, direct.probs, atol=0.0001, rtol=0.0001)
                ),
            }
        )
    report["replace"] = {
        "n": len(rev),
        "matches": sum(r["match"] for r in rev),
        "ms": dist([r["ms"] for r in rev]),
    }
    report["cold_ms"] = engine.cold
    report["device"] = torch.cuda.get_device_name()
    (OUT / "bench.json").write_text(
        json.dumps(
            {"summary": report, "rows": rows, "rewrite": rev, "cases": data},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    engine = Engine()
    engine.warm()
    run(engine)
