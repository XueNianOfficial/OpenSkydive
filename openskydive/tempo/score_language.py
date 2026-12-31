"""Summarize single-call semantics separately from the replicated motor trials."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from .scene import make_scene
from .score import LABELS, score
from .score_summary import ARMS, _read, _save, _table


def semantic_summary(rows):
    result = {}
    for arm in (*ARMS, "small"):
        answer = [v[arm] for v in rows]
        patterns = Counter((v["truth"], a) for v, a in zip(rows, answer, strict=True))
        counts = dict(n=len(rows), correct=sum(n for (t, a), n in patterns.items() if t == a),
                      accepted=sum(n for (_, a), n in patterns.items() if a != "unsure"),
                      clear_n=sum(n for (t, _), n in patterns.items() if t != "unsure"),
                      clear_correct=sum(n for (t, a), n in patterns.items() if t != "unsure" and t == a),
                      clear_rejected=patterns.total()-sum(n for (t, a), n in patterns.items()
                                                         if t == "unsure" or a != "unsure"),
                      unclear_accepted=sum(n for (t, a), n in patterns.items()
                                           if t == "unsure" and a != "unsure"))
        if arm != "small":
            rejected = [v for v in rows if v["raw"] != "unsure" and v[arm] == "unsure"]
            counts.update(filtered=len(rejected),
                          filtered_wrong=sum(v["raw"] != v["truth"] for v in rejected),
                          filtered_right=sum(v["raw"] == v["truth"] for v in rejected))
        counts["confusion"] = {t: {a: patterns[t, a] for a in LABELS} for t in LABELS}
        result[arm] = counts
    return result


def summarize(rows, items, deck, out):
    calls, trajectories = [], []
    for rank, (call, item) in enumerate(zip(rows, items, strict=True)):
        if (call["id"] != item["id"] or rank != call["rank"] or len(call["episodes"]) != 32
                or call["answer"]["prediction"] != call["decisions"]["raw"]):
            raise ValueError("Invalid pairing of actions and language")
        answer = call["answer"]
        probe = call["probe"]
        receipt = call["receipt"]
        calls.append(dict(rank=rank, id=item["id"], text=item["text"], truth=item["truth"],
                          kind=item["kind"], receipt=receipt, band=call["band"], delay=call["delay"],
                          adopted=call["adopted"], tokens=answer["input_tokens"], token=answer["raw_token"],
                          host_ms=answer["host_ready_ns"]/1e6, combined_ms=call["ready_ns"]/1e6,
                          admission_ms=call["edges_ns"][receipt+call["delay"]]/1e6,
                          probe_ms=(call["probe_done_ns"]-call["probe_start_ns"])/1e6,
                          decision_ms=(call["ready_ns"]-call["decide_start_ns"])/1e6,
                          small=probe["prediction"], **call["decisions"],
                          **{f"logit_{k}": v for k, v in zip(LABELS, answer["logits"], strict=True)},
                          **{f"small_{k}": v for k, v in zip(LABELS, probe["probabilities"], strict=True)}))
        scenes = {(h, c): make_scene(rank, h, c, deck) for h in (1, 2) for c in (0, 1)}
        for row in call["episodes"]:
            expected = call["decisions"][row["arm"]] if call["adopted"] >= 0 else "none"
            if (row["ready"] != call["adopted"] or row["answer"] != expected
                    or row["receipt"] != receipt or row["band"] != call["band"]):
                raise ValueError("Foreground adoption mismatch")
            result = score(scenes[row["h"], row["c"]], row, item["truth"])
            trajectories.append({**row, **result})
    out.mkdir(parents=True, exist_ok=False)
    _table(out / "calls.csv", calls)
    _table(out / "foreground.csv", trajectories)
    _save(out / "semantic.json", semantic_summary(calls))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    if args.dev:
        from ..revision_memory.time_run import DEV
        truth = ("time", "first", "second", "hold", "cancel", "unsure")
        items = [dict(id=f"dev{i}", text=text, truth=truth[i], kind="mock") for i, text in enumerate(DEV)]
        deck, folder = "dev", args.folder
    else:
        from .scene import Deck
        folder = args.folder / "live"
        deck = Deck("formal", _read(args.folder / "scene.json")["nonce"])
        items = _read(args.folder / "items.json")
        for item, key in zip(items, _read(args.folder / "labels.json"), strict=True):
            if item["id"] != key["id"]:
                raise ValueError("Corrupt item order")
            item.update(key)
    meta = _read(folder / "sealed.json")
    if not args.dev and (len(items) != 144 or meta["worker"]["backend"] != "qwen3.5-4b-bf16"):
        raise ValueError("Invalid formal file")
    rows = []
    for i in range(len(items)):
        path = folder / f"{i:03}.json.gz"
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != meta["hashes"][path.name]:
            raise ValueError("Foreground record changed")
        rows.append(json.loads(gzip.decompress(data)))
    summarize(rows, items, deck, args.out)


if __name__ == "__main__":
    main()
