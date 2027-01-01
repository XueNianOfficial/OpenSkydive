"""Development-only guard for graph decisions close to a fixed boundary."""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
import hashlib
from pathlib import Path
from time import perf_counter_ns

from .probe import SEEDS
from .probe_run import percentiles
from .probe_runtime import PATHS, services
from .train_data import OUT, ROOT, development_ids, load_corpus
from .train_store import write_json


PROTOCOL = "786cd2d9203a4f9bef6ef47be204fbd81d52dca4677c6e0d8a669029f260f95e"


def triggers(graph: dict, cutoff: float) -> list[str]:
    if graph["error"]:
        return ["unsupported"]
    if graph["fallback"]:
        return [graph["fallback"]]
    reasons = []
    logits = sorted(graph["logits"], reverse=True)
    if logits[0]-logits[1] <= .5:
        reasons.append("top_two")
    if .88 <= graph["confidence"] <= .92:
        reasons.append("confidence")
    # Avoid losing the boundary to cancellation in binary subtraction.
    if abs(Decimal(str(graph["scores"]["multi"]))-Decimal(str(cutoff))) <= Decimal(".03"):
        reasons.append("permission")
    return reasons


def guarded(text: str, graph, native, cutoff: float):
    """One real clock around graph, check and, if needed, a fresh complete forward."""
    start = perf_counter_ns()
    attempt = graph.run(text)
    reasons = triggers(attempt, cutoff)
    repeated = None
    if attempt["error"]:
        route = "unsupported"
    elif attempt["fallback"]:
        route = "direct_native"
    elif reasons:
        repeated = native.run(text)
        route = "rerun"
    else:
        route = "retain_graph"
    decided = repeated if repeated is not None else attempt
    elapsed = perf_counter_ns()-start
    return dict(attempt=attempt, reasons=reasons, repeated=repeated, route=route,
                final=decided, elapsed_ns=elapsed)


def differences(pairs):
    return dict(n=len(pairs),
                raw=sum(a["raw"] != b["raw"] for a, b in pairs),
                conf90=sum(a["conf90"] != b["conf90"] for a, b in pairs),
                confidence_gate=sum((a["confidence"] >= .9) != (b["confidence"] >= .9)
                                    for a, b in pairs),
                permission_gate=sum(a["gates"]["multi"] != b["gates"]["multi"] for a, b in pairs),
                action=sum(a["multi"] != b["multi"] for a, b in pairs))


def summarize(records, path):
    rows = [(r["native"], r[path]) for r in records]
    valid = [(a, r) for a, r in rows if not a["error"] and not r["final"]["error"]]
    actual = [(a, r) for a, r in valid if r["route"] in {"rerun", "retain_graph"}]
    return dict(
        requested=len(rows), valid=len(valid), ran_graph=len(actual),
        retention=sum(r["route"] == "retain_graph" for _, r in rows)/len(rows),
        routes=dict(Counter(r["route"] for _, r in rows)),
        triggers=dict(Counter(reason for _, r in rows for reason in r["reasons"])),
        intersections=dict(Counter("+".join(r["reasons"]) or "none" for _, r in rows)),
        actual_ms=percentiles([r["elapsed_ns"]/1e6 for _, r in rows]),
        retained_ms=percentiles([r["elapsed_ns"]/1e6 for _, r in rows if r["route"] == "retain_graph"]),
        rerun_ms=percentiles([r["elapsed_ns"]/1e6 for _, r in rows if r["route"] == "rerun"]),
        before=differences([(a, r["attempt"]) for a, r in actual]),
        after_graph=differences([(a, r["final"]) for a, r in actual]),
        after_all=differences([(a, r["final"]) for a, r in valid]))


def run(home: Path, directory: Path, out: Path):
    body = (ROOT / "research/SPEECH_PROBE_FALLBACK.zh-CN.md").read_text(encoding="utf8")
    if hashlib.sha256(body.encode()).hexdigest() != PROTOCOL:
        raise ValueError("Unexpected diagnostic registration")
    if out.exists():
        raise FileExistsError("Use a fresh diagnostic file")
    development = load_corpus(directory / "corpus", "dev")
    indexes = development_ids(development)
    routes = services(home, directory=directory)
    native = routes["native"]
    cutoff = native.probes.states[SEEDS[0]]["multi"]["threshold"]
    records = []
    for i, index in enumerate(indexes):
        if i % 12 == 0:
            native.guard()
        text = development[index].text
        row = dict(id=index, native=native.run(text))
        for path in (PATHS[1:] if i % 2 == 0 else PATHS[1:][::-1]):
            if path in routes:
                row[path] = guarded(text, routes[path], native, cutoff)
        records.append(row)
    result = dict(version="speech-fallback-dev-1", protocol=PROTOCOL, threshold=cutoff,
                  unavailable=[key for key in PATHS if key not in routes],
                  engine=native.net.stats(), setup={k: v.info for k, v in routes.items()},
                  summary={key: summarize(records, key) for key in PATHS[1:] if key in routes},
                  records=records)
    write_json(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.model, args.directory, args.out)
