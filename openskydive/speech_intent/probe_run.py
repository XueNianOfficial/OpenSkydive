"""Blind response writer. Accept only opaque identifiers and text."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from ..tempo.intent import IntentGuard
from .backbone import REWRITE_SHA
from .probe import HEADS, SEEDS
from .probe_runtime import KEYS, PATHS, gate, rejection, services
from .train_data import OUT, corruptions, development_ids, fixed_hash, load_corpus, serialize
from .train_store import write_json


def inputs(path: Path):
    """Entirely unscored. A missing transcript still yields an explicit row."""
    seen = set()
    with path.open(encoding="utf8") as stream:
        for line in stream:
            data = json.loads(line)
            if set(data) != {"id", "text"}:
                raise ValueError("Unexpected field in anonymous request")
            key = data["id"]
            if type(key) not in (str, int) or key in seen:
                raise ValueError("Missing or duplicate anonymous identifier")
            seen.add(key)
            value = data["text"]
            if value is not None and not isinstance(value, str):
                raise ValueError("Unexpected utterance type")
            yield key, value
    if not seen:
        raise ValueError("No input")


def percentiles(values):
    if not values:
        return None
    return dict(n=len(values), p50=float(np.percentile(values, 50)),
                p95=float(np.percentile(values, 95)), maximum=max(values))


def compare_routes(rows, kind):
    pairs = [(row["paths"]["native"], row["paths"][kind]) for row in rows if kind in row["paths"]]
    valid = [(a, b) for a, b in pairs if not a["error"] and not b["error"]]
    logit = [max(abs(x-y) for x, y in zip(a["logits"], b["logits"], strict=True)) for a, b in valid]
    scores = [abs(a["scores"]["multi"]-b["scores"]["multi"]) for a, b in valid]
    timing = [b["elapsed_ns"]/1e6 for a, b in pairs]
    return dict(
        rows=len(pairs), valid=len(valid), failures=len(pairs)-len(valid),
        elapsed_ms=percentiles(timing),
        fallbacks=dict(Counter(b["fallback"] for a, b in pairs if b["fallback"])),
        errors=dict(Counter(b["error"] for a, b in pairs if b["error"])),
        max_abs_logit=percentiles(logit), max_abs_logit_above_0125=sum(x > .125 for x in logit),
        abs_permission=percentiles(scores), abs_permission_above_001=sum(x > .01 for x in scores),
        token_changes=sum(a["raw_token_id"] != b["raw_token_id"] for a, b in valid),
        changed={name: sum(a[name] != b[name] for a, b in valid) for name in KEYS},
        gate_changes={name: sum(a["gates"][name] != b["gates"][name] for a, b in valid)
                      for name in HEADS},
        # Invalid requests are never timing evidence for a successful comparison.
        valid_elapsed_ms=percentiles([b["elapsed_ns"]/1e6 for a, b in valid]),
    )


@torch.inference_mode()
def respond(text, engines, cnn):
    """Measure the primary service before the independent CNN and rewrite controls."""
    native = engines["native"]
    start = perf_counter_ns()
    main, obs = native.measure(text)
    arrived = perf_counter_ns()
    head_ns = {k: arrived-start-main["elapsed_ns"]+t for k, t in main["head_elapsed_ns"].items()}
    service_ns = dict(main["head_elapsed_ns"])
    # Preserve both receipt-to-ready time and the duration of a standalone control.
    cnn_start = perf_counter_ns()
    # Invalid or absent input is not a new command, even for the independent
    # character control. Never let an invalid template through another route.
    if main["error"]:
        char = dict(prediction="unsure", probabilities=[0.]*5 + [1.], clear_probability=0.)
    else:
        char = cnn.probe(text)
    cnn_done = perf_counter_ns()
    head_ns["cnn"] = cnn_done-start
    service_ns["cnn"] = cnn_done-cnn_start
    agreement = (cnn.explain(char, main["logits"])["decisions"]["agree"]
                 if main["logits"] is not None else "unsure")
    head_ns["agree"] = perf_counter_ns()-start
    service_ns["agree"] = head_ns["agree"]
    if main["error"]:
        rewrite = rejection(perf_counter_ns(), "native", main["error"])
    else:
        rewrite, _ = native.measure(text, rewrite=True)
    head_ns["rewrite"] = perf_counter_ns()-start
    service_ns["rewrite"] = rewrite["elapsed_ns"]
    elapsed = perf_counter_ns()-start
    independent = {}
    for seed in SEEDS[1:]:
        alt = {}
        for name in HEADS:
            if obs is not None:
                score, _, decision = gate(native.probes, obs, name, seed=seed)
            else:
                score, decision = None, "unsure"
            alt[name] = decision
            alt[name+"_score"] = score
        independent[str(seed)] = alt
    paths = {"native": main}
    for kind in PATHS[1:]:
        if kind in engines:
            paths[kind] = engines[kind].run(text)
    return dict(
        {k: main[k] for k in KEYS},
        cnn=char["prediction"], agree=agreement, rewrite=rewrite["raw"], elapsed_ns=elapsed,
        head_elapsed_ns=head_ns, head_service_ns=service_ns, error=main["error"],
        logits=main["logits"], raw_token_id=main["raw_token_id"], raw_token=main["raw_token"],
        confidence=main["confidence"], scores=main["scores"], gates=main["gates"],
        additional_seeds=independent,
        cnn_probabilities=char["probabilities"], cnn_clear=char["clear_probability"],
        rewrite_details=rewrite, paths=paths)


def same_result(a, b):
    return all(a[k] == b[k] for k in ("logits", "scores", "raw_token_id", *KEYS))


def dev_audit(items, engines):
    # No assessment input may be used to construct stress cases.
    ordered = sorted(items, key=lambda item: len(item[1]))
    short, long = ordered[0][1], ordered[-1][1]
    unrelated = ordered[len(ordered)//2][1]
    revision = long[:max(1, len(long)//2)]
    alternations = {}
    for kind, actor in engines.items():
        actor.guard()
        series = [short, long, short, unrelated, long, revision, long, short]
        actor.reset()
        results = [actor.run(t) for t in series]
        actor.reset()
        reset = actor.run(long)
        alternations[kind] = dict(
            equal_short=all(same_result(results[0], results[i]) for i in (2, 7)),
            equal_long=all(same_result(results[1], results[i]) for i in (4, 6)),
            equal_after_reset=same_result(results[1], reset),
            records=results, post_reset=reset)
    # Failure to meet a shape or token condition must lead to real eager execution.
    fallbacks = {}
    for kind in ("graph", "prefix"):
        if kind in engines:
            actor = engines[kind]
            over = "请先听我说。" * 24 + short
            measured = actor.run(over)
            baseline = engines["native"].run(over)
            fallbacks[kind] = dict(result=measured, same=same_result(measured, baseline))
    changes = []
    native = engines["native"]
    for i, (key, text) in enumerate(items):
        if i % 12 == 0:
            native.guard()
        records = {name: native.run(value) for name, value in corruptions(text).items()}
        changes.append(dict(id=key, records=records))
    return dict(state_checks=alternations, fallback_checks=fallbacks, corruption_checks=changes)


def perform(args):
    if args.out.exists() or args.summary.exists():
        raise FileExistsError("Use unused output paths")
    if args.development:
        data = load_corpus(args.directory / "corpus", "dev")
        items = [(i, data[i].text) for i in development_ids(data)]
    else:
        items = list(inputs(args.inputs))
    engines = services(args.model, directory=args.directory)
    native = engines["native"]
    cnn = IntentGuard()
    cnn.probe("暂时按住。")
    rows = []
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8", newline="\n") as f:
        for index, (key, text) in enumerate(items):
            if index % 16 == 0:
                native.guard()
            outcome = respond(text, engines, cnn)
            row = {"id": key, **outcome}
            rows.append(row)
            f.write(serialize(row))
            f.flush()
            if (index+1) % 16 == 0 or index+1 == len(items):
                print(f"{index+1}/{len(items)} responses recorded", flush=True)
    summary = dict(
        version="speech-probe-service-1", development=args.development, rows=len(items),
        answers_sha256=fixed_hash(args.out), rewrite_sha256=REWRITE_SHA,
        cnn_manifest_sha256=cnn.metadata()["manifest_sha256"],
        cnn_cutoff=cnn.cutoff, engine=native.net.stats(),
        permissions={str(seed): {name: item["threshold"] for name, item in heads.items()}
                     for seed, heads in native.probes.states.items()},
        setups={k: v.info for k, v in engines.items()},
        unavailable=[k for k in PATHS if k not in engines],
        comparisons={kind: compare_routes(rows, kind) for kind in engines},
        services_ms={method: percentiles([r["head_service_ns"][method]/1e6 for r in rows])
                     for method in rows[0]["head_service_ns"]},
        all_heads_ms=percentiles([r["elapsed_ns"]/1e6 for r in rows]),
    )
    if args.development:
        summary["development_audit"] = dev_audit(items, engines)
    write_json(args.summary, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--inputs", type=Path)
    selection.add_argument("--development", action="store_true")
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    perform(parser.parse_args())


if __name__ == "__main__":
    main()
