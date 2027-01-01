"""Single-threaded, label-free CPU lookup collection for the Refer counterfactuals."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import json
from math import isfinite
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import torch

from .audit import SEEDS, VISION, load, save, sha, verified
from .audit_deck import STYLES, frame_id, material, scene
from .canvas import CASES, SIZES
from .judge import Lookup, inside
from .vision import METHODS, load_vision

VARIANTS = [(SEEDS[0], m) for m in METHODS] + [(s, "learned") for s in SEEDS[1:]]
# A choice by order has identical visible evidence for both ink directions.
ROUTES = ("order", "ink0", "ink1")
N_LOOKUPS = len(CASES)*len(ROUTES)*len(VARIANTS)*2


def configure():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def timings(net, method, frame, asked, queries):
    """Only pass RGB, the optional marker layer and the historical proposals to the actor."""
    ink = frame.overlay if asked else None
    started = perf_counter_ns()
    memory = net.bind(frame.before, ink, frame.proposals, method, asked=asked)
    bound = perf_counter_ns() - started
    for q in queries:
        started = perf_counter_ns()
        p = net.locate(memory, frame.now, q, by_order=not asked)
        elapsed = perf_counter_ns() - started
        yield q, Lookup(p.xy, bound, elapsed, p.confidence, p.margin,
                        None if memory.circle is None else int(memory.circle), memory.payload_bytes)


def load_models():
    return {s: load_vision(VISION / f"{s}.pt") for s in SEEDS}


def warm(models):
    twins = [scene("default", 0, None, "swap", f).frame for f in (False, True)]
    for seed, method in VARIANTS:
        for asked in (False, True):
            answers = [list(timings(models[seed], method, f, asked, (0, 1))) for f in twins]
            if not asked:
                for (_, a), (_, b) in zip(*answers, strict=True):
                    if (a.xy, a.margin, a.confidence, a.marker) != (b.xy, b.margin, b.confidence, b.marker):
                        raise ValueError("Direct lookup depends on the hidden overlay")


def measure(models, style, i, nonce):
    rng = np.random.default_rng(np.random.SeedSequence([i, nonce or 0, 392]))
    patches = material(style, i, nonce)
    frames, identities, results = {}, {}, []
    for case in CASES:
        pair = [scene(style, i, nonce, case, flip, patches).frame for flip in (False, True)]
        ids = [frame_id(f) for f in pair]
        if ids[0][:2] != ids[1][:2] or ids[0][3] != ids[1][3] or ids[0][2] == ids[1][2]:
            raise ValueError("Ink flip changed the unmarked evidence or failed to change ink")
        frames[case], identities[case] = pair, ids
    batches = [(case, route, seed, method) for case in CASES for route in ROUTES
               for seed, method in VARIANTS]
    rng.shuffle(batches)
    for case, route, seed, method in batches:
        frame = frames[case][int(route == "ink1")]
        order = [0, 1]
        rng.shuffle(order)
        for index, obs in timings(models[seed], method, frame, route != "order", order):
            results.append([case, route, seed, method, index, asdict(obs)])
    return dict(style=style, index=i, frames=identities, lookups=results)


def decode(group):
    table = {}
    for case, route, seed, method, index, obs in group["lookups"]:
        key = (case, route, seed, method, index)
        if (key in table or case not in CASES or route not in ROUTES
                or (seed, method) not in VARIANTS or index not in (0, 1)):
            raise ValueError("Unregistered or duplicate visual result")
        result = Lookup(**(obs | {"xy": tuple(obs["xy"]) if obs["xy"] is not None else None}))
        if (result.xy is not None and not inside(result.xy)
                or any(type(t) is not int or t <= 0 for t in (result.bind_ns, result.locate_ns))
                or not all(isfinite(f) for f in (result.confidence, result.margin))
                or result.marker not in (None, -1, 0, 1)
                or (route == "order" and result.marker not in (None, -1))):
            raise ValueError("Invalid lookup")
        if (*key[:-1], index^1) in table:
            other = table[(*key[:-1], index^1)]
            if (other.bind_ns, other.marker, other.memory_bytes) != (
                    result.bind_ns, result.marker, result.memory_bytes):
                raise ValueError("Inconsistent shared bind")
        table[key] = result
    if len(table) != N_LOOKUPS:
        raise ValueError("Incomplete visual observations")
    return table


def lookup(table, case, flip, seed, method, index, by_order):
    route = "order" if by_order else f"ink{int(flip)}"
    return table[(case, route, seed, method, index)]


def paths(n):
    return [(style, i, f"{style}_{i:03}.json.gz") for i in range(n) for style in STYLES]


def read_chunk(path, style, i):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        raw = json.load(stream)
    if raw["index"] != i or raw["style"] != style:
        raise ValueError("Visual identifiers changed")
    return raw["frames"], decode(raw)


def collect(decks, out, seal_sha, n=SIZES["formal"]):
    """Save complete raw rank files before proceeding. Never replace an interrupted partial."""
    if not 1 <= n <= SIZES["formal"] or ((seal_sha is None) != all(v is None for v in decks.values())):
        raise ValueError("Wrong visual collection mode")
    out.mkdir(parents=True, exist_ok=False)
    models = load_models()
    warm(models)
    start = perf_counter_ns()
    context = dict(version="refer-visual-1", seal_sha256=seal_sha, n=n, torch=str(torch.__version__),
                   opencv=cv2.__version__, numpy=np.__version__, torch_threads=torch.get_num_threads(),
                   interop=torch.get_num_interop_threads(), cv_threads=cv2.getNumThreads())
    if any(context[k] != 1 for k in ("torch_threads", "interop", "cv_threads")):
        raise ValueError("Single CPU thread required")
    save(out / "start.json", context)
    hashes = {}
    for style, i, name in paths(n):
        save(out / (name+".started"), {"style": style, "index": i, "elapsed_ns": perf_counter_ns()-start})
        raw = measure(models, style, i, decks[style])
        decode(raw)
        payload = json.dumps(raw, separators=(",", ":"), allow_nan=False).encode()
        with (out / name).open("xb") as stream:
            stream.write(gzip.compress(payload, compresslevel=6, mtime=0))
        read_chunk(out/name, style, i)
        hashes[name] = sha(out/name)
        if len(hashes) % 8 == 0 or len(hashes) == 2:
            print(f"{len(hashes)}/{n*len(STYLES)} records, {(perf_counter_ns()-start)/1e9:.1f}s", flush=True)
    save(out / "manifest.json", dict(context=context, files=hashes, elapsed_ns=perf_counter_ns()-start,
                                    bind_calls=len(hashes)*N_LOOKUPS//2, locate_calls=len(hashes)*N_LOOKUPS))
    print(sha(out/"manifest.json"), flush=True)


def check_manifest(folder, expected, seal_sha, n=SIZES["formal"]):
    if sha(folder/"manifest.json") != expected:
        raise ValueError("Visual manifest checksum mismatch")
    report = load(folder/"manifest.json")
    count = n * len(STYLES) * N_LOOKUPS
    if (load(folder/"start.json") != report["context"] or report["context"]["seal_sha256"] != seal_sha
            or report["context"]["n"] != n or report["bind_calls"]*2 != count
            or report["locate_calls"] != count
            or {name: sha(folder/name) for _, _, name in paths(n)} != report["files"]):
        raise ValueError("Visual schedule, files, or seal changed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seal")
    mode.add_argument("--dev", type=int, choices=range(1, 9))
    args = parser.parse_args()
    configure()
    if args.dev is None:
        collect(verified(args.folder, args.seal), args.out, args.seal)
    else:
        collect(dict.fromkeys(STYLES), args.out, None, n=args.dev)


if __name__ == "__main__":
    main()
