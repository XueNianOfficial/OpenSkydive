"""Bounded actor-visible development pass. No motion or text inference."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter, perf_counter_ns

import cv2
import numpy as np
import torch

from .canvas import CASES, SIZES, make_scene
from .vision import METHODS, load_vision
from .vision_train import OUT, SEEDS


def judge_point(scene, prediction, query, direct):
    visible = scene.target(query, by_order=direct) is not None
    released = prediction.xy is not None
    hit = bool(released and scene.hit(*prediction.xy, by_order=direct) == query)
    return dict(
        total=1, visible=int(visible), hit=int(hit),
        visible_wrong=int(visible and released and not hit),
        visible_abstain=int(visible and not released),
        absent=int(not visible), absent_release=int(not visible and released),
        absent_reject=int(not visible and not released),
    )


def check(split, indices, networks):
    if split not in ("train", "dev"):
        raise ValueError("This check is restricted to training and development")
    main = next(iter(networks.values()))
    methods = {k: (main, k) for k in METHODS}
    methods.update({f"learned_{seed}": (net, "learned") for seed, net in list(networks.items())[1:]})
    results = defaultdict(Counter)
    costs = defaultdict(list)
    memory_bytes = {}
    examples = defaultdict(list)
    pairs = Counter()
    started = perf_counter()
    for i in indices:
        for case in CASES:
            for flip in (False, True):
                scene = make_scene(i, split, case, flip)
                frame = scene.frame
                for direct in (False, True):
                    route = "order" if direct else "marker"
                    overlay = None if direct else frame.overlay
                    order = {}
                    for name, (net, method) in methods.items():
                        start = perf_counter_ns()
                        memory = net.bind(frame.before, overlay, frame.proposals, method, asked=not direct)
                        bound = perf_counter_ns()
                        memory_bytes[name] = memory.payload_bytes
                        costs[name, route, "bind"].append((bound-start)/1e6)
                        if not direct and memory.circle is not None:
                            results[name, route, "binding"].update(
                                n=1, correct=int(memory.circle == int(flip)),
                            )
                        for query in (0, 1):
                            start = perf_counter_ns()
                            prediction = net.locate(memory, frame.now, query, by_order=direct)
                            costs[name, route, "locate"].append((perf_counter_ns()-start)/1e6)
                            counts = judge_point(scene, prediction, query, direct)
                            results[name, route, case].update(counts)
                            results[name, route, "all"].update(counts)
                            order[name, query] = counts
                            if not direct and name in ("learned", "ncc"):
                                for label in ("visible_wrong", "absent_release", "visible_abstain"):
                                    if counts[label] and len(examples[name, label]) < 4:
                                        examples[name, label].append(
                                            dict(i=i, case=case, flip=flip, query=query,
                                                 actual=prediction.xy, expected=scene.target(query)),
                                        )
                    if not direct:
                        for q in (0, 1):
                            learned, ncc = order["learned", q], order["ncc", q]
                            if case == "swap" and learned["visible"]:
                                pairs.update(swap_n=1, learned_only=int(learned["hit"] and not ncc["hit"]),
                                             ncc_only=int(ncc["hit"] and not learned["hit"]))
        print(f"{split}: {i}, elapsed {perf_counter()-started:.2f}s", flush=True)
    report = dict(split=split, indices=list(indices), seconds=perf_counter()-started,
                  marker_swaps=dict(pairs), methods={},
                  examples={".".join(k): v for k, v in examples.items()})
    for name in methods:
        item = {"payload_bytes": memory_bytes[name]}
        for route in ("marker", "order"):
            metrics = {key: dict(row) for (n, kind, key), row in results.items() if n == name and kind == route}
            for phase in ("bind", "locate"):
                latency = costs[name, route, phase]
                metrics[phase+"_ms"] = dict(n=len(latency), p50=float(np.median(latency)),
                                            p95=float(np.percentile(latency, 95)))
            item[route] = metrics
        report["methods"][name] = item
        print(name, item["marker"]["all"], item["marker"]["swap"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT, help="Directory used for the training run")
    args = parser.parse_args()
    seeds = SEEDS[:1] if args.smoke else SEEDS
    root = args.out/"smoke" if args.smoke else args.out
    dest = root/"development.json"
    if dest.exists():
        raise FileExistsError("Development report already exists")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    split, indices = ("train", [3]) if args.smoke else ("dev", range(SIZES["dev"]))
    nets = {key: load_vision(root/f"{key}.pt") for key in seeds}
    report = check(split, indices, nets)
    with dest.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
