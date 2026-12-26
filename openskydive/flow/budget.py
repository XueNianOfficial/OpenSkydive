"""Counterfactual work queues for Flow with finite recurrent service time."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from . import OUT, delivery
from . import deadlines as d
from . import evidence as ev
from .budget_actions import propose
from .budget_queue import plan
from .deadline_score import _ms, score
from .deadline_stream import build
from .delivery_trace import HORIZON_US

BASE = ev.DATA / "deadlines.json.gz"
MODES = ("fifo", "latest", "interrupt")
SERVICES = (0, 8000, 16000, 24000)
PUBLISH = (0, 4000)
DISPATCH = 8000


def scheduled(data, times, sources, service, mode):
    """Drain after the horizon for accounting only. No late result can act."""
    plans = []
    waits = []
    commands = []
    ages = []
    completed = 0
    delivered = (times >= 0).sum(axis=1).tolist()
    flags = data[:, :, 8:].any(axis=2)
    for i, n in enumerate(delivered):
        t = times[i, :n].tolist()
        signal = flags[i, :n].tolist()
        jobs = plan(t, signal, service, mode)
        plans.append(jobs)
        if [j for j, _, _ in jobs if signal[j]] != np.flatnonzero(signal).tolist():
            raise ValueError("lost or reordered command")
        for j, start, finish in jobs:
            wait = start - t[j]
            waits.append(wait)
            if signal[j]:
                commands.append(wait)
            if finish < HORIZON_US:
                completed += 1
                if sources[i, j] >= 0:
                    ages.append(finish - int(sources[i, j]))
    width = max(map(len, plans))
    frames = np.zeros((len(data), width, 12), dtype=data.dtype)
    for i, jobs in enumerate(plans):
        frames[i, : len(jobs)] = data[i, [j for j, _, _ in jobs]]
    metrics = {
        "arrivals": sum(delivered),
        "commands": len(commands),
        "processed": len(waits),
        "dropped": sum(delivered) - len(waits),
        "finished_in_window": completed,
        "wait_ms": _ms(waits),
        "command_wait_ms": _ms(commands),
        "source_to_finish_ms": _ms(ages),
    }
    return plans, frames, metrics


def evaluate(x, y, stream, service, mode, model, cache, saved):
    data, times, sources = stream
    plans, frames, timing = scheduled(*stream, service, mode)
    if model is None:
        raw = saved["actions"]
        actions = ev.control.decisions(raw)
        if actions.shape != frames.shape[:2]:
            raise ValueError("unaligned action matrix")
    else:
        # Service time is invisible to the policy. Identical selected
        # histories can share an inference, but dropped inputs require recomputation
        # of the recurrent trajectory from its initial state.
        key = frames.shape, ev.sha256(frames.tobytes()).digest()
        if key not in cache:
            cache[key] = ev.infer(model, frames)
        actions = cache[key]
        raw = ev.mr.codes(actions)
    proposals, stale = propose(data, times, sources, actions, plans, HORIZON_US)
    return {
        "timing": timing,
        "stale_candidates": stale,
        "actions": raw,
        "proposals": proposals,
        "score": score(x, y, proposals, DISPATCH),
    }


def run(archive=None):
    torch.set_num_threads(1)
    with gzip.open(BASE, "rt") as f:
        old = json.load(f)
    d.verify(old)
    report = {"prior": ev.sha256(BASE.read_bytes()).hexdigest(), "runs": []}
    for i, ((seed, visual, _, clocks), trial) in enumerate(
        zip(d.experiments(), old["runs"], strict=True)
    ):
        model = ev.policy.fit(seed, True) if archive is None else None
        groups = {}
        for name, x, y in delivery.worlds():
            obs = delivery.visual(x, visual)
            for key, track in clocks.items():
                group = f"{name}/{key}"
                prior = trial["groups"][group]
                rows = {}
                cache = {}
                for extra in PUBLISH:
                    shifted = [[(s, t + extra) for s, t in r] for r in track]
                    stream = build(obs, shifted, "arrival")
                    for service in SERVICES:
                        for mode in MODES:
                            tag = f"{extra}/{service}/{mode}"
                            saved = (
                                None
                                if archive is None
                                else archive["runs"][i]["groups"][group][tag]
                            )
                            row = evaluate(
                                x, y, stream, service, mode, model, cache, saved
                            )
                            if (
                                not extra
                                and not service
                                and (
                                    row["actions"] != prior["arrival_actions"]
                                    or row["proposals"] != prior["arrival"]["proposals"]
                                    or row["score"]
                                    != prior["arrival"]["scores"][str(DISPATCH)]
                                )
                            ):
                                raise ValueError("zero cost replay disagrees")
                            rows[tag] = row
                groups[group] = rows
                if archive is None:
                    print(
                        seed,
                        group,
                        [
                            (
                                rows[f"0/16000/{m}"]["score"]["correct"],
                                rows[f"0/16000/{m}"]["score"]["false_actions"],
                            )
                            for m in MODES
                        ],
                        flush=True,
                    )
        report["runs"].append({"seed": seed, "groups": groups})
    return report


def verify(report, refit=False):
    expected = run(None if refit else report)
    if expected != report:
        raise ValueError("budget replay differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, default=OUT / "budget.json.gz")
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with gzip.open(args.verify, "rt") as f:
            verify(json.load(f), args.refit)
        print("Verified", args.verify)
    elif args.refit:
        parser.error("--refit requires --verify")
    else:
        report = run()
        raw = json.dumps(report, allow_nan=False, separators=(",", ":")).encode()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(gzip.compress(raw, mtime=0))
        print("Wrote", args.output)


if __name__ == "__main__":
    main()
