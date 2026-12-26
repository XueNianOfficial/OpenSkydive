"""Causal revision of a single pending action using post-proposal video evidence."""

import argparse
import gzip
import json
from bisect import bisect_right
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import OUT, delivery
from . import deadlines as d
from . import revision_gate as gate
from .deadline_score import STEP_US, _ms, score
from .deadline_stream import build

BASE = d.ev.DATA / "deadlines.json.gz"
LAGS = (0, 8000, 24000, 48000)
RULES = ("keep", "veto", "retry", "learned")


def queue(data, times, sources, actions, lag, rule, horizon, predict=None):
    """Run a one-entry queue using the arrival stream, with commands winning ties.

    A proposal is [episode, resume, proposal, source, action, disposition].
    Only the decoder's positive proposals and delivered observations are used.
    """
    if (
        rule not in RULES
        or type(lag) is not int
        or lag < 0
        or type(horizon) is not int
        or horizon <= 0
    ):
        raise ValueError("invalid queue configuration")
    if (
        data.shape != (*times.shape, 12)
        or times.ndim != 2
        or times.shape != sources.shape
        or actions.shape != times.shape
    ):
        raise ValueError("misaligned stream")
    live = times >= 0
    if (
        (times[live] >= horizon).any()
        or (sources[live] > times[live]).any()
        or (np.diff(times, axis=1)[live[:, 1:]] <= 0).any()
        or (live[:, 1:] & ~live[:, :-1]).any()
    ):
        raise ValueError("noncausal stream")
    if actions.dtype.kind not in "iu" or not np.isin(actions[live], range(5)).all():
        raise ValueError("invalid action")
    results = []
    commands = data[:, :, 8:].any(-1)
    for i, n in enumerate(live.sum(axis=1).tolist()):
        stamps = times[i, :n].tolist()
        start = None
        j = 0
        while j < n:
            if commands[i, j]:
                start = stamps[j] if data[i, j, 11] else None
            if start is None:
                j += 1
                continue
            action = int(actions[i, j])
            source = int(sources[i, j])
            if not action or source < start or not data[i, j, action - 1]:
                j += 1
                continue
            proposal = stamps[j]
            due = proposal + lag
            # Consume events up to the deadline or the next command.
            end = bisect_right(stamps, due, lo=j)
            stop = j + 1
            while stop < end and not commands[i, stop]:
                stop += 1
            latest = stop - 1
            status = "sent"
            if stop < end or due >= horizon:
                status = "cancelled"
            elif (
                rule != "keep"
                and sources[i, latest] > source
                and not data[i, latest, action - 1]
            ):
                probability = 0.0
                if rule == "learned":
                    if not callable(predict):
                        raise ValueError("missing learned gate")
                    probability = predict(i, latest, action, due)
                    if not 0 <= probability <= 1:
                        raise ValueError("invalid probability")
                if probability < 0.5:
                    status = "revoked"
            results.append([i, start, proposal, source, action, status])
            if status != "revoked" or rule == "veto":
                start = None
            j = stop
    return results


def paired(y, attempts, lag):
    """Score transitions only for windows with a revoked first proposal."""
    groups = {}
    for item in attempts:
        groups.setdefault(tuple(item[:2]), []).append(item)

    def good(item):
        episode, _, at, _, action, _ = item
        return int(y[episode, (at + lag) // STEP_US]) == action

    changes = Counter()
    extra = []
    for group in groups.values():
        first, last = group[0], group[-1]
        if first[-1] != "revoked":
            continue
        original = "correct" if good(first) else "error"
        after = "stopped"
        if last[-1] == "sent":
            after = "correct" if good(last) else "error"
            extra.append(last[2] - first[2])
        changes[original + "_to_" + after] += 1
    return {
        "attempts": len(attempts),
        "retried_windows": sum(len(g) > 1 for g in groups.values()),
        "max_attempts": max(map(len, groups.values()), default=0),
        "revocations": sum(item[-1] == "revoked" for item in attempts),
        "first_revoked": sum(changes.values()),
        "changes": {
            a + "_to_" + b: changes[a + "_to_" + b]
            for a in ("correct", "error")
            for b in ("correct", "error", "stopped")
        },
        "extra_wait_ms": _ms(extra),
    }


def metrics(x, y, items, lag):
    terminal = [a[:5] for a in items if a[-1] != "revoked"]
    result = score(x, y, terminal, lag)
    if result["issued"] != sum(a[-1] == "sent" for a in items):
        raise ValueError("command preemption disagrees with scoring")
    return {"paired": paired(y, items, lag), "terminal": result}


def predictions(stream, lag, retries, model, saved):
    # Every learned path is a prefix of the always-retry path within each
    # window. Query all its contradictions in one batch. Queries are read
    # only by the pointwise head, never by the recurrent update.
    data, times, sources, _ = stream
    until = times.copy()
    keys = []
    for episode, _, at, _, action, status in retries:
        if status != "revoked":
            continue
        due = at + lag
        row = times[episode]
        j = int(np.searchsorted(row[row >= 0], due, side="right")) - 1
        if j < 0 or row[j] <= at or data[episode, j, action - 1]:
            raise ValueError("no fresh contradiction")
        until[episode, j] = due
        keys.append((episode, j, action, due))
    if model is not None and keys:
        p = gate.probabilities(model, data, times, sources, until)
        values = [round(float(p[i, j, a - 1]), 6) for i, j, a, _ in keys]
    else:
        values = [] if model is not None else saved
    if not all(type(v) is float and 0 <= v <= 1 for v in values):
        raise ValueError("invalid availability probability")
    lookup = dict(zip(keys, values, strict=True))
    return values, lookup


def compare(stream, lag, x, y, baseline, models=None, saved=None):
    horizon = len(y[0]) * STEP_US
    logs = {k: queue(*stream, lag, k, horizon) for k in RULES[:-1]}
    if [row[:5] for row in logs["keep"]] != baseline["proposals"]:
        raise ValueError("changed baseline proposals")
    values = {}
    for mode in gate.MODES:
        model = models[mode] if models is not None else None
        cached = saved[mode] if saved is not None else None
        values[mode], lookup = predictions(stream, lag, logs["retry"], model, cached)
        logs[mode] = queue(
            *stream, lag, "learned", horizon, lambda *key, table=lookup: table[key]
        )
    stats = {k: metrics(x, y, v, lag) for k, v in logs.items()}
    if lag in d.LAGS and stats["keep"]["terminal"] != baseline["scores"][str(lag)]:
        raise ValueError("baseline scores did not reproduce")
    return {"probabilities": values, "attempts": logs, "stats": stats}


def run(archive=None):
    """When replaying, use only probabilities from the supplied archive."""
    torch.set_num_threads(1)
    with gzip.open(BASE, "rt") as handle:
        previous = json.load(handle)
    d.verify(previous)
    report = {"prior": d.ev.sha256(BASE.read_bytes()).hexdigest(), "runs": []}
    for idx, ((seed, vision, _, schedules), trial) in enumerate(
        zip(d.experiments(), previous["runs"], strict=True)
    ):
        models = {m: gate.fit(seed, m) for m in gate.MODES} if archive is None else None
        groups = {}
        for name, x, y in delivery.worlds():
            obs = delivery.visual(x, vision)
            for key, track in schedules.items():
                group = f"{name}/{key}"
                old = trial["groups"][group]
                actions = d.ev.control.decisions(old["arrival_actions"])
                stream = (*build(obs, track, "arrival"), actions)
                groups[group] = {}
                for lag in LAGS:
                    saved = (
                        archive["runs"][idx]["groups"][group][str(lag)]["probabilities"]
                        if archive is not None
                        else None
                    )
                    groups[group][str(lag)] = compare(
                        stream, lag, x, y, old["arrival"], models, saved
                    )
        report["runs"].append({"seed": seed, "groups": groups})
    return report


def verify(report, refit=False):
    expected = run(None if refit else report)
    if expected != report:
        raise ValueError("revision replay disagreed with archive")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, default=OUT / "revisions.json.gz")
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
