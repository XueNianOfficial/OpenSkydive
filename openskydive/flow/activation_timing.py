"""Paired CPU timing of batch-one, stateful, arrival-driven decisions."""

import json
from hashlib import sha256
from numbers import Integral
from statistics import median
from time import perf_counter_ns

import torch

MODES = (
    "full",
    "masked",
    "skip",
    "blind",
    "raw",
    "refresh16",
    "refresh32",
    "refresh64",
)
ROUNDS = len(MODES)


def order(index, iteration):
    """Each arm occupies every position and follows each other arm once."""
    return tuple(
        MODES[(index + iteration + j) % ROUNDS] for j in (0, 1, 7, 2, 6, 3, 5, 4)
    )


def _inputs(episodes):
    if not episodes or not all(episodes):
        raise ValueError("need nonempty episodes")
    h = sha256()
    for episode in episodes:
        row = []
        last = -1
        for obs, now, source in episode:
            if (
                obs.device.type != "cpu"
                or any(
                    isinstance(t, bool) or not isinstance(t, Integral)
                    for t in (now, source)
                )
                or not last < int(now)
                or not -1 <= int(source) <= int(now)
            ):
                raise ValueError("expected unpadded CPU arrivals")
            last = int(now)
            row.append([str(obs.dtype), obs.tolist(), int(now), int(source)])
        h.update(
            json.dumps(row, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        )
    return h.hexdigest()


def _run(episode, factory, mode, timed):
    stream = factory(mode)
    durations = []
    decisions = bytearray()
    for obs, now, source in episode:
        if timed:
            start = perf_counter_ns()
        logits = stream.step(obs, now, source)
        if timed:
            durations.append(perf_counter_ns() - start)
        reused, executed = stream.reused, stream.executed
        if (
            logits.shape != (5,)
            or logits.device.type != "cpu"
            or type(reused) is not bool
            or type(executed) is not bool
            or (mode in ("full", "raw") and reused)
            or executed != (mode in ("full", "masked") or not reused)
        ):
            raise ValueError("invalid decision or execution flags")
        # Bits 0..2 hold the action, 3 is cache reuse and 4 is execution.
        decisions.append(int(logits.argmax()) + 8 * reused + 16 * executed)
        del logits
    return bytes(decisions), durations


def _warm(episodes, factory):
    digest = _inputs(episodes)
    h = sha256()
    reference = []
    for i, episode in enumerate(episodes):
        row = {name: _run(episode, factory, name, False)[0] for name in order(i, -1)}
        if any(
            (a & 15) != (b & 15)
            for a, b in zip(row["skip"], row["masked"], strict=True)
        ):
            raise ValueError("skip and masked actions or reuse differ")
        if row["raw"] != row["full"]:
            raise ValueError("raw and full disagree")
        for name in MODES:
            h.update(row[name])
        reference.append(row)
    return {"inputs": digest, "decisions": h.hexdigest()}, reference


@torch.inference_mode()
def measure(episodes, factory):
    """Warm all episodes once. Construct a fresh stream for each timed pass."""
    signatures, reference = _warm(episodes, factory)
    samples = []
    for r in range(ROUNDS):
        for i, episode in enumerate(episodes):
            for name in order(i, r):
                decisions, ns = _run(episode, factory, name, True)
                if decisions != reference[i][name]:
                    raise ValueError("timed actions or execution flags changed")
                samples.append([r, i, name, ns])
    if signatures["inputs"] != _inputs(episodes):
        raise ValueError("input modified during measurement")
    return {**signatures, "samples": samples}


@torch.inference_mode()
def report(episodes, factory, data):
    """Rebuild untimed decisions and summarize the archived timings.

    P50 is the median. P95 uses nearest rank. Each pair is one episode
    in one round, with equal times counted in the denominator only.
    """
    signatures, reference = _warm(episodes, factory)
    if (
        type(data) is not dict
        or set(data) != {"samples", *signatures}
        or any(data[k] != v for k, v in signatures.items())
        or type(data["samples"]) is not list
        or len(data["samples"]) != len(episodes) * ROUNDS * len(MODES)
    ):
        raise ValueError("changed input, warm-up decisions or sample count")
    samples = iter(data["samples"])
    values = {name: [] for name in MODES}
    differences = {"full": [], "masked": [], "raw": []}
    for r in range(ROUNDS):
        for i, episode in enumerate(episodes):
            totals = {}
            for name in order(i, r):
                row = next(samples)
                if (
                    type(row) is not list
                    or len(row) != 4
                    or type(row[0]) is not int
                    or type(row[1]) is not int
                    or row[:3] != [r, i, name]
                    or type(row[3]) is not list
                    or len(row[3]) != len(episode)
                    or any(type(t) is not int or t < 0 for t in row[3])
                ):
                    raise ValueError("invalid sample order or step timings")
                values[name].extend(row[3])
                totals[name] = sum(row[3])
            for name, deltas in differences.items():
                deltas.append(totals["skip"] - totals[name])
    arms = {}
    for name, times in values.items():
        codes = b"".join(row[name] for row in reference)
        arms[name] = {
            "n": len(times),
            "executed": ROUNDS * sum(bool(v & 16) for v in codes),
            "reused": ROUNDS * sum(bool(v & 8) for v in codes),
            "total_ns": sum(times),
            "p50_ns": median(times),
            "p95_ns": sorted(times)[(95 * len(times) - 1) // 100],
        }
    return {
        "arms": arms,
        "paired": {
            name: {
                "pairs": len(ds),
                "median_skip_minus_control_ns": median(ds),
                "skip_faster": sum(t < 0 for t in ds),
                "win_rate": sum(t < 0 for t in ds) / len(ds),
            }
            for name, ds in differences.items()
        },
    }
