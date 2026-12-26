"""Single-call CPU timings on identical post-rejection inputs."""

import json
from hashlib import sha256
from statistics import median
from time import perf_counter_ns

ARMS = ("unit", "analytic", "dense", "routed")
MATCHED = ("unit", "analytic", "masked", "routed")


def order(index, iteration, arms=ARMS):
    """Balance both position and immediate predecessor over each four rounds."""
    return tuple(arms[(index + iteration + k) % 4] for k in (0, 1, 3, 2))


def _reference(items, route, rounds, arms):
    if not items or type(rounds) is not int or rounds <= 0 or rounds % 4:
        raise ValueError("need inputs and complete four-round blocks")
    outputs = []
    for i, (history, residual) in enumerate(items):
        row = {}
        for name in order(i, -1, arms):
            delta, invoked = route(name, history, residual)
            if (
                type(invoked) is not bool
                or not isinstance(delta, tuple)
                or len(delta) != 2
            ):
                raise ValueError("invalid route output")
            row[name] = (delta, invoked)
        if arms == MATCHED and row["masked"][0] != row["routed"][0]:
            raise ValueError("matched policies issued different commands")
        outputs.append(row)
    payload = json.dumps([items, outputs], separators=(",", ":"), sort_keys=True)
    return outputs, sha256(payload.encode()).hexdigest()


def measure(items, route, rounds=4, *, arms=ARMS):
    """Warm once on the full batch, then time only the callback, one item at a time."""
    reference, digest = _reference(items, route, rounds, arms)
    samples = []
    for r in range(rounds):
        for i, (history, residual) in enumerate(items):
            calls = []
            for name in order(i, r, arms):
                start = perf_counter_ns()
                output = route(name, history, residual)
                ns = perf_counter_ns() - start
                expected = reference[i][name]
                if output != expected or output[1] is not expected[1]:
                    raise ValueError("timed route differs from warm-up")
                calls.append([name, ns, output[1]])
                del output
            samples.append([r, i, calls])
    return {"rounds": rounds, "reference": digest, "samples": samples}


def report(items, route, data, *, arms=ARMS):
    """Replay inputs and validate ordering and calls. Durations are observations."""
    if type(data) is not dict or set(data) != {"rounds", "reference", "samples"}:
        raise ValueError("invalid timing archive")
    rounds, samples = data["rounds"], data["samples"]
    reference, digest = _reference(items, route, rounds, arms)
    if (
        data["reference"] != digest
        or type(samples) is not list
        or len(samples) != rounds * len(items)
    ):
        raise ValueError("unmatched inputs, outputs or sample count")
    values = {name: [] for name in arms}
    baseline = arms[2]
    differences = []
    for j, row in enumerate(samples):
        r, i = divmod(j, len(items))
        if (
            type(row) is not list
            or len(row) != 3
            or type(row[0]) is not int
            or type(row[1]) is not int
            or row[:2] != [r, i]
            or type(row[2]) is not list
        ):
            raise ValueError("invalid timing row")
        pair = {}
        for name, call in zip(order(i, r, arms), row[2], strict=True):
            if (
                type(call) is not list
                or len(call) != 3
                or call[0] != name
                or type(call[1]) is not int
                or call[1] < 0
                or call[2] is not reference[i][name][1]
            ):
                raise ValueError("invalid call order, timing or invocation")
            pair[name] = call[1]
            values[name].append(call[1])
        differences.append(pair["routed"] - pair[baseline])
    return {
        "pairs": len(differences),
        "arms": {
            name: {
                "n": len(times),
                "total_ns": sum(times),
                "invoked": rounds * sum(row[name][1] for row in reference),
                "p50_ns": median(times),
                "p95_ns": sorted(times)[(95 * len(times) - 1) // 100],
            }
            for name, times in values.items()
        },
        f"median_routed_minus_{baseline}_ns": median(differences),
        "routed_faster": sum(delta < 0 for delta in differences),
    }
