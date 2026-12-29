"""Pair single-thread visual and policy wall times on prepared synthetic frames.

--output makes new measurements. --verify recomputes the summary and checks
the input schedule. Neither path estimates browser or action completion.
"""

import argparse
import gzip
import json
import platform
from collections import defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import PIL

from . import band_stream as inputs
from . import band_study as semantic
from .band_study import cell_name, encode_hits, encode_stream, read_stream
from .source_scene import CONTROL
from .source_study import encode

ORDERS = tuple(
    tuple(inputs.MODES[i] for i in indices)
    for indices in ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
)
VERSION = "openskydive.flow.band_time.v1"
DEFAULT = Path(__file__).resolve().parents[2] / "research/flow/band_study.json.gz"


def p95(values):
    order = sorted(values)
    if not order:
        raise ValueError("no values")
    index, part = divmod((len(order) - 1) * 19, 20)
    if not part:
        return order[index]
    return ((20 - part) * order[index] + part * order[index + 1]) / 20


def schedule():
    for case in inputs.design():
        if case.layout.index >= 8:
            continue
        for name in inputs.scenes.SCENES:
            if name != CONTROL:
                for link in inputs.LINKS:
                    for background in inputs.BACKGROUNDS:
                        yield case, name, link, background


def identity(case, name, link, background):
    return (case.layout.split, case.layout.index, name, link, background)


def key(row):
    return tuple(row[k] for k in ("split", "index", "scene", "link", "background"))


def indices(case, link):
    t = case.timing
    plan = inputs.scenes.schedule(t, *inputs.LINKS[link])
    return [i for _, i, k in inputs.select(t, plan) if k == "read"]


def validate_rounds(rounds, n):
    if type(rounds) is not list or len(rounds) != len(ORDERS):
        raise ValueError("missing order")
    for order in rounds:
        if type(order) is not list or len(order) != len(inputs.MODES):
            raise ValueError("missing arm")
        for run in order:
            if type(run) is not list or len(run) != n:
                raise ValueError("missing source")
            for pair in run:
                if (
                    type(pair) is not list
                    or len(pair) != 2
                    or not all(type(ns) is int and ns >= 0 for ns in pair)
                ):
                    raise ValueError("invalid wall clock")


def source_medians(rounds, n, orders=ORDERS):
    """Do not add separate medians to reconstruct the total."""
    validate_rounds(rounds, n)
    result = {}
    for mode in orders[0]:
        runs = [
            order[modes.index(mode)]
            for modes, order in zip(orders, rounds, strict=True)
        ]
        result[mode] = [
            (
                median(a for a, _ in src),
                median(b for _, b in src),
                median(a + b for a, b in src),
            )
            for src in zip(*runs, strict=True)
        ]
    return result


def group_summary(
    trajectories, *, orders=ORDERS, candidate="halo", references=("dense", "frame")
):
    """Paired summary for four readers in four balanced orders."""
    totals = {mode: [] for mode in orders[0]}
    differences = {mode: [] for mode in references}
    for row in trajectories:
        per_source = source_medians(row["rounds"], len(row["sources"]), orders)
        for mode, data in per_source.items():
            totals[mode].extend(data)
        for ref, samples in differences.items():
            samples.append(
                median(
                    a[2] - b[2]
                    for a, b in zip(per_source[candidate], per_source[ref], strict=True)
                )
            )
    arms = {}
    for mode, readings in totals.items():
        arm = {}
        for i, name in enumerate(("reader", "policy", "total")):
            values = [r[i] for r in readings]
            arm[name + "_p50_ns"] = median(values)
            arm[name + "_p95_ns"] = p95(values)
        arms[mode] = arm
    paired = {k: median(v) for k, v in differences.items()}
    return {
        "trajectories": len(trajectories),
        "sources": len(totals[candidate]),
        "arms": arms,
        "paired": paired,
        "gate": all(
            paired[k] < 0 and arms[candidate]["total_p95_ns"] <= arms[k]["total_p95_ns"]
            for k in differences
        ),
    }


def summarize(rows):
    groups = defaultdict(list)
    for (case, name, link, background), row in zip(schedule(), rows, strict=True):
        if type(row["index"]) is not int or key(row) != identity(
            case, name, link, background
        ):
            raise ValueError("unexpected episode or order")
        if any(type(i) is not int for i in row["sources"]) or row["sources"] != indices(
            case, link
        ):
            raise ValueError("unpaired sources")
        groups[cell_name(row)].append(row)
    table = {name: group_summary(data) for name, data in groups.items()}
    if len(table) != 12 or any(v["trajectories"] != 64 for v in table.values()):
        raise ValueError("incomplete timing design")
    return {
        "timing_passed": all(
            v["gate"] for k, v in table.items() if k.endswith("/ticker")
        ),
        "groups": table,
    }


def semantic_reference(path, cases, study_module):
    """Check the semantic manifest before binding timing data to its bytes.

    The separate study verifier regenerates the pixels and all decisions.
    Here we check the clock, design, report structure and paired counts.
    """
    with gzip.open(path) as f:
        raw = f.read()
    data = json.loads(raw)
    if (
        data["format"] != study_module.VERSION
        or encode(data["design"]) != encode([inputs.describe(c) for c in cases])
        or encode(study_module.summarize(data["episodes"])) != encode(data["summary"])
        or encode(data) != raw
    ):
        raise ValueError("unexpected semantic format, design or summary")
    rows = {key(row): row for row in data["episodes"]}
    return sha256(raw).hexdigest(), rows


def study(path):
    return semantic_reference(path, inputs.design(), semantic)


def measure(case, name, link, background, reference):
    images = inputs.paint(case, name, background)
    gate, stream = inputs.prepare(case.timing, link, images)
    if inputs.rgb_digest(stream) != reference["rgb_sha256"] or encode(gate) != encode(
        reference["gate"]
    ):
        raise ValueError("different measured input")
    rounds = []
    for order in ORDERS:
        iteration = []
        for mode in order:
            hits, proposals, refresh, deltas = read_stream(
                case.timing.commands, stream, mode, perf_counter_ns
            )
            expected = reference["arms"][mode]
            if (
                sha256(encode([encode_hits(h) for h in hits])).hexdigest()
                != expected["hit_sha256"]
                or sha256(encode(encode_stream(stream, proposals))).hexdigest()
                != expected["proposal_sha256"]
                or bytes(refresh).hex() != expected["updated"]
            ):
                raise ValueError("timed semantics differ")
            iteration.append(deltas)
        rounds.append(iteration)
    return {
        "split": case.layout.split,
        "index": case.layout.index,
        "scene": name,
        "link": link,
        "background": background,
        "sources": [s.source for s in stream],
        "rounds": rounds,
    }


def run(digest, reference):
    start = datetime.now(UTC).isoformat()
    warm = inputs.design()[62]
    images = inputs.paint(warm, "steady", "ticker")
    _, stream = inputs.prepare(warm.timing, "ordinary", images)
    for mode in inputs.MODES:
        read_stream(warm.timing.commands, stream, mode, perf_counter_ns)
    episodes = [measure(*args, reference[identity(*args)]) for args in schedule()]
    stop = datetime.now(UTC).isoformat()
    return {
        "format": VERSION,
        "semantic_sha256": digest,
        "clock": "perf_counter_ns",
        "environment": {
            "os": platform.system(),
            "arch": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "start_utc": start,
            "stop_utc": stop,
        },
        "orders": ORDERS,
        "episodes": episodes,
        "summary": summarize(episodes),
    }


def verify(raw, digest):
    data = json.loads(raw)
    if (
        data["format"] != VERSION
        or data["semantic_sha256"] != digest
        or data["clock"] != "perf_counter_ns"
        or data["orders"] != [list(o) for o in ORDERS]
    ):
        raise ValueError("unexpected input identity, format or order")
    if (
        encode(data["summary"]) != encode(summarize(data["episodes"]))
        or encode(data) != raw
    ):
        raise ValueError("summary or canonical bytes differ")
    return data["summary"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    paths = cli.add_mutually_exclusive_group(required=True)
    paths.add_argument("--output", type=Path)
    paths.add_argument("--verify", type=Path)
    cli.add_argument("--study", type=Path, default=DEFAULT)
    args = cli.parse_args()
    digest, reference = study(args.study)
    if args.output:
        with args.output.open("xb") as out:
            out.write(
                gzip.compress(encode(run(digest, reference)), compresslevel=6, mtime=0)
            )
    with gzip.open(args.verify or args.output) as source:
        raw = source.read()
    summary = verify(raw, digest)
    print("Uncompressed SHA-256", sha256(raw).hexdigest())
    print("Ticker timing passed", summary["timing_passed"])


if __name__ == "__main__":
    main()
