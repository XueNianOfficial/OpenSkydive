"""Measure prepared mask streams or verify a stored four-order timing panel."""

import argparse
import gzip
import json
import platform
from collections import defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import PIL

from . import band_stream as base
from . import band_time as clocks
from . import mask_stream as inputs
from . import mask_study as study
from .band_study import cell_name
from .source_study import encode

VERSION = "openskydive.flow.mask_time.v1"
DEFAULT = Path(__file__).resolve().parents[2] / "research/flow/mask_study.json.gz"
ORDERS = tuple(
    tuple(inputs.MEASURED[i] for i in indices)
    for indices in ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
)


def summarize(rows):
    groups = defaultdict(list)
    for args, row in zip(inputs.schedule(inputs.design(), True), rows, strict=True):
        if type(row["index"]) is not int or clocks.identity(*args) != clocks.key(row):
            raise ValueError("unexpected episode or order")
        case, _, link, _ = args
        if any(type(i) is not int for i in row["sources"]) or row[
            "sources"
        ] != clocks.indices(case, link):
            raise ValueError("unpaired sources")
        groups[cell_name(row)].append(row)
    table = {
        name: clocks.group_summary(
            group, orders=ORDERS, candidate="stripe", references=("bytes", "halo")
        )
        for name, group in groups.items()
    }
    if len(table) != 16 or any(v["trajectories"] != 64 for v in table.values()):
        raise ValueError("incomplete timing panel")
    return {
        "timing_passed": all(
            v["gate"] for k, v in table.items() if k.endswith("/wash")
        ),
        "groups": table,
    }


def reference(path):
    with gzip.open(path) as f:
        raw = f.read()
    data = json.loads(raw)
    if (
        data["format"] != study.VERSION
        or encode(data["design"]) != encode([base.describe(c) for c in inputs.design()])
        or study.summarize(data["episodes"]) != data["summary"]
    ):
        raise ValueError("unexpected semantic format or summary")
    return sha256(raw).hexdigest(), {clocks.key(r): r for r in data["episodes"]}


def measure(case, name, link, background, expected):
    images = inputs.paint(case, name, background)
    gate, stream = base.prepare(case.timing, link, images)
    if base.rgb_digest(stream) != expected["rgb_sha256"] or encode(gate) != encode(
        expected["gate"]
    ):
        raise ValueError("different inputs")
    rounds = []
    for order in ORDERS:
        runs = []
        for mode in order:
            meta, _, _, deltas = study.process(
                case.timing.commands, stream, mode, perf_counter_ns
            )
            if any(v != expected["arms"][mode][k] for k, v in meta.items()):
                raise ValueError("timed reader changed its outputs or work")
            runs.append(deltas)
        rounds.append(runs)
    return {
        "split": case.layout.split,
        "index": case.layout.index,
        "scene": name,
        "link": link,
        "background": background,
        "sources": [s.source for s in stream],
        "rounds": rounds,
    }


def run(digest, records):
    cases = inputs.design()
    start = datetime.now(UTC).isoformat()
    warm = cases[62]
    _, stream = base.prepare(
        warm.timing, "ordinary", inputs.paint(warm, "steady", "wash")
    )
    for mode in inputs.MEASURED:
        study.process(warm.timing.commands, stream, mode, perf_counter_ns)
    rows = [
        measure(*args, records[clocks.identity(*args)])
        for args in inputs.schedule(cases, True)
    ]
    end = datetime.now(UTC).isoformat()
    return {
        "format": VERSION,
        "semantic_sha256": digest,
        "clock": "perf_counter_ns",
        "orders": ORDERS,
        "environment": {
            "os": platform.system(),
            "arch": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "start_utc": start,
            "stop_utc": end,
        },
        "episodes": rows,
        "summary": summarize(rows),
    }


def verify(raw, digest):
    data = json.loads(raw)
    if (
        data["format"] != VERSION
        or data["clock"] != "perf_counter_ns"
        or data["orders"] != [list(o) for o in ORDERS]
        or data["semantic_sha256"] != digest
    ):
        raise ValueError("unexpected clock, identity or order")
    if data["summary"] != summarize(data["episodes"]) or encode(data) != raw:
        raise ValueError("inconsistent timing summary")
    return data["summary"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    paths = cli.add_mutually_exclusive_group(required=True)
    paths.add_argument("--output", type=Path)
    paths.add_argument("--verify", type=Path)
    cli.add_argument("--study", type=Path, default=DEFAULT)
    args = cli.parse_args()
    digest, records = reference(args.study)
    if args.output:
        with args.output.open("xb") as f:
            f.write(
                gzip.compress(encode(run(digest, records)), compresslevel=6, mtime=0)
            )
    with gzip.open(args.verify or args.output) as f:
        raw = f.read()
    summary = verify(raw, digest)
    print("Uncompressed SHA-256", sha256(raw).hexdigest())
    print("Wash timing passed", summary["timing_passed"])


if __name__ == "__main__":
    main()
