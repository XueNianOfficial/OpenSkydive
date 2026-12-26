"""Re-evaluate marker evidence separately from fast glyph candidate detection."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from . import band_stream as base
from . import band_study as replay
from . import mask_stream as inputs
from .band_reader import BandReader
from .band_time import identity, key
from .mask_reader import MaskReader
from .source_report import metrics, paired
from .source_scene import CONTROL
from .source_study import check, encode

ACTIONS = {"full": "F", "markers": "M", "same": "S", "reuse": "R", "partial": "P"}
EXACT = ("bytes", "halo", "shape", "stripe")
VERSION = "openskydive.flow.mask_study.v1"


def factory(mode):
    if mode in ("dense", "halo"):
        return BandReader(mode)
    return MaskReader(mode)


def trace(reader):
    if isinstance(reader, BandReader):
        return "F" if len(reader.updated) == 6 else ("P" if reader.updated else "S")
    return ACTIONS[reader.action]


def process(commands, stream, mode, clock=None):
    hits, proposals, work, times = replay.read_stream(
        commands, stream, mode, clock, factory=factory, trace=trace
    )
    ordered = [replay.encode_hits(h) for h in hits]
    timeline = replay.encode_stream(stream, proposals)
    metadata = {
        "work": "".join(work),
        "hit_sha256": sha256(encode(ordered)).hexdigest(),
        "proposal_sha256": sha256(encode(timeline)).hexdigest(),
    }
    return metadata, ordered, proposals, times


def trajectory(case, name, link, background, images):
    gate, stream = base.prepare(case.timing, link, images)
    records = {}
    for mode in inputs.MODES:
        meta, ordered, outputs, _ = process(case.timing.commands, stream, mode)
        timeline = replay.encode_stream(stream, outputs)
        windows = replay.evaluate(case, name, stream, mode, outputs)
        if mode == "dense":
            dense_reads, dense_timeline = ordered, timeline
        records[mode] = {
            **meta,
            "changes": [
                [sample.source, expected, actual]
                for sample, expected, actual in zip(
                    stream, dense_reads, ordered, strict=True
                )
                if expected != actual
            ],
            "timeline": timeline
            if mode == "dense" or timeline != dense_timeline
            else None,
            "windows": windows,
        }
    return {
        "split": case.layout.split,
        "index": case.layout.index,
        "scene": name,
        "link": link,
        "background": background,
        "gate": gate,
        "rgb_sha256": base.rgb_digest(stream),
        "arms": records,
    }


def validate(row):
    if set(row["arms"]) != set(inputs.MODES):
        raise ValueError("unpaired reader")
    accepted = [i for _, i, reason in row["gate"] if reason == "read"]
    if not accepted or accepted != sorted(set(accepted)):
        raise ValueError("nonmonotone sources")
    dense = row["arms"]["dense"]
    allowed = {
        "bytes": "FS",
        "shape": "FSM",
        "stripe": "FSMR",
        "approved": "FSMR",
        "halo": "FSP",
        "dense": "F",
    }
    for name, arm in row["arms"].items():
        work = arm["work"]
        if (
            len(work) != len(accepted)
            or work[0] != "F"
            or set(work) - set(allowed[name])
            or len(arm["windows"]) != 2
        ):
            raise ValueError("invalid read trace or return count")
        if bool(arm["changes"]) != (arm["hit_sha256"] != dense["hit_sha256"]):
            raise ValueError("inconsistent hit digests")
        if any(i not in accepted or a == b for i, a, b in arm["changes"]):
            raise ValueError("invalid witness")
        timeline = arm["timeline"] if arm["timeline"] is not None else dense["timeline"]
        if (
            type(timeline) is not list
            or sha256(encode(timeline)).hexdigest() != arm["proposal_sha256"]
        ):
            raise ValueError("inconsistent proposal digest")


def group(rows):
    arms = {}
    windows = [
        {m: r["arms"][m]["windows"][i] for m in inputs.MODES}
        for r in rows
        for i in (0, 1)
    ]
    for mode in inputs.MODES:
        records = [r["arms"][mode] for r in rows]
        stats = metrics([w[mode] for w in windows])
        stats.update(
            decisions=dict(Counter(s for arm in records for s in arm["work"])),
            changed_reads=sum(len(arm["changes"]) for arm in records),
            changed_streams=sum(
                r["arms"][mode]["proposal_sha256"]
                != r["arms"]["dense"]["proposal_sha256"]
                for r in rows
            ),
            changed_returns=sum(w[mode] != w["dense"] for w in windows),
        )
        arms[mode] = stats
    return {
        "arms": arms,
        "dense_to_approved": paired(windows, "dense", "approved"),
        "deliveries": dict(Counter(reason for r in rows for _, _, reason in r["gate"])),
    }


def summarize(rows):
    groups = defaultdict(list)
    quiet = None
    for spec, row in zip(inputs.schedule(inputs.design()), rows, strict=True):
        if type(row["index"]) is not int or identity(*spec) != key(row):
            raise ValueError("wrong case or order")
        validate(row)
        # Arrival times and rejection causes are part of the causal evidence.
        # Agreement across backgrounds alone cannot verify an altered schedule.
        case, _, link, _ = spec
        plan = inputs.markers.schedule(case.timing, *base.LINKS[link])
        if encode(row["gate"]) != encode(list(base.select(case.timing, plan))):
            raise ValueError("inconsistent arrival plan")
        observed = (row["gate"], row["arms"]["dense"])
        if row["background"] == "quiet":
            quiet = observed
        elif quiet != observed:
            raise ValueError("disturbance changed acceptance or dense outcome")
        label = replay.cell_name(row)
        groups[label + "/" + row["scene"]].append(row)
        if row["scene"] != CONTROL:
            groups[label].append(row)
    table = {label: group(cases) for label, cases in groups.items()}
    return {
        "exact": {
            m: all(
                not any(
                    g["arms"][m][k]
                    for k in ("changed_reads", "changed_streams", "changed_returns")
                )
                for g in table.values()
            )
            for m in EXACT
        },
        "groups": table,
    }


def run():
    cases = inputs.design()
    rows = []
    for case in cases:
        for name in inputs.markers.SCENES:
            by_link = {link: [] for link in base.LINKS}
            quiet = base.paint(case, name, "quiet")
            for background in inputs.BACKGROUNDS:
                images = [
                    inputs.disturb(rgb, i, background) for i, rgb in enumerate(quiet)
                ]
                for link in base.LINKS:
                    by_link[link].append(
                        trajectory(case, name, link, background, images)
                    )
            for batch in by_link.values():
                rows.extend(batch)
    return {
        "format": VERSION,
        "design": [base.describe(c) for c in cases],
        "episodes": rows,
        "summary": summarize(rows),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    paths = cli.add_mutually_exclusive_group(required=True)
    paths.add_argument("--output", type=Path)
    paths.add_argument("--verify", type=Path)
    args = cli.parse_args()
    data = run()
    raw = encode(data)
    if args.output:
        with args.output.open("xb") as f:
            f.write(gzip.compress(raw, compresslevel=6, mtime=0))
    check(args.verify or args.output, raw)
    print("Uncompressed SHA-256", sha256(raw).hexdigest())
    print(json.dumps(data["summary"]["exact"]))


if __name__ == "__main__":
    main()
