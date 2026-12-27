"""Exact visual reuse on synthetic interrupted streams, independent of wall time."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import pairwise, product
from pathlib import Path

from . import band_stream as inputs
from .band_reader import BandReader
from .source_memory import Frame, Memory
from .source_report import metrics
from .source_scene import CONTROL
from .source_status import lock, score
from .source_study import check, encode

VERSION = "openskydive.flow.band_study.v1"


def read_stream(commands, stream, mode, clock=None, *, factory=BandReader, trace=None):
    """The only online inputs are released commands and individual images.

    Record read + policy time when explicitly requested. Neither labels
    nor the measured times feed the decisions.
    """
    memory = Memory("fresh")
    reader = factory(mode)
    step = 0
    proposals, hits, updated, times = [], [], [], []
    for i, s in enumerate(stream):
        if clock:
            begin = clock()
        found = reader.read(s.rgb)
        if clock:
            decoded = clock()
        while step < len(commands) and commands[step].at <= s.at:
            c = commands[step]
            memory.command(c.at, c.op, c.target)
            step += 1
        p = memory.observe(s.at, Frame(s.source, s.start, "fast", found))
        if clock:
            done = clock()
            times.append([decoded - begin, done - decoded])
        if p is not None:
            proposals.append((i, p))
        hits.append(found)
        updated.append(trace(reader) if trace else sum(1 << j for j in reader.updated))
    return hits, proposals, updated, times


def encode_hits(found):
    return [[h.target, h.x, h.y] for h in found]


def encode_stream(stream, decisions):
    return [[stream[i].at, p.target, p.x, p.y, p.source, p.start] for i, p in decisions]


def evaluate(case, name, stream, mode, decisions):
    """Open ground truth only after the full stream has been processed."""
    t = case.timing
    bounds = [t.commands[4].at, t.commands[5].at, t.end]
    return [
        score(case, name, slot, lock(stream, decisions, lo, hi), mode)
        for slot, (lo, hi) in enumerate(pairwise(bounds))
    ]


def trajectory(case, name, link, background, images):
    gate, stream = inputs.prepare(case.timing, link, images)
    records = {}
    reference = None
    for mode in inputs.MODES:
        hits, outputs, refreshed, _ = read_stream(case.timing.commands, stream, mode)
        timeline = encode_stream(stream, outputs)
        windows = evaluate(case, name, stream, mode, outputs)
        if reference is None:
            reference = hits, timeline, windows
        expected, events, scores = reference
        mismatches = [
            [s.source, encode_hits(e), encode_hits(h)]
            for s, e, h in zip(stream, expected, hits, strict=True)
            if e != h
        ]
        records[mode] = {
            "hit_sha256": sha256(encode([encode_hits(h) for h in hits])).hexdigest(),
            "wrong_reads": mismatches,
            "updated": bytes(refreshed).hex(),
            "proposal_sha256": sha256(encode(timeline)).hexdigest(),
            "timeline": timeline if mode == "dense" or timeline != events else None,
            "changed_stream": timeline != events,
            "changed_windows": [i for i in range(2) if scores[i] != windows[i]],
            "windows": windows,
        }
    return {
        "split": case.layout.split,
        "index": case.layout.index,
        "scene": name,
        "link": link,
        "background": background,
        "gate": gate,
        "rgb_sha256": inputs.rgb_digest(stream),
        "arms": records,
    }


def cell_name(row):
    return "/".join(row[k] for k in ("split", "link", "background"))


def validate_row(row):
    """Reject internally inconsistent summaries before any group comparison."""
    dense = row["arms"]["dense"]
    accepted = [i for _, i, flag in row["gate"] if flag == "read"]
    if (
        not accepted
        or accepted != sorted(set(accepted))
        or any(v not in ("read", "old", "expired") for _, _, v in row["gate"])
    ):
        raise ValueError("invalid source admission")
    for mode, r in row["arms"].items():
        masks = bytes.fromhex(r["updated"])
        if len(masks) != len(accepted) or masks[0] != 63 or any(m > 63 for m in masks):
            raise ValueError("incomplete refresh record")
        if mode == "dense" and any(m != 63 for m in masks):
            raise ValueError("dense reader skipped an observation")
        if mode == "frame" and any(m not in (0, 63) for m in masks):
            raise ValueError("invalid whole-frame update")
        if len(r["windows"]) != 2:
            raise ValueError("missing return")
        if bool(r["wrong_reads"]) != (r["hit_sha256"] != dense["hit_sha256"]):
            raise ValueError("wrong hit differences")
        if any(i not in accepted or a == b for i, a, b in r["wrong_reads"]):
            raise ValueError("unsupported hit difference")
        timeline = r["timeline"] if r["timeline"] is not None else dense["timeline"]
        if sha256(encode(timeline)).hexdigest() != r["proposal_sha256"] or r[
            "changed_stream"
        ] != (timeline != dense["timeline"]):
            raise ValueError("wrong proposal differences")
        if r["changed_windows"] != [
            i for i in range(2) if r["windows"][i] != dense["windows"][i]
        ]:
            raise ValueError("wrong return differences")


def expected_gates(cases):
    """Bind every delivery, including rejections, to the frozen input clock."""
    gates = {}
    for case in cases:
        for link, params in inputs.LINKS.items():
            plan = inputs.scenes.schedule(case.timing, *params)
            gates[case.layout.split, case.layout.index, link] = encode(
                list(inputs.select(case.timing, plan))
            )
    return gates


def summarize(rows):
    gates = expected_gates(inputs.design())
    groups = defaultdict(list)
    missing = set(
        product(
            ("old", "new"),
            range(32),
            inputs.scenes.SCENES,
            inputs.LINKS,
            inputs.BACKGROUNDS,
        )
    )
    quiet = {}
    for row in rows:
        key = tuple(row[k] for k in ("split", "index", "scene", "link"))
        address = (*key, row["background"])
        if type(row["index"]) is not int or address not in missing:
            raise ValueError("unknown or duplicate trajectory")
        missing.remove(address)
        if set(row["arms"]) != set(inputs.MODES):
            raise ValueError("missing arm")
        if encode(row["gate"]) != gates[row["split"], row["index"], row["link"]]:
            raise ValueError("inconsistent arrival plan")
        validate_row(row)
        dense = row["arms"]["dense"]
        if row["background"] == "quiet":
            quiet[key] = dense
        elif dense != quiet.get(key):
            raise ValueError("background changed dense reading or decisions")
        prefix = cell_name(row)
        groups[prefix + "/" + row["scene"]].append(row)
        if row["scene"] != CONTROL:
            groups[prefix].append(row)

    if missing:
        raise ValueError("missing trajectory")
    passed = {mode: True for mode in ("frame", "halo")}
    summary = {}
    for name, grouped in groups.items():
        deliveries = Counter(k for row in grouped for _, _, k in row["gate"])
        per_arm = {}
        for mode in inputs.MODES:
            reports = [row["arms"][mode] for row in grouped]
            counts = metrics([w for r in reports for w in r["windows"]])
            updates = [v for r in reports for v in bytes.fromhex(r["updated"])]
            if len(updates) != deliveries["read"] or any(v > 63 for v in updates):
                raise ValueError("incomplete refresh record")
            counts.update(
                changed_reads=sum(len(r["wrong_reads"]) for r in reports),
                changed_streams=sum(r["changed_stream"] for r in reports),
                changed_windows=sum(len(r["changed_windows"]) for r in reports),
                bands_refreshed=sum(v.bit_count() for v in updates),
                full_refresh=updates.count(63),
                no_refresh=updates.count(0),
            )
            if mode in passed and any(
                counts[k]
                for k in ("changed_reads", "changed_streams", "changed_windows")
            ):
                passed[mode] = False
            per_arm[mode] = counts
        summary[name] = {"delivery": dict(deliveries), "arms": per_arm}
    return {"exact": passed, "groups": summary}


def run():
    cases = inputs.design()
    rows = []
    for case in cases:
        for name in inputs.scenes.SCENES:
            for background in inputs.BACKGROUNDS:
                images = inputs.paint(case, name, background)
                for link in inputs.LINKS:
                    rows.append(trajectory(case, name, link, background, images))
    if len(rows) != 64 * 9 * 2 * 3:
        raise ValueError("incomplete design")
    return {
        "format": VERSION,
        "design": [inputs.describe(c) for c in cases],
        "episodes": rows,
        "summary": summarize(rows),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    paths = cli.add_mutually_exclusive_group(required=True)
    paths.add_argument("--output", type=Path)
    paths.add_argument("--verify", type=Path)
    args = cli.parse_args()
    result = run()
    raw = encode(result)
    if args.output:
        with args.output.open("xb") as out:
            out.write(gzip.compress(raw, compresslevel=6, mtime=0))
    check(args.verify or args.output, raw)
    print("Uncompressed SHA-256", sha256(raw).hexdigest())
    print(json.dumps(result["summary"]["exact"]))


if __name__ == "__main__":
    main()
