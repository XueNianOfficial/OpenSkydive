"""Build an offline Refer comparison from the already-public evaluation package.

Recreate the registered dialogue and pointer rules, check all public per-example
counts and validate every source image before packing selected examples.
No visual or language inference is performed here.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import gzip
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from tools.refer_evidence import load, read_group, sha
from ..refer.audit_deck import frame_id, material, scene
from ..refer.canvas import CASES, SIZE, START, composite
from ..refer.dialog import CONDITIONS, HORIZON, PERIOD_NS, POLICIES, SCRIPT_MS, replay
from ..refer.judge import LAGS, TYPES, oracle, outcome, query
from ..refer.score_metrics import FLAGS, FIELDS, counterfactual

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "research/refer_evidence/evaluation"
OUTPUT = ROOT / "research/refer_evidence/replay/refer.json.gz"
MANIFEST = "9017a12ed2b92916f1b1021047113f818354033459be3f3f25cd8e408c1946b4"
PICKS = (5, 22, 4, 0, 21, 14, 10, 19)
STYLE = "challenge"
TILE, WIDTH = 16, 32


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


class Tiles:
    """Lossless deduplication across clean snapshots, composites and current views."""
    def __init__(self):
        self.tiles = {}

    def encode(self, rgb):
        if rgb.shape != (SIZE[1], SIZE[0], 3) or rgb.dtype != np.uint8:
            raise ValueError("Unexpected Refer frame")
        blocks = rgb.reshape(SIZE[1]//TILE, TILE, SIZE[0]//TILE, TILE, 3).transpose(0, 2, 1, 3, 4)
        return [self.tiles.setdefault(b.tobytes(), len(self.tiles)) for row in blocks for b in row]

    def atlas(self):
        img = Image.new("RGB", (WIDTH*TILE, (len(self.tiles)+WIDTH-1)//WIDTH*TILE))
        for content, i in self.tiles.items():
            img.paste(Image.frombytes("RGB", (TILE, TILE), content), (i%WIDTH*TILE, i//WIDTH*TILE))
        stream = io.BytesIO()
        img.save(stream, format="PNG", compress_level=5)
        return base64.b64encode(stream.getvalue()).decode("ascii")


def _turns(record, label):
    first, reply, flip = record["first"], record["reply"], label["flip"]
    for policy in POLICIES:
        for delay in SCRIPT_MS:
            turn = replay(first, reply, policy, reply_ms=delay)
            if delay == 600:
                yield "main", "learned", flip, turn
                yield "ncc_main", "ncc", flip, turn
            else:
                yield str(delay), "learned", flip, turn
        for condition in CONDITIONS[1:]:
            yield condition, "learned", flip, replay(first, reply, policy, condition)
        if label["first"] == "unsure":
            yield "flipped", "learned", not flip, replay(first, reply, policy)
    turn = dict(oracle(first, reply, label), policy="oracle")
    yield "oracle", "learned", flip, turn
    yield "ncc_oracle", "ncc", flip, turn


def _lookup(table, case, turn, flip, method):
    if turn["intent"] not in TYPES:
        return None
    index, order = query(turn["intent"])
    if not order and not (turn["asked"] and turn["reply_adopted"]):
        raise ValueError("A shape needs a valid reply")
    route = "order" if order else "ink"+str(int(flip))
    return table[(case, route, 40211, method, index)]


def _audit(counts, pairings, rank, case, spec, result):
    arm, turn = spec["arm"], spec["turn"]
    cell = counts[(arm, turn["policy"])]
    c = dict(result, i=rank, arm=arm, case=case, policy=turn["policy"], flip=int(spec["flip"]))
    for key in ("reply_received", "reply_submitted", "pending", "unsupported"):
        c[key] = int(turn[key])
    cell.update({k: c.get(k, 0) for k in FLAGS})
    cell["n"] += 1
    cell["available"] += int(c["required"] != "unsure" and not c["absent"])
    cell["strict_"+str(c["lag"])] += c["strict"]
    cell["wrong"] += c["wrong_up"] + c["wrong_cancel"]
    cell["fault_absent"] += c["absent"] and c["wrong_up"]
    cell["placed"] += c["visible"] and c["up"]
    cell["visually_rejected"] += c["visible"] and c["rejected"]
    cell["placed_on_time"] += c["visible"] and c["strict"]
    intervention = counterfactual({k: str(v) for k, v in c.items()}, cell, pairings)
    if intervention:
        counts[("flipped", turn["policy"])].update(intervention)


def _case(rank, item, label, record, hashes, cards, nonce):
    if not item["id"] == record["id"] == label["id"]:
        raise ValueError("Question, label and language record do not match")
    need = label["first"] == "unsure"
    target = label["reply"] if need else label["first"]
    patches = material(STYLE, rank, nonce)
    table = read_group(SOURCE, STYLE, rank)
    lanes = {arm+"/"+turn["policy"]: dict(arm=arm, method=method, flip=flip, turn=turn)
             for arm, method, flip, turn in _turns(record, label)}
    counts, pairings, tiles, dedup = defaultdict(Counter), {}, Tiles(), {}
    clean, annotated, scenes, trails = None, {}, {}, []
    for case in CASES:
        variants = []
        for flip in (False, True):
            arena = scene(STYLE, rank, nonce, case, flip, patches)
            if frame_id(arena.frame) != hashes[case][int(flip)]:
                raise ValueError("A source frame does not match its public SHA-256")
            variants.append(arena)
            frame = arena.frame
            old = tiles.encode(frame.before)
            ink = tiles.encode(composite(frame.before, frame.overlay))
            if clean is not None and clean != old:
                raise ValueError("Clean history changed")
            clean = old
            if annotated.setdefault(int(flip), ink) != ink:
                raise ValueError("Historical overlay changed")
        if not np.array_equal(variants[0].frame.now, variants[1].frame.now):
            raise ValueError("Ink changed the target frame")
        records = {}
        for key, spec in lanes.items():
            flip, turn, method = spec["flip"], spec["turn"], spec["method"]
            obs = _lookup(table, case, turn, flip, method)
            for lag in LAGS:
                result, trace = outcome(variants[flip], turn, target, lag, obs,
                                        need_question=need, collect_trace=True)
                _audit(counts, pairings, rank, case, spec, result)
                payload = dict(result=result, trace=trace, obs=asdict(obs) if obs else None)
                idx = dedup.setdefault(_json(payload), len(dedup))
                if idx == len(trails):
                    trails.append(payload)
                records.setdefault(lag, {})[key] = idx
        scenes[case] = dict(tiles=tiles.encode(variants[0].frame.now), branches=records)
    if pairings or counts.keys() != cards.keys():
        raise ValueError("Replay did not cover every public condition")
    for key, public in cards.items():
        if any(counts[key][k] != public[k] for k in FIELDS):
            raise ValueError(f"Dialogue and movement counts changed for {rank} {key}")
    return dict(rank=rank, first=item["first"], reply=item["reply"], first_label=label["first"],
                reply_label=label["reply"], flip=label["flip"], record=record,
                clean=clean, annotated=annotated, scenes=scenes, lanes=lanes, trails=trails,
                atlas=tiles.atlas(), proposals=arena.frame.proposals.tolist())


def export(output=OUTPUT):
    if sha(SOURCE/"manifest.json") != MANIFEST:
        raise ValueError("Changed evaluation manifest")
    for name, expected in load(SOURCE/"manifest.json")["files"].items():
        if sha(SOURCE/name) != expected:
            raise ValueError("Changed evaluation asset")
    items, labels = load(SOURCE/"inputs.json")["items"], load(SOURCE/"labels.json")
    frames, lang = load(SOURCE/"frames.json.gz"), load(SOURCE/"language.json.gz")
    nonce = int(load(SOURCE/"deck.json")[STYLE])
    cards = defaultdict(dict)
    with gzip.open(SOURCE/"cards.csv.gz", "rt", encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["track"] != "D" or int(row["i"]) not in PICKS:
                continue
            cards[int(row["i"])][(row["arm"], row["policy"])] = {k: int(row[k]) for k in FIELDS}
    samples = [_case(i, items[i], labels[i], lang["records"][i], frames[f"{STYLE}_{i:03}"],
                     cards[i], nonce) for i in PICKS]
    packet = dict(schema="refer-viewer-v1", manifest=MANIFEST, samples=samples,
                  size=SIZE, start=START, tile=TILE, width=WIDTH, horizon=HORIZON, period_ns=PERIOD_NS,
                  **{k: lang["info"][k] for k in ("question", "first_labels", "reply_labels")})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        file.write(gzip.compress(_json(packet), compresslevel=9, mtime=0))
    print(f"{len(samples)} selected records · {sum(len(x['lanes'])*12 for x in samples)} branches")
    print(f"{output.stat().st_size:,} bytes · {sha(output)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=OUTPUT)
    export(ap.parse_args().output)
