"""Reconstruct delayed Refer C actions from immutable language and visual observations."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import gzip
from io import TextIOWrapper
from itertools import product
from pathlib import Path

from .audit import SEEDS, load, save, sha, verified
from .audit_deck import STYLES, frame_id, material, scene
from .bench import VARIANTS, check_manifest, lookup, paths, read_chunk
from .canvas import CASES, SIZES
from .dialog import CONDITIONS, POLICIES, SCRIPT_MS, replay
from .judge import LAGS, TYPES, oracle, outcome, query

CLOCKS = ("first_tick", "ask_tick", "reply_tick", "reply_ready_tick", "invalidated_tick")
SWITCHES = ("reply_received", "reply_submitted", "unsupported", "pending")


@contextmanager
def ledger(path):
    with path.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                                                compresslevel=6, mtime=0) as stream:
        with TextIOWrapper(stream, encoding="utf8", newline="") as file:
            writer = None

            def push(row):
                nonlocal writer
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            yield push


def observation(obs):
    if obs is None:
        return dict(bind_ns=0, locate_ns=0, marker=-1, memory=0, confidence="", margin="")
    return dict(bind_ns=obs.bind_ns, locate_ns=obs.locate_ns,
                marker=-1 if obs.marker is None else obs.marker, memory=obs.memory_bytes,
                confidence=obs.confidence, margin=obs.margin)


def visual_rows(i, style, case, flip, arena, table):
    for (seed, method), intent in product(VARIANTS, TYPES):
        index, by_order = query(intent)
        obs = lookup(table, case, flip, seed, method, index, by_order)
        known = dict(intent=intent, adopted_tick=0, condition="fresh",
                     asked=not by_order, reply_adopted=not by_order)
        base = dict(i=i, style=style, case=case, flip=int(flip), seed=seed, method=method,
                    mode="order" if by_order else "shape", **observation(obs))
        for lag in LAGS:
            effect = outcome(arena, known, intent, lag, obs, need_question=not by_order)
            yield {**base, **effect}


def scripts(first, reply, label, flip):
    """Truth enters the oracle arm and evaluator only, never replay()."""
    if label["flip"] != flip:
        if label["first"] == "unsure":
            for policy in POLICIES:
                yield "flipped", replay(first, reply, policy)
        return
    for policy in POLICIES:
        for ms in SCRIPT_MS:
            yield ("main" if ms == 600 else str(ms)), replay(first, reply, policy, reply_ms=ms)
        for condition in CONDITIONS[1:]:
            yield condition, replay(first, reply, policy, condition)
    yield "oracle", dict(oracle(first, reply, label), policy="oracle")


def resolve(table, case, flip, turn, method="learned"):
    if turn["intent"] not in TYPES:
        return None
    index, by_order = query(turn["intent"])
    if not by_order and not (turn["asked"] and turn["reply_adopted"]):
        raise AssertionError("Shape requested without a valid question and answer")
    return lookup(table, case, flip, SEEDS[0], method, index, by_order)


def dialogue_rows(i, case, flip, arena, table, record, label):
    if record["id"] != label["id"]:
        raise ValueError("Wrong answer row")
    need = label["first"] == "unsure"
    wanted = label["reply"] if need else label["first"]
    group = ("unresolved" if wanted == "unsure" else "resolved") if need else "direct"
    for split, turn in scripts(record["first"], record["reply"], label, flip):
        methods = ("learned", "ncc") if split in ("main", "oracle") else ("learned",)
        for method in methods:
            arm = ("ncc_" if method == "ncc" else "") + split
            obs = resolve(table, case, flip, turn, method)
            base = dict(i=i, id=label["id"], case=case, flip=int(flip), arm=arm, group=group, method=method,
                        policy=turn["policy"], ms=turn["reply_ms"], first=label["first"], reply=label["reply"],
                        choice=turn["first_choice"] or "", status=turn["status"], **observation(obs))
            base.update({k: turn[k] if turn[k] is not None else -1 for k in CLOCKS})
            base.update({k: int(turn[k]) for k in SWITCHES})
            for lag in LAGS:
                effect = outcome(arena, turn, wanted, lag, obs, need_question=need)
                yield {**base, **effect}


def reconstruct(visual, deck, records, labels, out):
    """Join the independent observations. Neither network is imported into a decision call."""
    n = len(records)
    if len(labels) != n or not n:
        raise ValueError("Incomplete language records")
    out.mkdir(parents=True, exist_ok=False)
    visual_count = dialog_count = 0
    with ledger(out/"visual.csv.gz") as write_v, ledger(out/"dialog.csv.gz") as write_d:
        for style, i, name in paths(n):
            hashes, table = read_chunk(visual/name, style, i)
            patches = material(style, i, deck[style])
            for case, flip in product(CASES, (False, True)):
                arena = scene(style, i, deck[style], case, flip, patches)
                if frame_id(arena.frame) != hashes[case][int(flip)]:
                    raise ValueError("Replay pixels differ from observed pixels")
                for row in visual_rows(i, style, case, flip, arena, table):
                    write_v(row)
                    visual_count += 1
                if style == "challenge":
                    for row in dialogue_rows(i, case, flip, arena, table, records[i], labels[i]):
                        write_d(row)
                        dialog_count += 1
            if style == "default" and (i+1) % 16 == 0:
                print(f"{i+1}/{n} scored", flush=True)
    if visual_count != n*1536 or dialog_count != n*600 + sum(l["first"] == "unsure" for l in labels)*72:
        raise ValueError("Unexpected action counts")
    return {"visual": visual_count, "dialog": dialog_count}


def check_observations(folder, seal, visual, visual_sha, language, language_sha):
    from .dialog_collect import _sources, read_records
    verified(folder, seal)
    check_manifest(visual, visual_sha, seal)
    meta = load(language/"manifest.json")
    if (meta["model_files_sha256"] != load(folder/"lock.json")["tempo"]["model"]
            or meta["source_sha256"] != _sources()):
        raise ValueError("Wrong language weights or sources")
    recorded = read_records(language, input_path=folder/"inputs.json",
                            expected_manifest_sha256=language_sha)
    if len(recorded) != SIZES["formal"]:
        raise ValueError("Incomplete language measurement")
    return recorded


def run(folder, seal, visual, visual_sha, language, language_sha, out=None):
    records = check_observations(folder, seal, visual, visual_sha, language, language_sha)
    if out is None:
        print("Both collections verified. No answer key opened.")
        return
    from .score_metrics import summarize
    deck, labels = verified(folder, seal, labels=True)
    counts = reconstruct(visual, deck, records, labels, out)
    summary = summarize(out, records, labels)
    save(out/"summary.json", summary)
    files = {key: sha(out/key) for key in ("visual.csv.gz", "dialog.csv.gz", "cards.csv.gz", "summary.json")}
    save(out/"manifest.json", dict(seal_sha256=seal, visual_sha256=visual_sha, language_sha256=language_sha,
                                   counts=counts, files=files))
    print(counts, sha(out/"manifest.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seal", required=True)
    for field in ("visual", "language"):
        parser.add_argument("--"+field, type=Path, required=True)
        parser.add_argument("--"+field+"-sha", required=True)
    parser.add_argument("--out", type=Path, help="Omit to verify the measurements without reading answers")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
