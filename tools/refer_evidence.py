"""Publish and recheck Refer C observations. Default verification requires only NumPy."""
from __future__ import annotations

import argparse
from functools import lru_cache
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
import shutil

import numpy as np

from openskydive.refer.score_metrics import language_stats, totals

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT/"research/refer_evidence/evaluation"
STYLES = ("challenge", "default")
CASES = ("stay", "move", "swap", "remove", "replace", "alias")
ROUTES = ("order", "ink0", "ink1")
VARIANTS = ((40211, "learned"), (40211, "ncc"), (40211, "static"), (40211, "no_history"),
            (40211, "no_overlay"), (40211, "no_reject"), (40213, "learned"), (40217, "learned"))
SHAPE = (96, len(STYLES), len(CASES), len(ROUTES), len(VARIANTS), 2)
DTYPES = dict(x="<i2", y="<i2", marker="i1", memory="<i4", bind_ns="<i8", locate_ns="<i8",
              confidence="<f8", margin="<f8")
FILES = ("lock.json", "seal.json", "inputs.json", "labels.json", "deck.json", "pixels.json")
SIGNED = FILES + ("language.json.gz", "frames.json.gz", "visual.npz", "cards.csv.gz", "summary.json.gz")
CLOCK = ("worker_start_ns", "worker_done_ns", "host_ready_ns", "received_ns",
         "submitted_ns", "probe_done_ns", "ready_ns")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if Path(path).suffix == ".gz" else data)


def save(path, value):
    data = (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("utf8")
    with path.open("xb") as f:
        f.write(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def relative(record):
    """Give each delivered turn its own zero. Keep the integer sampling resolution."""
    result = {"id": record["id"]}
    for key in ("first", "reply"):
        raw = record[key]
        result[key] = {k: v - raw["received_ns"] if k in CLOCK else v for k, v in raw.items()}
    return result


def pack_visual(folder, dest):
    from openskydive.refer.bench import paths, read_chunk
    fields = {k: np.empty(SHAPE, dtype=t) for k, t in DTYPES.items()}
    frames = {}
    for style, i, name in paths(96):
        hashes, table = read_chunk(folder/name, style, i)
        frames[f"{style}_{i:03}"] = hashes
        for (case, route, seed, method, q), obs in table.items():
            idx = (i, STYLES.index(style), CASES.index(case), ROUTES.index(route),
                   VARIANTS.index((seed, method)), q)
            x, y = obs.xy if obs.xy is not None else (-1, -1)
            values = (x, y, -2 if obs.marker is None else obs.marker, obs.memory_bytes, obs.bind_ns,
                      obs.locate_ns, obs.confidence, obs.margin)
            for k, v in zip(fields, values, strict=True):
                fields[k][idx] = v
                if fields[k][idx].item() != v:
                    raise ValueError("Loss of precision")
    with (dest/"visual.npz").open("xb") as f:
        np.savez_compressed(f, **fields)
    save(dest/"frames.json.gz", frames)


@lru_cache(maxsize=1)
def arrays(path, digest):
    with np.load(path, allow_pickle=False) as source:
        if set(source.files) != set(DTYPES):
            raise ValueError("Unexpected lookup columns")
        data = {k: source[k] for k in DTYPES}
    for k, a in data.items():
        if a.shape != SHAPE or a.dtype != np.dtype(DTYPES[k]) or not np.isfinite(a).all():
            raise ValueError("Invalid visual array")
        a.flags.writeable = False
    if ((data["bind_ns"] <= 0).any() or (data["locate_ns"] <= 0).any()
            or not np.array_equal(data["bind_ns"][..., 0], data["bind_ns"][..., 1])
            or (data["marker"][:, :, :, 0] >= 0).any()
            or ((data["x"] == -1) != (data["y"] == -1)).any()
            or ((data["x"] < -1) | (data["x"] >= 384)).any()
            or ((data["y"] < -1) | (data["y"] >= 224)).any()):
        raise ValueError("Invalid timing, marker or coordinates")
    return data


def read_group(folder, style, i):
    """Decode all factual visual observations for one material into bench.lookup keys."""
    from openskydive.refer.judge import Lookup
    if style not in STYLES or not 0 <= i < SHAPE[0]:
        raise ValueError("Invalid Refer material")
    path = Path(folder)/"visual.npz"
    cols = arrays(path, sha(path))
    result = {}
    for c, r, a, q in product(range(len(CASES)), range(len(ROUTES)), range(len(VARIANTS)), range(2)):
        key = (CASES[c], ROUTES[r], *VARIANTS[a], q)
        idx = (i, STYLES.index(style), c, r, a, q)
        x, y, m, size, bind, locate, confidence, margin = [col[idx].item() for col in cols.values()]
        result[key] = Lookup(None if x == -1 else (x, y), bind, locate, confidence, margin,
                             None if m == -2 else m, size)
    return result


def digest_ledger(path):
    with gzip.open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export(folder, sealed, visual, language, score, expected):
    from openskydive.refer.score import check_observations
    if sha(score/"manifest.json") != expected:
        raise ValueError("Unexpected external scoring hash")
    report = load(score/"manifest.json")
    if any(sha(score/k) != v for k, v in report["files"].items()):
        raise ValueError("Action files changed after acceptance")
    records = check_observations(sealed, report["seal_sha256"], visual, report["visual_sha256"],
                                 language, report["language_sha256"])
    folder.mkdir(exist_ok=False, parents=True)
    for key in FILES:
        shutil.copyfile(sealed/key, folder/key)
    meta = load(language/"manifest.json")
    fields = ("version", "first_labels", "reply_labels", "question", "input_sha256", "mock",
              "first_prompt_sha256", "reply_prompt_sha256", "context_sha256", "source_sha256",
              "model_files_sha256", "evaluated_pairs", "evaluated_calls", "warmup_ns",
              "warmup_calls", "total_requests", "recovered", "split_pairs")
    reduced = {k: meta[k] for k in fields}
    reduced["worker_exit_codes"] = [s["exitcode"] for s in meta["sessions"]]
    save(folder/"language.json.gz", dict(info=reduced, records=[relative(r) for r in records]))
    pack_visual(visual, folder)
    save(folder/"summary.json.gz", load(score/"summary.json"))
    shutil.copyfile(score/"cards.csv.gz", folder/"cards.csv.gz")
    ledgers = {key: digest_ledger(score/key) for key in ("visual.csv.gz", "dialog.csv.gz", "cards.csv.gz")}
    save(folder/"manifest.json", dict(version="refer-evaluation-1", files={k: sha(folder/k) for k in SIGNED},
                                    scored=expected, source=report, decompressed_sha256=ledgers,
                                    axes=["i", "style", "case", "route", "variant", "query"],
                                    styles=STYLES, cases=CASES, routes=ROUTES, variants=VARIANTS))
    return sha(folder/"manifest.json")


def visual_time(cols):
    from openskydive.refer.score_metrics import timing
    measurements = {}
    for v, (seed, method) in enumerate(VARIANTS):
        for s, style in enumerate(STYLES):
            for mode, routes in (("order", slice(0, 1)), ("shape", slice(1, 3))):
                key = f"{style}/{seed}/{method}/{mode}"
                bind = cols["bind_ns"][:, s, :, routes, v, :]
                locate = cols["locate_ns"][:, s, :, routes, v, :]
                measurements[key+"/bind"] = timing(bind[..., 0].ravel().tolist())
                measurements[key+"/locate"] = timing(locate.ravel().tolist())
                measurements[key+"/total"] = timing((bind+locate).ravel().tolist())
    return measurements


def independent_checks(path, labels):
    """Check cell identities, unique denominators and matched effects without the scorer."""
    import csv
    from collections import Counter

    clean = ("first", "second", "hold", "cancel")
    policies = ("reject", "raw_direct", "agree_direct", "always_ask", "raw_ask", "agree_ask")
    standard = ("main", "ncc_main", "200", "1200", "no_reply", "wrong_query", "expired_before", "expired_during")
    expected = set()
    for i, label in enumerate(labels):
        direct = label["first"] in clean
        group = "direct" if direct else "unresolved" if label["reply"] == "unsure" else "resolved"
        subset = "shape" if not direct and label["reply"] in ("circle", "square") else "all"
        for arm in (*standard, "oracle", "ncc_oracle", "flipped"):
            if arm == "flipped" and direct:
                continue
            for policy in (("oracle",) if arm.endswith("oracle") else policies):
                expected.add(("D", i, arm, policy, group, subset))
        for style, (seed, method), group, case in product(STYLES, VARIANTS, ("shape", "order"), CASES):
            policy = method if seed == 40211 else f"{method}_{seed}"
            expected.add(("V", i, style, policy, group, case))
    challenge = Counter()
    with gzip.open(path, "rt", encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["track"], int(row["i"]), row["arm"], row["policy"], row["group"], row["case"])
            if key not in expected:
                raise ValueError("Repeated or unregistered cell")
            expected.remove(key)
            if key[0] == "V":
                need = 0 if key[5] in CASES[:3] else 4
                if int(row["absent"]) != need or int(row["visible"]) + need != 8:
                    raise ValueError("Wrong visual availability")
            elif key[2] == "main":
                if key[4] == "resolved" and key[3].endswith("_direct") and int(row["strict"]):
                    raise ValueError("A required question was skipped")
            if int(row["expired_violations"]):
                raise ValueError("Expired action authority")
            challenge[key[0]] += int(row["n"])
    if expected or challenge != {"D": 61056, "V": 147456}:
        raise ValueError("Missing test cells")


def verify(folder):
    manifest = load(folder/"manifest.json")
    if manifest["files"] != {k: sha(folder/k) for k in SIGNED}:
        raise ValueError("Changed evidence file")
    info = load(folder/"language.json.gz")
    records, meta = info["records"], info["info"]
    seal = load(folder/"seal.json")
    if (sha(folder/"seal.json") != manifest["source"]["seal_sha256"]
            or sha(folder/"lock.json") != seal["lock_sha256"]
            or meta["input_sha256"] != sha(folder/"inputs.json")
            or meta["model_files_sha256"] != load(folder/"lock.json")["tempo"]["model"]
            or any(sha(folder/k) != v for k, v in seal["files"].items())):
        raise ValueError("Inputs differ from precommitted materials")
    labels = load(folder/"labels.json")
    inputs = load(folder/"inputs.json")["items"]
    if meta["mock"] or len(records) != 96 or meta["evaluated_calls"] != 192:
        raise ValueError("Unexpected collection")
    for item, row, answer in zip(inputs, records, labels, strict=True):
        if item["id"] != row["id"] or row["id"] != answer["id"]:
            raise ValueError("Identifier mismatch")
        for turn in ("first", "reply"):
            read = row[turn]
            scores = np.array(read["logits"], dtype=float)
            choices = meta[turn+"_labels"]
            if (len(scores) != len(choices) or not np.isfinite(scores).all()
                    or read["received_ns"] != 0 or read["ready_ns"] != read["elapsed_ns"]
                    or not 0 <= read["worker_start_ns"] <= read["worker_done_ns"] <= read["ready_ns"]
                    or read["prediction"] != choices[scores.argmax()]):
                raise ValueError("Inconsistent semantic readout")
        if (row["first"]["raw"] != row["first"]["prediction"]
                or row["first"]["agree"] not in ("unsure", row["first"]["raw"])):
            raise ValueError("First-turn classifier mismatch")
    data = arrays(folder/"visual.npz", sha(folder/"visual.npz"))
    independent_checks(folder/"cards.csv.gz", labels)
    summary = totals(folder/"cards.csv.gz")
    rebuilt = dict(language=language_stats(records, labels), visual_timing=visual_time(data), **summary)
    if rebuilt != load(folder/"summary.json.gz"):
        raise ValueError("Recomputed aggregates differ")
    v = sum(m["n"] for methods in summary["visual"].values() for modes in methods.values()
            for m in modes.values())
    d = sum(p["all"]["n"] for policies in summary["dialogue"].values() for p in policies.values())
    if (v, d) != (147456, 61056) or {"visual": v, "dialog": d} != manifest["source"]["counts"]:
        raise ValueError("Incomplete action grid")
    print("192 candidate sets, 55,296 measured queries, 147,456 vision and 61,056 dialogue trajectories verified")
    return rebuilt


def rebuild(folder, out):
    """Regenerate the entire action ledger without weights or network access."""
    from dataclasses import asdict
    from openskydive.refer.score import paths, reconstruct
    from openskydive.refer.score_metrics import compact
    raw = out/"inputs"
    raw.mkdir(parents=True, exist_ok=False)
    pixels = load(folder/"frames.json.gz")
    for style, i, name in paths(96):
        table = read_group(folder, style, i)
        material = dict(style=style, index=i, frames=pixels[f"{style}_{i:03}"],
                        lookups=[[*k, asdict(v)] for k, v in table.items()])
        save(raw/name, material)
    deck = {k: int(v) for k, v in load(folder/"deck.json").items()}
    results = out/"actions"
    reconstruct(raw, deck, load(folder/"language.json.gz")["records"], load(folder/"labels.json"), results)
    compact(results)
    for name, expected in load(folder/"manifest.json")["decompressed_sha256"].items():
        if digest_ledger(results/name) != expected:
            raise ValueError(f"Action-by-action verification failed for {name}")
    print("Reconstructed all 208,512 action records, matching original uncompressed bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=PUBLIC)
    parser.add_argument("--rebuild", type=Path)
    parser.add_argument("--export", type=Path, help="Source folder with lock and seal")
    for field in ("visual", "language", "score"):
        parser.add_argument("--"+field, type=Path)
    parser.add_argument("--expected-score")
    args = parser.parse_args()
    if args.export:
        print(export(args.folder, args.export, args.visual, args.language, args.score, args.expected_score))
    verify(args.folder)
    if args.rebuild:
        rebuild(args.folder, args.rebuild)


if __name__ == "__main__":
    main()
