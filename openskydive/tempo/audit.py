"""Cohort integrity, test-key sealing and foreground launch. No online labels."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import secrets

import numpy as np

from ..revision_memory.clock_scene import make_clock_scene
from ..revision_memory.memory_episode import make_episode
from .scene import Deck, RECEIPTS, SIZES, make_scene, past_images, target

ROOT = Path(__file__).resolve().parents[2]
PACE = ROOT / "artifacts/tempo/pace"
INTENT = ROOT / "artifacts/tempo/intent/locked01"
SEEDS = (95131, 95137, 95141)
COUNTS = {"first": 16, "second": 16, "hold": 16, "cancel": 16, "time": 32, "unsure": 48}
KINDS = ("question", "reported", "conflict", "reference")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, value):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def _collect(rows):
    records = {"centers": set(), "styles": set(), "prefixes": set(), "frames": set()}
    for p in rows:
        records["centers"].add((p.layout.x, p.layout.y))
        records["styles"].add(p.layout)
        records["prefixes"].add(hashlib.sha256(p.frames).digest())
        records["frames"].update(hashlib.sha256(frame).digest() for frame in (*p.frames, p.current))
    return records


def split_evidence(formal=None):
    """Count distinct rendered geometry, individual frames and ordered RGB prefixes."""
    cohorts = {
        "old_m5": _collect(make_episode(i, h, "train") for i in range(240) for h in range(4)),
        "old_t1": _collect(make_clock_scene(i, h, 0, "train") for i in range(240) for h in (1, 2)),
    }
    splits = ["train", "dev"] + (["formal"] if formal is not None else [])
    details = {}
    for name in splits:
        deck = formal if name == "formal" else name
        n = SIZES[name]
        record = _collect(make_scene(i, h, 0, deck) for i in range(n) for h in (1, 2))
        if len(record["prefixes"]) != 2*n:
            raise ValueError("Repeated complete RGB prefix")
        timing = Counter()
        for i in range(n):
            a, b = (make_scene(i, 1, c, deck) for c in (0, 1))
            if (not np.array_equal(a.frames, b.frames) or not a.prepared
                    or not all(target(a, r) != target(b, r) for r in RECEIPTS)):
                raise ValueError("Broken time intervention")
            timing[(a.lag, a.swap_tick, a.gate_tick)] += 1
            for band in range(3):
                for frames in past_images(i, band, deck):
                    record["frames"].update(hashlib.sha256(rgb).digest() for rgb in frames)
        cohorts[name] = record
        details[name] = {"timing_lag_swap_permit": {"-".join(map(str, k)): v for k, v in timing.items()}}
    count = {name: {k: len(v) for k, v in cohort.items()} for name, cohort in cohorts.items()}
    overlaps = {}
    for a, b in combinations(cohorts, 2):
        counts = {k: len(v & cohorts[b][k]) for k, v in cohorts[a].items()}
        if (a in splits and b in splits and any(counts.values())) or counts["prefixes"]:
            raise ValueError(f"Overlapping cohorts {a} and {b}")
        overlaps[f"{a}/{b}"] = counts
    return dict(distinct=count, overlaps=overlaps, details=details)


def check_text(texts):
    from ..revision_memory.language_run import DEV as PRIOR, WARMUP
    from ..revision_memory.time_run import DEV
    from .intent_data import SPLITS, digest, examples, identity
    keys = {identity(v) for v in texts}
    if "" in keys or len(keys) != len(texts):
        raise ValueError("Repeated or empty normalized request")
    sources = {name: [v.text for v in examples(name)] for name in SPLITS}
    sources["prior_dev"] = [text for _, text in PRIOR] + list(DEV) + list(WARMUP)
    for path in sorted((ROOT / "research/revision_evidence").glob("*/inputs.json")):
        sources[path.parent.name] = [v["text"] for v in load(path)["items"]]
    stats = {name: {"n": len(rows), "overlap": len(keys & {identity(v) for v in rows})}
             for name, rows in sources.items()}
    if any(item["overlap"] for item in stats.values()):
        raise ValueError("New requests overlap a training or earlier assessment input")
    return dict(count=len(keys), sources=stats, corpora={s: digest(examples(s)) for s in SPLITS})


def registration(model, *, verify_model=True):
    from .judge import HASHES
    from .pace import load_pace
    files = list(HASHES) + [ROOT / "research/TEMPO_EVAL_PROTOCOL.zh-CN.md"]
    for name in ("tempo", "revision_memory"):
        files.extend((ROOT / "openskydive" / name).glob("*.py"))
    files.extend(sorted((ROOT / "research/revision_evidence").glob("*/inputs.json")))
    files.extend([INTENT / "manifest.json", *(INTENT / f"{s}.pt" for s in (861011, 861012, 861013))])
    primary = None
    for seed in SEEDS:
        path = PACE / f"{seed}.npz"
        bundle = load_pace(path)
        if bundle["seed"] != seed or (primary is not None and not np.array_equal(primary, bundle["table"])):
            raise ValueError("Pacing seed or table changed")
        primary = bundle["table"]
        files.append(path)
    result = {"files": {path.relative_to(ROOT).as_posix(): sha(path) for path in sorted(files)}}
    if any(result["files"][p.relative_to(ROOT).as_posix()] != sign for p, sign in HASHES.items()):
        raise ValueError("Changed T2/T3 baseline")
    if verify_model:
        model = Path(model)
        if model.name != "Qwen3.5-4B" or len(list(model.glob("*.safetensors"))) != 2:
            raise ValueError("Expected local frozen Qwen3.5-4B")
        result["model"] = {path.name: sha(path) for path in model.iterdir()
                           if path.suffix in (".json", ".txt", ".jinja", ".safetensors")}
    return result


def check_registration(folder, model=None):
    lock = load(folder / "lock.json")
    current = registration(model, verify_model=model is not None)
    if set(lock) != {"files", "model"} or any(lock[k] != v for k, v in current.items()):
        raise ValueError("Mismatched evaluation sources or checkpoints")


def _allocate(source, rng):
    rows = []
    for line in source.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        label, kind, text = line.split("\t")
        if label not in COUNTS or (kind not in KINDS if label == "unsure" else kind != "clear"):
            raise ValueError("Invalid annotation")
        rows.append((label, kind, text))
    if (Counter(x for x, _, _ in rows) != COUNTS
            or Counter(kind for _, kind, _ in rows if kind != "clear") != {k: 12 for k in KINDS}):
        raise ValueError("Unexpected stratum count")
    rng.shuffle(rows)
    # Each 12-item block crosses all four arrival edges and three histories.
    # Split larger categories so that each stratum has equal receipt counts too.
    schedule = {}
    for label in [*list(COUNTS)[:-1], *KINDS]:
        group = [i for i, (lab, kind, _) in enumerate(rows) if label in (lab, kind)]
        cells = list(product(RECEIPTS, range(3))) * (len(group)//12)
        schedule[label] = [group, cells]
    spare = list(product(RECEIPTS, range(3))) * 2
    for key in list(COUNTS)[:4]:
        k = list(COUNTS).index(key)
        for t, r in enumerate(RECEIPTS):
            cell = (r, (k+t) % 3)
            schedule[key][1].append(cell)
            spare.remove(cell)
    schedule["time"][1].extend(spare)
    public, labels = [None]*len(rows), [None]*len(rows)
    for indices, cells in schedule.values():
        rng.shuffle(cells)
        for i, (r, band) in zip(indices, cells, strict=True):
            label, kind, text = rows[i]
            uid = secrets.token_hex(8)
            public[i] = dict(id=uid, text=text, band=band, receipt=r)
            labels[i] = dict(id=uid, truth=label, kind=kind)
    if Counter((v["receipt"], v["band"]) for v in public) != {
            k: 12 for k in product(RECEIPTS, range(3))}:
        raise AssertionError("Unbalanced foreground schedule")
    return public, labels


def seal(folder, source):
    check_registration(folder)
    nonce = secrets.randbits(128)
    rng = np.random.default_rng(np.random.SeedSequence([nonce, 987]))
    public, labels = _allocate(source, rng)
    text = check_text([v["text"] for v in public])
    scenes = split_evidence(Deck("formal", nonce))
    save(folder / "items.json", public)
    save(folder / "labels.json", labels)
    save(folder / "scene.json", {"nonce": nonce})
    save(folder / "separation.json", {"language": text, "geometry": scenes})
    names = ("lock", "items", "labels", "scene", "separation")
    save(folder / "seal.json", {k: sha(folder / f"{k}.json") for k in names})


def unlocked(folder, *, keys=False):
    from .live import read_items
    # Do not even hash the answer file in the foreground process.
    seal_data = load(folder / "seal.json")
    names = ["lock", "items", "scene", "separation"]
    if keys:
        verified_records(folder / "live", 144)
        names.append("labels")
    if any(seal_data[name] != sha(folder / f"{name}.json") for name in names):
        raise ValueError("Assessment files changed")
    deck = Deck("formal", load(folder / "scene.json")["nonce"])
    rows = read_items(folder / "items.json")
    if keys:
        for item, label in zip(rows, load(folder / "labels.json"), strict=True):
            if item["id"] != label["id"]:
                raise ValueError("Misaligned answer key")
            item.update(label)
    return rows, deck


def verified_records(folder, count):
    report = load(folder / "sealed.json")
    paths = [folder / f"{i:03}.json.gz" for i in range(count)]
    if (report["calls"] != count or report["hashes"] != {p.name: sha(p) for p in paths}
            or (count == 144 and report["worker"]["backend"] != "qwen3.5-4b-bf16")):
        raise ValueError("Incomplete or changed foreground data")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("dev", "lock", "seal", "live"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    folder = args.folder
    if args.step == "dev":
        save(folder / "dev-partitions.json", dict(geometry=split_evidence(), language=check_text([])))
    elif args.step == "lock":
        folder.mkdir(parents=True, exist_ok=False)
        save(folder / "lock.json", registration(args.model))
    elif args.step == "seal":
        seal(folder, args.source)
    elif args.step == "live":
        if args.model is None or args.source is not None:
            raise ValueError("Provide only the frozen local model and sealed item folder")
        import torch
        from .intent import IntentGuard
        from .live import run
        from .pace import load_pace
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        check_registration(folder, args.model)
        rows, deck = unlocked(folder)
        run(rows, deck, folder / "live", load_pace(PACE/"95131.npz"),
            IntentGuard(INTENT), model=args.model)


if __name__ == "__main__":
    main()
