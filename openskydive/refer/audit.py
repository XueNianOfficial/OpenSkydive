"""Lock implementations and weights, then create separated Refer C inputs and answers."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import secrets

from ..tempo.audit import ROOT, check_registration, check_text, load, save, sha
from ..tempo.intent_data import identity
from .audit_deck import STYLES, intersections
from .canvas import SIZES
from .judge import ORDER, SHAPES

TEMPO = ROOT / "research/tempo_evidence"
VISION = ROOT / "artifacts/refer/vision"
SEEDS = (40211, 40213, 40217)
CLEAR = ORDER + ("hold", "cancel")
UNRESOLVED = {"circle": 14, "square": 14, "hold": 6, "cancel": 6, "unsure": 8}
REGISTERED = {
    40211: "29510d8a37b0777b1666fa5de6897d8b94ab7235dee1346f9bce24a576ffbe92",
    40213: "eb1a6972e503eb150717c87de5ba458e82ea25cb23541ae34e7fe7b9c9cbde0c",
    40217: "c986d9b89545706dc6100887a2a3982308525de4c9d5ef084278aed7ed4266f6",
}


def registration(model=None):
    check_registration(TEMPO)
    baseline = load(TEMPO / "lock.json")
    if model is not None:
        from .dialog_collect import model_files
        if model_files(model) != baseline["model"]:
            raise ValueError("Expected the same local model as Tempo")
    files = list((ROOT / "openskydive/refer").glob("*.py"))
    files += [ROOT / "research" / p for p in (
        "REFER_DESIGN.md", "REFER_DIALOG_PLAN.md", "REFER_VISION_PROTOCOL.zh-CN.md",
        "REFER_EVAL_PROTOCOL.zh-CN.md", "REFER_NCC_DIALOG.zh-CN.md")]
    files += [TEMPO / "lock.json", TEMPO / "results/items.json"]
    files += [VISION / f"{s}.pt" for s in SEEDS]
    digests = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}
    if any(digests[f"artifacts/refer/vision/{s}.pt"] != REGISTERED[s] for s in SEEDS):
        raise ValueError("Unexpected visual checkpoint")
    return dict(version="refer-judge-1", files=digests, tempo=baseline)


def lock(folder, model):
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / "lock.json", registration(model))
    return sha(folder / "lock.json")


def check_lock(folder, expected):
    if sha(folder / "lock.json") != expected or registration() != load(folder / "lock.json"):
        raise ValueError("Code, weights, or preregistration changed")


def check_labels(rows):
    expected = {(k, f): 6 for k in CLEAR for f in (False, True)}
    expected.update({("unsure:"+k, f): v//2 for k, v in UNRESOLVED.items() for f in (False, True)})
    count = Counter()
    for row in rows:
        first, reply, flip = row["first"], row["reply"], row["flip"]
        if type(flip) is not bool or first not in CLEAR + ("unsure",):
            raise ValueError("Bad group or marking")
        if first != "unsure":
            compatible = SHAPES[ORDER.index(first) ^ int(flip)] if first in ORDER else first
            if reply != compatible:
                raise ValueError("Clear request and potential reply disagree")
        count[(first if first != "unsure" else "unsure:"+reply, flip)] += 1
    if count != expected or len({v["id"] for v in rows}) != SIZES["formal"]:
        raise ValueError("Wrong group balance or duplicate identifier")


def read_tsv(source):
    labels, inputs = [], []
    for row in source.read_text(encoding="utf8").splitlines():
        first, reply, flip, text, answer = row.split("\t")
        if flip not in ("0", "1"):
            raise ValueError("Expected marking direction 0 or 1")
        key = secrets.token_hex(10)
        labels.append(dict(id=key, first=first, reply=reply, flip=flip == "1"))
        inputs.append(dict(id=key, first=text, reply=answer))
    check_labels(labels)
    order = list(range(len(inputs)))
    secrets.SystemRandom().shuffle(order)
    return [inputs[i] for i in order], [labels[i] for i in order]


def overlap(rows):
    texts = [v["first"] for v in rows]
    record = check_text(texts)
    old = {identity(v["text"]) for v in load(TEMPO / "results/items.json")}
    if any(identity(v) in old for v in texts):
        raise ValueError("Overlap with the earlier formal language test")
    record["sources"]["tempo_formal"] = {"n": len(old), "overlap": 0}
    return record


def seal(folder, expected_lock, source):
    from .dialog_collect import read_items
    check_lock(folder, expected_lock)
    inputs, labels = read_tsv(source)
    save(folder / "inputs.json", {"items": inputs})
    save(folder / "labels.json", labels)
    read_items(folder / "inputs.json")
    stats = overlap(inputs)
    deck = {style: str(secrets.randbits(128)) for style in STYLES}
    if len(set(deck.values())) != len(deck):
        raise ValueError("Duplicate deck key")
    save(folder / "deck.json", deck)
    pixels = intersections(deck)
    save(folder / "pixels.json", pixels)
    if any(any(n.values()) for n in pixels["overlap"].values()):
        raise ValueError("Cross-partition pixel overlap")
    files = {k: sha(folder / k) for k in ("inputs.json", "labels.json", "deck.json", "pixels.json")}
    save(folder / "seal.json", dict(files=files, lock_sha256=expected_lock, texts=stats))
    return sha(folder / "seal.json")


def verified(folder, expected, *, labels=False):
    if sha(folder / "seal.json") != expected:
        raise ValueError("Unrecognized seal")
    stamp = load(folder / "seal.json")
    check_lock(folder, stamp["lock_sha256"])
    keys = ("inputs.json", "deck.json", "pixels.json") + (("labels.json",) if labels else ())
    if any(sha(folder / k) != stamp["files"][k] for k in keys):
        raise ValueError("Unexpected input content")
    deck = {k: int(s) for k, s in load(folder / "deck.json").items()}
    if not labels:
        return deck
    truth = load(folder / "labels.json")
    check_labels(truth)
    if [d["id"] for d in truth] != [d["id"] for d in load(folder / "inputs.json")["items"]]:
        raise ValueError("Mismatched language identity")
    return deck, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    freeze = steps.add_parser("lock")
    freeze.add_argument("folder", type=Path)
    freeze.add_argument("--model", type=Path, required=True)
    new = steps.add_parser("seal")
    new.add_argument("folder", type=Path)
    new.add_argument("--lock", required=True)
    new.add_argument("--source", required=True, type=Path)
    args = parser.parse_args()
    if args.step == "lock":
        print(lock(args.folder, args.model))
    else:
        print(seal(args.folder, args.lock, args.source))


if __name__ == "__main__":
    main()
