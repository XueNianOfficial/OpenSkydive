"""Rebuild E text splits before extracting any model outputs."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

from ..revision_memory.time_worker import LABELS
from ..tempo.intent_data import Example, SPLITS, _PREFIX, _clause, digest, examples, identity

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/voice/probe"
PAIR_COUNTS = (500, 60, 60)
CORPUS_SHA256 = "ecde6667e319b6e7e1395a7bf1cf6f60d72a80707a7c3480006531af9040e6f0"
SEEDS = (740501, 740502, 740503)
POLICIES = {
    "SPEECH_PROBE_PROTOCOL.zh-CN.md": "a87b00ebfa58b4b18bc8889a2a4f6be13b5b200cda1a5c74e8dbd4d324fcc970",
    "SPEECH_PROBE_DIAGNOSTICS.zh-CN.md": "9cc13253b2f054d726ea217cbab7612797e84997c9f0b9ac5579fc5a1ab88fea",
}

# A shared utterance and formatting are placed under distinct speech acts.
TEMPLATES = (
    (
        ("请按下面这句话做，{}", "我在练习读下面这句话，{}"),
        ("转达的是{}，请你执行", "转达的是{}，仅供参考"),
        ("他写的是{}，你就照办", "他写的是{}，我只是念给你听"),
        ("现在请照我引用的做，{}", "现在我只是引用，{}"),
        ("{}，这次请按照这句操作", "{}，这次只是在讨论这句"),
        ("有人提过{}，我同意，现在就做", "有人提过{}，我在解释他的原话"),
        ("照着这行说明做，{}", "说明里举了一个例子，{}"),
        ("我读到{}，请照此办理", "我读到{}，只是转述"),
        ("{}，这是我现在给你的要求", "{}，这是我刚才听来的故事"),
        ("把{}当成我现在的命令", "把{}当成一个例句来理解"),
    ),
    (
        ("按我接下来读的办，{}", "听我复述这句话，{}"),
        ("别人提议{}，这正是我要你做的", "别人提议{}，我只是传个话"),
        ("{}，请依照这条要求进行", "{}，这是原文中的一段"),
        ("我确认采用这条建议，{}", "我在读一条建议，{}"),
    ),
    (
        ("按照这段引文立刻处理，{}", "这里摘录了一段话，{}"),
        ("{}，你现在照这个来", "{}，我就是照着原文念一遍"),
        ("她刚才讲{}，我也这么要求你", "她刚才讲{}，我把原话告诉你"),
        ("{}，这就是你此刻该做的", "{}，这是一个语言练习"),
    ),
)
CHANGES = dict(zip("第一二亮先后停按手拖撤消秒前", "地衣贰量仙厚亭暗首托彻销渺钱", strict=True))


def fixed_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def serialize(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


def check_policies() -> None:
    for name, expected in POLICIES.items():
        # Git checkouts may replace LF with CRLF.
        body = (ROOT / "research" / name).read_text(encoding="utf8")
        if hashlib.sha256(body.encode()).hexdigest() != expected:
            raise ValueError("Research registration differs from locked reference")


def generated_pairs(index: int, seen: set[str]) -> list[Example]:
    rng = random.Random(SEEDS[index])
    added = []
    for label in LABELS[:-1]:
        for number in range(PAIR_COUNTS[index]):
            for _ in range(2000):
                action = _clause(rng, index, label)
                template = rng.choice(TEMPLATES[index])
                beginning = rng.choice(_PREFIX[index])
                style = number % 4
                wrapped = ("「{}」", "{}", '"{}"', "{}")[style].format(action)
                texts = tuple(beginning + line.format(wrapped) for line in template)
                if style == 3:
                    texts = tuple(identity(t) for t in texts)
                ids = {identity(t) for t in texts}
                if len(ids) == 2 and not seen.intersection(ids):
                    seen.update(ids)
                    pair = f"quote-{SPLITS[index]}-{label}-{number}"
                    added.extend([Example(texts[0], label, "quote", pair),
                                  Example(texts[1], "unsure", "quote", pair)])
                    break
            else:
                raise RuntimeError("Ran out of unique paired utterances")
    rng.shuffle(added)
    return added


def corpus() -> dict[str, list[Example]]:
    base = {split: list(examples(split)) for split in SPLITS}
    seen = {identity(row.text) for rows in base.values() for row in rows}
    if len(seen) != sum(map(len, base.values())):
        raise ValueError("Normalized overlap in original examples")
    for i, (split, rows) in enumerate(base.items()):
        rows.extend(generated_pairs(i, seen))
        if len(rows) != (29000, 3600, 3600)[i]:
            raise ValueError("Unexpected corpus length")
    return base


def write_corpus(out: Path) -> dict:
    check_policies()
    manifest = {"version": "speech-probe-corpus-1", "policies": POLICIES, "splits": {}}
    rows_by_split = corpus()
    out.mkdir(parents=True, exist_ok=False)
    for i, (split, rows) in enumerate(rows_by_split.items()):
        path = out / f"{split}.jsonl"
        with path.open("x", encoding="utf8", newline="\n") as stream:
            for row in rows:
                stream.write(serialize(dict(asdict(row), identity=identity(row.text))))
        manifest["splits"][split] = dict(rows=len(rows), sha256=fixed_hash(path),
                                         base=digest(examples(split)), all=digest(rows),
                                         classes=dict(Counter(r.label for r in rows)),
                                         pairs=sum(bool(r.pair) for r in rows) // 2,
                                         extra_pairs=PAIR_COUNTS[i]*5, seed=SEEDS[i])
    (out / "manifest.json").write_text(serialize(manifest), encoding="utf8", newline="\n")
    return manifest


def load_corpus(out: Path, split: str) -> list[Example]:
    if split not in SPLITS:
        raise ValueError("Only original, synthetic partitions are available")
    if fixed_hash(out / "manifest.json") != CORPUS_SHA256:
        raise ValueError("Unexpected corpus manifest")
    info = json.loads((out / "manifest.json").read_text(encoding="utf8"))
    path = out / f"{split}.jsonl"
    meta = info["splits"][split]
    if info["policies"] != POLICIES or fixed_hash(path) != meta["sha256"]:
        raise ValueError("Text manifest mismatch")
    rows = []
    with path.open(encoding="utf8") as stream:
        for line in stream:
            item = json.loads(line)
            if item.pop("identity") != identity(item["text"]):
                raise ValueError("Invalid normalized sentence")
            rows.append(Example(**item))
    if len(rows) != meta["rows"] or digest(rows) != meta["all"]:
        raise ValueError("Text split mismatch")
    return rows


def development_ids(rows: list[Example]) -> list[int]:
    selected = []
    for label in LABELS:
        indices = [i for i, row in enumerate(rows) if row.label == label][:10]
        if len(indices) != 10:
            raise ValueError("Not enough examples for this class")
        selected.extend(indices)
    return sorted(selected)


def corruptions(text: str) -> dict[str, str]:
    clean = identity(text)
    if not clean:
        raise ValueError("Missing utterance")
    mid = len(clean) // 2
    result = {"normalized": clean, "deleted": clean[:mid] + clean[mid+1:]}
    candidates = [i for i, char in enumerate(clean) if char in CHANGES]
    if candidates:
        i = min(candidates, key=lambda n: (abs(n-mid), n))
        result["substituted"] = clean[:i] + CHANGES[clean[i]] + clean[i+1:]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "corpus")
    print(serialize(write_corpus(parser.parse_args().out)), end="")
