"""Rebuild the sealed cohort without exposing V1 annotations, outcomes or trajectory text."""

from __future__ import annotations

import hashlib
import json
import mmap
import re
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from openskydive.desktop_data.actions import UNKNOWN, Action, instruction_text, parse_action, task_key
from openskydive.desktop_data.archive import IMAGE
from openskydive.desktop_data.common import digest, file_digest

from . import require
from .provenance import PREFLIGHT_SHA, PREFIX_SHA, UBUNTU_SHA

PREFIX = re.compile(
    rb'\{"id":"([a-f0-9]{64})","trajectory":"([a-f0-9]{64})","_task":"([a-f0-9]{64})",'
    rb'"_original_task":"([a-f0-9]{64})","step":([0-9]+),'
)
MAX_LINE = 8 * 1024**2


@dataclass(frozen=True, slots=True)
class Step:
    image: str
    label: Action


@dataclass(frozen=True, slots=True)
class Task:
    source: str
    original_key: str
    visible_key: str
    instruction: str
    steps: tuple[Step, ...]


@dataclass(slots=True)
class PriorKeys:
    sources: set[str]
    texts: set[str]


def prefix_keys(path: Path, expected_hash: str, expected_rows: int) -> PriorKeys:
    """Use only bounded, pre-split hash prefixes, never the V1 row payload or split manifests."""
    proof = hashlib.sha256()
    sources, texts = set(), set()
    rows = 0
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        pos = 0
        while pos < len(buf):
            hit = PREFIX.match(buf, pos, pos + 350)
            require(hit is not None, "unrecognized V1 fingerprint prefix")
            proof.update(hit[0])
            sources.add(hit[2].decode("ascii"))
            texts.update((hit[3].decode("ascii"), hit[4].decode("ascii")))
            end = buf.find(b"\n", hit.end())
            require(end >= 0, "partial V1 fingerprint")
            pos = end + 1
            rows += 1
    require(rows == expected_rows and proof.hexdigest() == expected_hash, "V1 proof changed")
    return PriorKeys(sources, texts)


def source_rows(path: Path):
    with path.open("rb") as stream:
        while raw := stream.readline(MAX_LINE + 1):
            require(len(raw) <= MAX_LINE, "oversized annotation")
            yield json.loads(raw)


def select(row: dict, frequency: Counter, legacy: PriorKeys) -> tuple[Task | None, str]:
    """One reason per rejected source. Read only the pre-approved source fields."""
    source = digest(row["task_id"])
    raw = row["instruction"]
    text = instruction_text(raw)
    original = digest(task_key(raw) or row["task_id"])
    visible = digest(task_key(text) or task_key(raw) or row["task_id"])
    if source in legacy.sources or original in legacy.texts or visible in legacy.texts:
        return None, "legacy_text_or_id"
    records = row["traj"]
    if not records or any(type(r["index"]) is not int or r["index"] != i for i, r in enumerate(records)):
        return None, "incomplete_index"
    steps = []
    for i, record in enumerate(records):
        name = record["image"]
        if not IMAGE.fullmatch(name.encode("utf-8")) or frequency[name] != 1:
            return None, "bad_or_reused_image_name"
        label = parse_action(record["value"]["code"])
        if label == UNKNOWN:
            return None, "unsupported_action"
        if (label.action == "stop") != (i == len(records) - 1):
            return None, "terminal_mismatch"
        steps.append(Step(name, label))
    return Task(source, original, visible, text, tuple(steps)), "selected"


def cohort(root: Path) -> tuple[dict[str, Task], dict]:
    source = root / "sources/agentnet-continuity/agentnet_ubuntu_5k.jsonl"
    preflight = root / "continuity/continuity-v1.json"
    require(source.stat().st_size == 282313437 and file_digest(source) == UBUNTU_SHA,
            "Ubuntu source changed")
    require(file_digest(preflight) == PREFLIGHT_SHA, "sealed preflight changed")
    prior = prefix_keys(root / "processed/agentnet/chunks/rows.jsonl", PREFIX_SHA, 59743)
    frequencies = Counter(step["image"] for row in source_rows(source) for step in row["traj"])
    tasks, seen, counts, steps = {}, set(), Counter(), Counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for row in source_rows(source):
            source_id = digest(row["task_id"])
            require(source_id not in seen, "duplicate source identifier")
            seen.add(source_id)
            task, reason = select(row, frequencies, prior)
            counts[reason] += 1
            steps[reason] += len(row["traj"])
            if task is not None:
                tasks[task.source] = task
    require((len(seen), sum(steps.values()), counts["selected"], steps["selected"]) ==
            (5000, 82448, 3899, 62197), "strict cohort differs from the sealed definition")
    require((counts["legacy_text_or_id"], steps["legacy_text_or_id"]) == (3, 45),
            "unexpected V1 identity intersection")
    return tasks, {"source_counts": counts, "step_counts": steps}
