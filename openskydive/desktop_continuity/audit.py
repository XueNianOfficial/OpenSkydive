"""Offline V2 publication audit, with a separate PNG decoder and a fresh grouping pass."""

from __future__ import annotations

import hashlib
import io
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from openskydive.desktop_data.common import SHAPE, box_for, digest, file_digest, write_json
from openskydive.desktop_data.grouping import Groups, VisualIndex, descriptor

from . import FRACTIONS, HISTORY, SCHEMA, require
from .images import UbuntuArchive, rgb_bytes
from .isolation import LegacyImages
from .pipeline import BUNDLE, checksums, configure, read_matrix, reviewed
from .selection import Task


def validate_row(row: dict, task: Task, item: dict, i: int, step: int):
    """Reconstruct only the past slice. Extra metadata (including timing or outcomes) fails closed."""
    size = item["source_size"]
    box = box_for(*size)
    past = [event.label.canvas(box) for event in task.steps[max(0, step-HISTORY):step]]
    expected = {
        "index": i, "id": digest(f"{task.source}:{step}"), "trajectory": task.source, "step": step,
        "previous_index": i - 1 if step > 0 else -1, "time_valid": False,
        "group": item["group"], "split": item["split"],
        "source_size": size, "box": list(box), "os": "Ubuntu", "apps": ["unknown"],
        "instruction": task.instruction, "instruction_valid": bool(task.instruction), "history": past,
        **task.steps[step].label.canvas(box),
    }
    require(row == expected, "invalid schema, history, label or continuity")
    require(row["time_valid"] is False and type(row["xy_valid"]) is bool and type(row["instruction_valid"]) is bool,
            "mask must be boolean")


def independently_decode(archive: UbuntuArchive, name: str, size: list[int], sha: str):
    member = archive.members[name]
    png, width, height, _ = rgb_bytes(member, archive.compressed(member))
    require(size == [width, height], "source size differs from PNG")
    x, y, w, h = box_for(width, height)
    fresh = np.zeros(SHAPE, dtype=np.uint8)
    with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
        if image.mode == "RGBA":
            require(image.getchannel("A").getextrema() == (255, 255), "nonopaque sampled PNG")
        pixels = np.asarray(image.convert("RGB"))
        fresh[y:y+h, x:x+w] = cv2.resize(pixels, (w, h), interpolation=cv2.INTER_AREA)
    require(hashlib.sha256(memoryview(fresh)).hexdigest() == sha, "independent PNG decode differs")


def audit(root: Path) -> None:
    configure()
    work = root / "continuity/v2"
    folder, reports = work / "processed/agentnet", work / "data-reports"
    # A failed or interrupted recheck must not leave an older success marker in place.
    write_json(reports / "audit.json", {"schema": SCHEMA, "passed": False, "state": "incomplete"})
    frozen = json.loads((reports / "published.json").read_bytes())
    require(frozen["schema"] == SCHEMA and frozen["sha256"] == checksums(folder, BUNDLE)
            and frozen["prepared_sha256"] == file_digest(reports / "prepared.json"),
            "frozen publication changed")
    prepared, tasks, plan = reviewed(root)
    require(frozen["partitions"] == prepared["partitions"], "denominator drift")
    frames = read_matrix(folder / "frames.npy")
    matrix = read_matrix(work / "stage/frames.npy")
    visual = VisualIndex(Groups())
    prior = LegacyImages.read(root)
    counters, per_split, labels = Counter(), Counter(), {}
    seen_splits = set()
    i = 0
    with ExitStack() as stack:
        archive = stack.enter_context(UbuntuArchive(root / "sources/agentnet-continuity/ubuntu_images"))
        files = {s: stack.enter_context((folder / f"{s}.jsonl").open(encoding="utf-8")) for s in FRACTIONS}
        exact = stack.enter_context((folder / "frame-hashes.txt").open(encoding="ascii"))
        dhash = stack.enter_context((folder / "dhash128.txt").open(encoding="ascii"))
        for item in plan:
            task = tasks[item["trajectory"]]
            split = item["split"]
            for k, (step, slot) in enumerate(zip(task.steps, item["slots"], strict=True)):
                row = json.loads(files[split].readline())
                validate_row(row, task, item, i, k)
                frame = frames[i]
                require(np.array_equal(frame, matrix[slot]), "wrong source slot")
                left, top, w, h = row["box"]
                require(not (frame[:top].any() or frame[top+h:].any() or frame[:, :left].any()
                             or frame[:, left+w:].any()), "nonzero padding")
                sha = visual.add(item["group"], frame)
                bits = descriptor(item["group"], frame).bits
                require(sha == exact.readline().strip() and f"{bits:032x}" == dhash.readline().strip(),
                        "published image proof mismatch")
                require(prior.classify(sha, bits) is None, "V1 visual quarantine breach")
                require(labels.setdefault(sha, step.label) == step.label, "unresolved duplicate conflict")
                require(not visual.counts["exact_component_merges"] and not visual.counts["near_component_merges"],
                        "matching visual in separate components")
                if split not in seen_splits or row["id"].startswith("00"):
                    independently_decode(archive, step.image, row["source_size"], sha)
                    counters["sampled_png_decodes"] += 1
                    seen_splits.add(split)
                per_split[split] += 1
                counters["coordinate_targets"] += row["xy_valid"]
                counters["adjacent_pairs"] += k > 0
                i += 1
            counters["sources"] += 1
        require(i == len(frames) and not exact.readline() and not dhash.readline()
                and not any(stream.readline() for stream in files.values()), "extra rows or images")
    require(all(per_split[s] == frozen["partitions"][s]["rows"] for s in FRACTIONS),
            "audit count disagreement")
    result = {
        "schema": SCHEMA, "published_sha256": file_digest(reports / "published.json"),
        "rows": i, "split_rows": per_split, "checks": counters, "passed": True,
        "old_sha256_hits": 0, "old_dhash_unresolved": 0, "cross_component_visual_hits": 0,
    }
    write_json(reports / "audit.json", result)
    print(f"Verified {i} V2 frames and {counters['sources']} complete trajectories.")
