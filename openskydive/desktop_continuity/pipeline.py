"""Prepare immutable diagnostics first, then publish exactly the reviewed eligible groups."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from openskydive.desktop_data.common import SHAPE, file_digest, write_json

from . import FRACTIONS, HISTORY, SCHEMA, SEED, require
from .images import Placement, UbuntuArchive, load_frames
from .isolation import LegacyImages, connect
from .partition import build_plan, examples, partition_report
from .provenance import PREFLIGHT_SHA, REVISION, VOLUMES
from .selection import Task, cohort

BUNDLE = ("frames.npy", "frame-hashes.txt", "dhash128.txt", *(f"{s}.jsonl" for s in FRACTIONS))
PREPARATION = ("stage/frames.npy", "stage/plan.json", "stage/eligible-fingerprints.txt",
               "data-reports/quarantine.jsonl")


def configure():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)


def read_matrix(path: Path) -> np.ndarray:
    frames = np.load(path, mmap_mode="r", allow_pickle=False)
    require(frames.dtype == np.uint8 and frames.ndim == 4 and frames.shape[1:] == SHAPE,
            "unexpected matrix layout")
    return frames


def dump_line(record: dict) -> str:
    return json.dumps(record, separators=(",", ":"), allow_nan=False, ensure_ascii=False) + "\n"


def checksums(folder: Path, files) -> dict[str, str]:
    return {name: file_digest(folder / name) for name in files}


def prepare(root: Path, jobs: int) -> None:
    configure()
    work = root / "continuity/v2"
    stage, reports = work / "stage", work / "data-reports"
    require(not (reports / "prepared.json").exists() and not (work / "processed").exists(),
            "V2 already prepared or published")
    stage.mkdir(exist_ok=True, parents=True)
    reports.mkdir(exist_ok=True, parents=True)
    tasks, selection = cohort(root)
    previous = LegacyImages.read(root)
    write_json(reports / "selection.json", selection)
    directory = root / "sources/agentnet-continuity/ubuntu_images"
    with UbuntuArchive(directory) as archive:
        write_json(reports / "archive.json", dict(archive.counts))
        placements, decoded = load_frames(archive, tasks, stage / "frames.npy", jobs)
    write_json(reports / "decode.json", decoded)
    frames = read_matrix(stage / "frames.npy")
    eligible, proofs, witnesses, graph = connect(tasks, placements, frames, previous)
    del frames
    with (reports / "quarantine.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for witness in witnesses:
            stream.write(dump_line(witness))
    plan = build_plan(eligible, placements)
    write_json(stage / "plan.json", plan)
    with (stage / "eligible-fingerprints.txt").open("w", encoding="ascii", newline="\n") as stream:
        for item in plan:
            for proof in proofs[item["trajectory"]]:
                stream.write(f"{proof.sha} {proof.bits:032x}\n")
    partitions = partition_report(tasks, plan)
    kept = graph["quarantine"]["exclusive"]["eligible"]
    for key in ("groups", "sources", "rows"):
        require(sum(v[key] for v in partitions.values()) == kept[key], "split accounting mismatch")
    summary = {
        "schema": SCHEMA, "source_revision": REVISION, "cohort_proof_sha256": PREFLIGHT_SHA,
        "seed": SEED, "fractions": FRACTIONS, "history_limit": HISTORY, "physical_time_valid": False,
        "archive_parts_checked": len(VOLUMES), "archive_bytes": sum(x[1] for x in VOLUMES),
        "selection": selection, "decode": decoded, "components": graph, "partitions": partitions,
        "sha256": checksums(work, PREPARATION),
    }
    write_json(reports / "prepared.json", summary)
    print(f"Prepared {kept['sources']} trajectories and {kept['rows']} frames. No split data published.")


def verify_plan(tasks: dict[str, Task], plan: list[dict], frame_count: int) -> None:
    placements, groups, slots, split_by_key = {}, defaultdict(list), set(), {}
    for item in plan:
        source = item["trajectory"]
        require(source in tasks and source not in placements, "missing or repeated task")
        task = tasks[source]
        indices = item["slots"]
        require(len(indices) == len(task.steps), "partial trajectory")
        for slot in indices:
            require(type(slot) is int and 0 <= slot < frame_count and slot not in slots,
                    "invalid or reused slot")
            slots.add(slot)
        size = tuple(item["source_size"])
        require(len(size) == 2 and all(type(n) is int and 32 <= n <= 16384 for n in size),
                "invalid image size")
        placements[source] = Placement(tuple(indices), size)
        group = item["group"]
        groups[group].append(source)
        for key in (task.original_key, task.visible_key):
            require(split_by_key.setdefault(key, group) == group, "instruction crosses components")
    require(all(min(sources) == group for group, sources in groups.items()), "invalid stable group key")
    require(build_plan(groups, placements) == plan, "length-only assignment changed")


def reviewed(root: Path) -> tuple[dict, dict[str, Task], list[dict]]:
    work = root / "continuity/v2"
    report = json.loads((work / "data-reports/prepared.json").read_bytes())
    require(report["schema"] == SCHEMA and report["seed"] == SEED
            and report["fractions"] == FRACTIONS and report["history_limit"] == HISTORY
            and report["source_revision"] == REVISION and report["cohort_proof_sha256"] == PREFLIGHT_SHA,
            "preparation protocol changed")
    require(report["sha256"] == checksums(work, PREPARATION), "prepared evidence changed")
    tasks, selection = cohort(root)
    require(selection == report["selection"], "source population changed")
    plan = json.loads((work / "stage/plan.json").read_bytes())
    verify_plan(tasks, plan, len(read_matrix(work / "stage/frames.npy")))
    current = partition_report(tasks, plan)
    require(current == report["partitions"], "denominators changed")
    require(all(p["sources"] for p in current.values()), "empty split, inspect frozen diagnostics")
    return report, tasks, plan


def write_bundle(folder: Path, tasks: dict[str, Task], plan: list[dict], frames: np.ndarray,
                 proof: Path) -> None:
    """The directory remains unpublished until every byte and row has been written."""
    n = sum(len(item["slots"]) for item in plan)
    folder.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        metadata = {
            s: stack.enter_context((folder / f"{s}.jsonl").open("w", encoding="utf-8", newline="\n"))
            for s in FRACTIONS
        }
        data = stack.enter_context((folder / "frames.npy").open("wb"))
        exact = stack.enter_context((folder / "frame-hashes.txt").open("w", encoding="ascii", newline="\n"))
        compact = stack.enter_context((folder / "dhash128.txt").open("w", encoding="ascii", newline="\n"))
        fingerprints = stack.enter_context(proof.open(encoding="ascii"))
        np.lib.format.write_array_header_2_0(data, {
            "descr": "|u1", "fortran_order": False, "shape": (n, *SHAPE),
        })
        for (slot, row), line in zip(examples(tasks, plan), fingerprints, strict=True):
            sha, bits = line.strip().split()
            rgb = memoryview(frames[slot])
            require(hashlib.sha256(rgb).hexdigest() == sha, "slot does not match staged fingerprint")
            data.write(rgb)
            exact.write(sha + "\n")
            compact.write(bits + "\n")
            metadata[row["split"]].write(dump_line(row))
    require(len(read_matrix(folder / "frames.npy")) == n, "published matrix length changed")


def publish(root: Path) -> None:
    configure()
    work = root / "continuity/v2"
    folder = work / "processed/agentnet"
    temporary = work / "processed/agentnet.partial"
    require(not folder.exists() and not temporary.exists(), "publication already exists")
    prepared, tasks, plan = reviewed(root)
    frames = read_matrix(work / "stage/frames.npy")
    write_bundle(temporary, tasks, plan, frames, work / "stage/eligible-fingerprints.txt")
    report = {
        "schema": SCHEMA, "partitions": prepared["partitions"],
        "prepared_sha256": file_digest(work / "data-reports/prepared.json"),
        "sha256": checksums(temporary, BUNDLE),
    }
    require(temporary.resolve().parent == folder.resolve().parent == (work / "processed").resolve(),
            "publication directory mismatch")
    temporary.rename(folder)
    write_json(work / "data-reports/published.json", report)
    print("Published separate split manifests. Verify the bundle before use.")
