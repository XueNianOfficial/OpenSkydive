"""Join identical tasks and visual neighbors across both datasets, then freeze local splits."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from .agentnet import records
from .common import SHAPE, digest, file_digest, write_json
from .grouping import SEED, SPLITS, Groups, VisualIndex, assign
from .video import OFFSETS, selection, threshold


def read_numpy(path: Path) -> np.ndarray:
    frames = np.load(path, mmap_mode="r", allow_pickle=False)
    if frames.ndim != 4 or frames.shape[1:] != SHAPE or frames.dtype != np.uint8:
        raise ValueError("unexpected frame matrix")
    return frames


def agentnet(root: Path, index: VisualIndex, sizes: dict, report: dict) -> tuple[list, dict]:
    chunks = root / "processed/agentnet/chunks"
    decoded = json.loads((root / "data-reports/agentnet-decode.json").read_bytes())
    frames = read_numpy(chunks / "frames.npy")
    rows = list(records(chunks / "rows.jsonl"))
    if len(rows) != decoded["counts"]["decoded"] or len(rows) > len(frames):
        raise ValueError("partial AgentNet decode")
    tasks, originals, observations = {}, {}, set()
    retained, counts = [], Counter()
    for i, row in enumerate(rows):
        source = row["trajectory"]
        task = row["_task"]
        counts["task_merges"] += index.groups.join(source, tasks.setdefault(task, source))
        counts["original_task_merges"] += index.groups.join(
            source, originals.setdefault(row["_original_task"], source)
        )
        fingerprint = index.add(source, frames[i])
        key = (fingerprint, task, json.dumps(row["history"], sort_keys=True), row["action"], tuple(row["xy"]))
        if key in observations:
            counts["redundant_observations_removed"] += 1
            continue
        observations.add(key)
        sizes[source]["agentnet/" + row["os"]] += 1
        row.update(_source=source, _matrix="agentnet", _slot=i, _sha=fingerprint)
        retained.append(row)
        if (i + 1) % 10000 == 0:
            print(f"indexed {i+1} AgentNet frames", flush=True)
    counts["distinct_task_keys"] = len(tasks)
    counts["distinct_original_tasks"] = len(originals)
    report["agentnet"] = {"alignment": decoded, "grouping": counts}
    retained.sort(key=lambda row: (row["trajectory"], row["step"]))
    return retained, {"agentnet": frames}


def videos(root: Path, index: VisualIndex, sizes: dict, report: dict) -> tuple[list, dict]:
    chunks = root / "processed/video/chunks"
    matrices, rows, seen = {}, [], set()
    sources = []
    seconds, sampled_seconds, original = 0.0, 0.0, 0
    for n, item in enumerate(selection(root)):
        key = item["key"]
        meta = json.loads((chunks / f"{key}.json").read_bytes())
        if meta["key"] != key or meta["app"] != item["app"] or meta["offsets"] != list(OFFSETS):
            raise ValueError("video metadata disagree with selection")
        source = meta["video"]
        if meta["source_sha256"] in seen or source in matrices:
            continue
        seen.add(meta["source_sha256"])
        frames = read_numpy(chunks / f"{key}.npy")
        times = meta["pts_s"]
        if len(times) != len(frames) or any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("unverified PTS sequence")
        sizes[source]["video/" + meta["app"]] += 1
        matrices[source] = frames
        index.groups.find(source)
        sources.append({k: meta[k] for k in ("video", "source_sha256", "frames_sha256", "app", "key")})
        seconds += meta["duration"]
        sampled_seconds += times[-1] - times[0]
        original += meta["source_frames"]
        for i, t in enumerate(times):
            fingerprint = index.add(source, frames[i])
            rows.append({
                "_source": source, "_matrix": source, "_slot": i, "_sha": fingerprint,
                "id": digest(f"{source}:{i}"), "video": source, "step": i,
                "app": meta["app"], "pts_s": t, "sample_s": threshold(i), "box": meta["box"],
                "source_size": [meta["width"], meta["height"]],
            })
        if (n + 1) % 24 == 0:
            print(f"indexed {n+1} video sources", flush=True)
    report["video"] = {
        "original_frames": original, "verified_duration_s": seconds,
        "sampled_span_s": sampled_seconds, "unique_recordings": len(matrices), "offsets": OFFSETS,
    }
    write_json(root / "data-reports/video-sources.json", sources)
    return rows, matrices


def annotate(rows: list[dict], groups: Groups, partitions: dict[str, str]) -> None:
    previous = None
    for i, row in enumerate(rows):
        source = row["_source"]
        row["group"] = groups.find(source)
        row["split"] = partitions[row["group"]]
        row["previous_index"] = -1
        if previous and previous["_source"] == source and previous["step"] + 1 == row["step"]:
            row["previous_index"] = i - 1
        previous = row


def public_fields(row: dict) -> dict:
    return {k: v for k, v in row.items() if not k.startswith("_")}


def save(folder: Path, rows: list[dict], matrices: dict[str, np.ndarray]) -> dict:
    """Keep each source chronological and map each JSONL line to exactly one NPY frame."""
    folder.mkdir(exist_ok=True, parents=True)
    matrix = folder / "frames.partial"
    metadata = folder / "rows.partial"
    hashes = folder / "frame-hashes.partial"
    parts = {s: folder / f"{s}.partial" for s in SPLITS}
    with ExitStack() as stack, matrix.open("wb") as data, metadata.open("w", encoding="utf-8", newline="\n") as output, \
            hashes.open("w", encoding="ascii", newline="\n") as proof:
        files = {s: stack.enter_context(p.open("w", encoding="utf-8", newline="\n"))
                 for s, p in parts.items()}
        np.lib.format.write_array_header_2_0(data, {
            "descr": "|u1", "fortran_order": False, "shape": (len(rows), *SHAPE),
        })
        for idx, row in enumerate(rows):
            frame = matrices[row["_matrix"]][row["_slot"]]
            data.write(memoryview(frame))
            proof.write(row["_sha"] + "\n")
            output.write(json.dumps(public_fields(row), ensure_ascii=False, allow_nan=False,
                                    separators=(",", ":")) + "\n")
            files[row["split"]].write(json.dumps(
                {"index": idx, **public_fields(row)}, ensure_ascii=False,
                allow_nan=False, separators=(",", ":")) + "\n")
    if len(read_numpy(matrix)) != len(rows):
        raise ValueError("matrix row count mismatch")
    paths = {"frames.npy": matrix, "rows.jsonl": metadata, "frame-hashes.txt": hashes}
    paths.update({f"{s}.jsonl": p for s, p in parts.items()})
    for name, temp in paths.items():
        temp.replace(folder / name)
    return {name: file_digest(folder / name) for name in paths}


def summary(rows: list[dict]) -> dict:
    by_split = {}
    for split in SPLITS:
        part = [row for row in rows if row["split"] == split]
        summary = {
            "rows": len(part), "sources": len({x["_source"] for x in part}),
            "groups": len({x["group"] for x in part}),
            "unique_images": len({x["_sha"] for x in part}),
            "adjacent_pairs": sum(x["previous_index"] >= 0 for x in part),
        }
        if not part:
            raise ValueError("empty partition")
        if "trajectory" in part[0]:
            summary.update(
                actions=Counter(x["action"] for x in part),
                location_targets=sum(x["xy_valid"] for x in part),
                instructions_masked=sum(not x["instruction_valid"] for x in part),
                history_masked_steps=sum(h["action"] == "unknown" for x in part for h in x["history"]),
                os=Counter(x["os"] for x in part),
                apps=Counter(s for x in part for s in x["apps"]),
                history_lengths=Counter(len(x["history"]) for x in part),
            )
        else:
            gaps = np.array([x["pts_s"] - rows[x["previous_index"]]["pts_s"]
                             for x in part if x["previous_index"] >= 0])
            summary.update(
                videos_by_app=Counter({x["video"]: x["app"] for x in part}.values()),
                frames_by_app=Counter(x["app"] for x in part),
                dt_s_p0_p5_p50_p95_p100=np.percentile(gaps, [0, 5, 50, 95, 100]).tolist(),
                short_intervals=int((gaps < 0.75).sum()),
                identical_adjacent=sum(x["previous_index"] >= 0
                                       and x["_sha"] == rows[x["previous_index"]]["_sha"] for x in part),
            )
        by_split[split] = summary
    return by_split


def run(root: Path) -> None:
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    groups, sizes, report = Groups(), defaultdict(Counter), {"seed": SEED, "splits": SPLITS}
    index = VisualIndex(groups)
    bundles = {
        "agentnet": agentnet(root, index, sizes, report),
        "video": videos(root, index, sizes, report),
    }
    report["visual_index"] = index.counts
    partitions = assign(groups, sizes)
    all_groups = Counter()
    for name, (rows, _) in bundles.items():
        annotate(rows, groups, partitions)
        all_groups.update(x["group"] for x in rows)
        report[name]["partitions"] = summary(rows)
        print(name, {s: p["rows"] for s, p in report[name]["partitions"].items()}, flush=True)
    report["largest_component_rows"] = sorted(all_groups.values(), reverse=True)[:10]
    write_json(root / "data-reports/preflight.json", report)
    for name, (rows, matrices) in bundles.items():
        report[name]["sha256"] = save(root / "processed" / name, rows, matrices)
        print(f"wrote {name} rows={len(rows)}", flush=True)
    write_json(root / "data-reports/working-set.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
