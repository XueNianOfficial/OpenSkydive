"""Rescan local bundles, source annotations and recorded time independently of training."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import subprocess
import warnings
from collections import Counter, defaultdict, deque
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .actions import CLASSES, COORDINATE, HISTORY, SENSITIVE, instruction_text, parse_action, task_key
from .agentnet import records
from .archive import SplitImageArchive, verified_png
from .build import read_numpy
from .common import HEIGHT, SHAPE, WIDTH, box_for, digest, file_digest, write_json
from .grouping import SPLITS, Groups, VisualIndex
from .video import INPUT_FLAGS, MP4, selection, threshold

BASE = {"id", "group", "split", "step", "previous_index", "box", "source_size"}
AGENT = BASE | {"trajectory", "os", "apps", "instruction", "instruction_valid", "history",
                "action", "xy", "xy_valid"}
VIDEO = BASE | {"video", "app", "pts_s", "sample_s"}
ACTION = {"action", "xy", "xy_valid"}


def check(value, reason: str) -> None:
    if not value:
        raise ValueError(reason)


def validate_action(action: dict, box: list, history: bool = False) -> None:
    name = action["action"]
    check(name in CLASSES or (history and name == "unknown"), "unexpected action class")
    check(action["xy_valid"] is (name in COORDINATE), "incorrect location mask")
    if not action["xy_valid"]:
        check(action["xy"] == [0.0, 0.0], "unexpected unmasked coordinates")
        return
    x, y = action["xy"]
    left, top, w, h = box
    check(left - 1e-8 <= x * WIDTH <= left + w + 1e-8, "x in letterbox")
    check(top - 1e-8 <= y * HEIGHT <= top + h + 1e-8, "y in letterbox")


def validate_row(row: dict, agent: bool) -> None:
    check(set(row) == (AGENT if agent else VIDEO), "unexpected model row fields")
    check(row["split"] in SPLITS and row["step"] >= 0, "invalid step or partition")
    check(list(box_for(*row["source_size"])) == row["box"], "incorrect letterbox geometry")
    source = row["trajectory"] if agent else row["video"]
    check(row["id"] == digest(f"{source}:{row['step']}"), "invalid example identity")
    if agent:
        validate_action(row, row["box"])
        check(len(row["history"]) == min(HISTORY, row["step"]), "history length mismatch")
        for previous in row["history"]:
            check(set(previous) == ACTION, "unexpected history field")
            validate_action(previous, row["box"], True)
        text = row["instruction"]
        check(bool(text) is row["instruction_valid"], "instruction mask mismatch")
        check(len(text) <= 512 and not SENSITIVE.search(text), "sensitive instruction indicator")
        check(not re.search(r"(?i)\w+@\w+|https?://|(?:\d[\s().-]*){7,}", text), "unclean instruction")
    else:
        check(math.isfinite(row["pts_s"]), "non-finite timestamp")
        check(row["sample_s"] == threshold(row["step"]), "sampling timetable mismatch")


def isolated(table: dict, key: str, split: str) -> None:
    check(table.setdefault(key, split) == split, "identity crosses partitions")


def inspect_bundle(root: Path, name: str, index: VisualIndex, tables: dict, report: dict) -> dict:
    folder = root / "processed" / name
    frames = read_numpy(folder / "frames.npy")
    by_source = defaultdict(dict)
    counts, prior, ids, complete = Counter(), None, set(), set()
    agent = name == "agentnet"
    parts = {s: records(folder / f"{s}.jsonl") for s in SPLITS}
    with (folder / "frame-hashes.txt").open("r", encoding="ascii") as hashes:
        data = zip(frames, records(folder / "rows.jsonl"), hashes, strict=True)
        for i, (frame, row, line) in enumerate(data):
            validate_row(row, agent)
            check(row["id"] not in ids, "reused example identifier")
            ids.add(row["id"])
            source = row["trajectory"] if agent else row["video"]
            split, step = row["split"], row["step"]
            check(next(parts[split]) == {"index": i, **row}, "split manifest mismatch")
            isolated(tables["source"], source, split)
            isolated(tables["group"], row["group"], split)
            if source != prior:
                check(source not in complete, "non-contiguous source")
                complete.add(source)
                first, previous = row, None
            else:
                check(step > previous["step"], "non-increasing step number")
                check(row["group"] == previous["group"], "source in multiple groups")
            adjacent = previous is not None and previous["step"] + 1 == step
            check(row["previous_index"] == (i - 1 if adjacent else -1), "invalid previous pointer")
            left, top, w, h = row["box"]
            check(not (frame[:top].any() or frame[top+h:].any()
                       or frame[:, :left].any() or frame[:, left+w:].any()), "nonzero letterbox")
            sha = index.add(split, frame)
            check(sha == line.strip(), "frame hash mismatch")
            check(len(set(map(index.groups.find, SPLITS))) == len(SPLITS), "visual split leakage")
            row["_sha"] = sha
            if agent:
                if row["instruction"] and task_key(row["instruction"]):
                    isolated(tables["visible_instruction"], task_key(row["instruction"]), split)
                counts["xy_targets"] += row["xy_valid"]
            else:
                check(step == 0 if previous is None else adjacent, "video step gap")
                check(previous is None or row["pts_s"] > previous["pts_s"], "nonpositive dt")
                error = row["pts_s"] - first["pts_s"] - row["sample_s"]
                check(error >= -0.000011, "frame selected ahead of schedule")
                counts["max_late_s"] = max(counts["max_late_s"], error)
            by_source[source][step] = row
            counts["rows"] += 1
            counts["adjacent_pairs"] += adjacent
            previous, prior = row, source
    check(all(next(rows, None) is None for rows in parts.values()), "orphan split rows")
    counts["sources"] = len(by_source)
    report[name] = counts
    print(f"verified {name} rows={counts['rows']} sources={counts['sources']}", flush=True)
    return by_source


def recheck_actions(root: Path, by_source: dict, volumes: list[int], report: dict) -> None:
    base = root / "sources/agentnet"
    originals, sampled = {}, Counter()
    with SplitImageArchive(base / "win_mac_images", volumes) as archive:
        for task in records(base / "agentnet_win_mac_18k.jsonl"):
            source = digest(task["task_id"])
            selected = by_source.pop(source, None)
            if not selected:
                continue
            prior = deque(maxlen=HISTORY)
            text = instruction_text(task["instruction"])
            for i, step in enumerate(task["traj"]):
                if not selected:
                    break
                current = parse_action(step["value"]["code"])
                if i in selected:
                    row = selected.pop(i)
                    check(row["instruction"] == text, "task input differs from initial instruction")
                    if original := task_key(task["instruction"]):
                        isolated(originals, original, row["split"])
                    box = tuple(row["box"])
                    check(row["history"] == [x.canvas(box) for x in prior], "non-causal history")
                    check({k: row[k] for k in ACTION} == current.canvas(box), "label mismatch")
                    check(step["image"] in archive.members, "unmatched screenshot")
                    sampled["source_label_checks"] += 1
                    if row["id"].startswith("00"):
                        member = archive.members[step["image"]]
                        data = verified_png(member, archive.compressed(member))
                        canvas = np.zeros(SHAPE, dtype=np.uint8)
                        x, y, w, h = box
                        with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
                            original_rgb = np.asarray(image.convert("RGB"))
                            canvas[y:y+h, x:x+w] = cv2.resize(original_rgb, (w, h), interpolation=cv2.INTER_AREA)
                        check(hashlib.sha256(memoryview(canvas)).hexdigest() == row["_sha"], "source RGB mismatch")
                        sampled["independent_png_decodes"] += 1
                prior.append(current)
            check(not selected, "unknown trajectory step")
    check(not by_source, "unknown trajectory")
    report["agentnet"].update(sampled)


def verify_pts(path: Path, rows: dict) -> int:
    result = subprocess.run(
        ["ffprobe", "-v", "error", *INPUT_FLAGS, "-i", str(path), "-select_streams", "v:0",
         "-show_entries", "stream=time_base:frame=best_effort_timestamp", "-of", "json"],
        capture_output=True, timeout=120,
    )
    check(result.returncode == 0, "independent timestamp probe failed")
    data = json.loads(result.stdout)
    base = Fraction(data["streams"][0]["time_base"])
    times = [float(int(x["best_effort_timestamp"]) * base) for x in data["frames"]]
    selected = []
    for t in times:
        if t - times[0] + 0.00001 >= threshold(len(selected)):
            selected.append(t)
    check(selected == [row["pts_s"] for row in rows.values()], "independent timestamp mismatch")
    return len(selected)


def recheck_videos(root: Path, by_source: dict, report: dict) -> None:
    samples, seen, checks = {}, set(), Counter()
    for item in selection(root):
        source = digest(MP4.fullmatch(item["path"])[2])
        path = root / "sources/computer-use-large" / item["path"]
        folder = root / "processed/video/chunks"
        meta = json.loads((folder / (item["key"] + ".json")).read_bytes())
        sha = file_digest(path)
        check(sha == meta["source_sha256"], "source movie hash mismatch")
        if sha in seen:
            continue
        seen.add(sha)
        rows = by_source.pop(source)
        check(meta["pts_s"] == [row["pts_s"] for row in rows.values()], "sampled PTS changed")
        check(all(row["app"] == item["app"] for row in rows.values()), "unexpected video application")
        checks["video_hashes"] += 1
        checks["verified_pts"] += len(rows)
        if item["app"] not in samples:
            samples[item["app"]] = verify_pts(path, rows)
    check(not by_source, "unmatched video source")
    report["video"].update(checks)
    report["video"]["independent_probe_frames_by_app"] = samples


def run(root: Path) -> None:
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    report, tables = {}, defaultdict(dict)
    frozen = json.loads((root / "data-reports/working-set.json").read_bytes())
    index = VisualIndex(Groups())
    for name in ("agentnet", "video"):
        by_source = inspect_bundle(root, name, index, tables, report)
        if name == "agentnet":
            volumes = [n for n in frozen[name]["alignment"]["volumes"] if type(n) is int]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                recheck_actions(root, by_source, volumes, report)
        else:
            recheck_videos(root, by_source, report)
        for filename in ("frames.npy", "rows.jsonl", "frame-hashes.txt", *(f"{s}.jsonl" for s in SPLITS)):
            actual = file_digest(root / "processed" / name / filename)
            check(actual == frozen[name]["sha256"][filename], "artifact checksum mismatch")
    report["cross_partition_visual_checks"] = index.counts
    report["identities_checked"] = {key: len(value) for key, value in tables.items()}
    report["passed"] = True
    write_json(root / "data-reports/audit.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
