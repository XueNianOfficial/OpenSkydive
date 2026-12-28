"""Prepare causal, label-only AgentNet rows and verified RGBs for the desktop study."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import struct
import warnings
import zlib
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .actions import HISTORY, UNKNOWN, Action, instruction_text, parse_action, task_key
from .archive import Member, SplitImageArchive, verified_png
from .common import SHAPE, box_for, digest, write_json

APPS = frozenset((
    "google chrome", "microsoft edge", "microsoft excel", "visual studio code", "file explorer",
    "microsoft word", "microsoft powerpoint", "safari", "adobe photoshop", "microsoft outlook",
    "windows settings", "zoom", "discord", "slack", "spotify", "wechat", "gimp", "notepad",
    "adobe acrobat", "blender", "calculator", "google docs", "google sheets", "google slides",
    "firefox", "mozilla firefox", "finder", "adobe illustrator", "microsoft teams",
    "windows explorer", "apple notes", "paint", "obs studio", "vlc media player", "pycharm",
    "intellij idea", "windows terminal", "notion", "github desktop", "obsidian", "telegram",
    "steam", "google drive", "adobe premiere pro", "microsoft onenote", "libreoffice writer",
    "whatsapp", "visual studio", "adobe lightroom", "skype", "powershell", "windows media player",
    "xcode", "apple music", "keynote", "pages", "numbers", "sublime text", "microsoft paint",
))
MAX_LINE = 8 * 1024**2


def records(path: Path):
    with path.open("rb") as source:
        while line := source.readline(MAX_LINE + 1):
            if len(line) > MAX_LINE:
                raise ValueError("oversized JSONL record")
            yield json.loads(line)


def apps_of(meta: dict) -> list[str]:
    names = {re.sub(r"[^a-z]+", " ", x.lower()).strip() for x in meta["applications"] if type(x) is str}
    return sorted(APPS.intersection(names)) or (["other"] if names else ["unknown"])


@dataclass(slots=True, frozen=True)
class Candidate:
    trajectory: str
    key: str
    raw_key: str
    step: int
    os: str
    apps: list[str]
    ratio: float
    instruction: str
    history: tuple[Action, ...]
    label: Action

    def row(self, box: tuple[int, int, int, int], w: int, h: int) -> dict:
        return {
            "id": digest(f"{self.trajectory}:{self.step}"), "trajectory": self.trajectory,
            "_task": self.key, "_original_task": self.raw_key, "step": self.step,
            "os": self.os, "apps": self.apps,
            "instruction": self.instruction, "instruction_valid": bool(self.instruction),
            "history": [previous.canvas(box) for previous in self.history],
            **self.label.canvas(box), "box": box, "source_size": [w, h],
        }


def candidates(source: Path, members: dict[str, Member], counts: Counter) -> dict[str, Candidate]:
    metadata = {}
    for record in records(source / "meta_data_merged.jsonl"):
        if record["system"] not in ("Windows", "Darwin"):
            continue
        tid = record["task_id"]
        if tid in metadata:
            raise ValueError("duplicate task metadata")
        metadata[tid] = record
    counts["metadata_tasks"] = len(metadata)
    used, conflicts, result = set(), set(), {}
    for task in records(source / "agentnet_win_mac_18k.jsonl"):
        tid = task["task_id"]
        trajectory = task["traj"]
        counts["source_tasks"] += 1
        counts["source_steps"] += len(trajectory)
        matches = [i for i, st in enumerate(trajectory) if st["image"] in members]
        counts["selected_by_path"] += len(matches)
        counts["path_unavailable"] += len(trajectory) - len(matches)
        if not matches:
            counts["no_selected_image_tasks"] += 1
            continue
        counts["selected_source_tasks"] += 1
        counts["fully_selected_source_tasks"] += len(matches) == len(trajectory)
        counts["adjacent_by_path"] += sum(j == i + 1 for i, j in zip(matches, matches[1:]))
        if tid in used:
            counts["repeated_task_records"] += 1
            counts["repeated_task_selected_steps"] += len(matches)
            continue
        used.add(tid)
        meta = metadata.get(tid)
        if not meta or task["instruction"] != meta["instruction"]:
            counts["task_metadata_mismatch"] += len(matches)
            continue
        if any(st["index"] != i for i, st in enumerate(trajectory)):
            counts["step_index_mismatch"] += len(matches)
            continue
        ratio = float(meta["screen_width"]) / float(meta["screen_height"])
        if not 0.1 < ratio < 10:
            counts["invalid_screen_geometry"] += len(matches)
            continue
        instruction = instruction_text(task["instruction"])
        normalized = task_key(instruction) or task_key(task["instruction"])
        task_hash = digest(normalized or tid)
        raw_key = digest(task_key(task["instruction"]) or tid)
        apps = apps_of(meta)
        trajectory_id = digest(tid)
        # Strictly prior codes only. Missing image coverage does not imply missing past actions.
        parsed = [parse_action(st["value"]["code"]) for st in trajectory[:matches[-1]+1]]
        for i in matches:
            name = trajectory[i]["image"]
            action = parsed[i]
            if action == UNKNOWN:
                counts["unknown_target"] += 1
                continue
            candidate = Candidate(
                trajectory_id, task_hash, raw_key, i, meta["system"], apps, ratio, instruction,
                tuple(parsed[max(0, i-HISTORY):i]), action,
            )
            if name in result:
                counts["reused_name_steps"] += 1
                if result[name].label != action:
                    conflicts.add(name)
            else:
                result[name] = candidate
    for name in conflicts:
        del result[name]
    counts["conflicting_names_removed"] = len(conflicts)
    counts["candidate_images"] = len(result)
    counts["unlinked_or_excluded_archive_images"] = len(members) - len(result)
    return result


def decode(member: Member, data: bytes, item: Candidate) -> tuple[np.ndarray, dict, float]:
    raw = verified_png(member, data)
    w, h = struct.unpack_from(">II", raw, 16)
    box = box_for(w, h)
    ratio_error = abs(w / h / item.ratio - 1.0)
    if ratio_error > 0.025:
        raise ValueError("aspect_mismatch")
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.shape != (h, w, 3):
        raise ValueError("png_shape")
    left, top, ww, hh = box
    canvas = np.zeros(SHAPE, dtype=np.uint8)
    scaled = cv2.resize(image, (ww, hh), interpolation=cv2.INTER_AREA)
    cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB, dst=canvas[top:top+hh, left:left+ww])
    return canvas, item.row(box, w, h), ratio_error


def verified_rows(archive: SplitImageArchive, selected: dict[str, Candidate], jobs: int, counts: Counter):
    members = sorted((archive.members[name] for name in selected), key=lambda x: (x.disk, x.offset))
    pending = deque()

    def finish():
        try:
            return pending.popleft().result()
        except (cv2.error, zlib.error, ValueError) as exc:
            category = str(exc) if isinstance(exc, ValueError) else type(exc).__module__
            counts[f"decode_failure_{category}"] += 1
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for member in members:
            try:
                compressed = archive.compressed(member)
            except ValueError as exc:
                counts[f"read_failure_{exc}"] += 1
                continue
            pending.append(pool.submit(decode, member, compressed, selected[member.name]))
            if len(pending) >= jobs * 3 and (result := finish()) is not None:
                yield result
        while pending:
            if (result := finish()) is not None:
                yield result


def run(root: Path, volumes: list[int], jobs: int) -> None:
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    source = root / "sources/agentnet"
    stage = root / "processed/agentnet/chunks"
    stage.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with SplitImageArchive(source / "win_mac_images", volumes) as archive:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            selected = candidates(source, archive.members, counts)
        report = {"volumes": [*volumes, "zip"], "archive": archive.counts, "counts": counts}
        write_json(root / "data-reports/agentnet-selection.json", report)
        print(json.dumps(report), flush=True)
        if not selected:
            raise ValueError("empty working set")
        frames = np.lib.format.open_memmap(stage / "frames.npy", mode="w+", dtype=np.uint8,
                                            shape=(len(selected), *SHAPE))
        max_error = 0.0
        with (stage / "rows.jsonl").open("w", encoding="utf-8") as rows:
            for frame, row, ratio_error in verified_rows(archive, selected, jobs, counts):
                frames[counts["decoded"]] = frame
                rows.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                max_error = max(max_error, ratio_error)
                counts["decoded"] += 1
                if counts["decoded"] % 4000 == 0:
                    print(f"decoded {counts['decoded']}", flush=True)
        frames.flush()
        report["max_retained_aspect_error"] = max_error
        write_json(root / "data-reports/agentnet-decode.json", report)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--volumes", nargs="+", type=int, default=[1, 2, 9, 17])
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    run(args.root, args.volumes, args.jobs)
