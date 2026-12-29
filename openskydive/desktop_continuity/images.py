"""Bounded read-only split ZIP import. Geometry comes only from the verified Ubuntu PNG."""

from __future__ import annotations

import concurrent.futures
import struct
import zlib
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from openskydive.desktop_data.actions import COORDINATE, Action
from openskydive.desktop_data.archive import MAX_PNG, Member, SplitImageArchive, read_directory
from openskydive.desktop_data.common import HEIGHT, SHAPE, WIDTH, box_for, file_digest

from . import require
from .provenance import VOLUMES
from .selection import Task


class UbuntuArchive(SplitImageArchive):
    """The Ubuntu archive ends on disk 13. Retain the V1 local-header checks."""

    def __init__(self, directory: Path):
        self.paths = {}
        directory = directory.resolve(strict=True)
        for disk, (name, size, sha) in enumerate(VOLUMES):
            path = (directory / name).resolve(strict=True)
            require(path.parent == directory and path.stat().st_size == size, "incomplete Ubuntu part")
            self.paths[disk] = path
        for disk, (_, _, sha) in enumerate(VOLUMES):
            require(file_digest(self.paths[disk]) == sha, "Ubuntu part digest mismatch")
        end = len(VOLUMES) - 1
        self.members, self.counts, disk, boundary = read_directory(self.paths[end], set(self.paths))
        require(end == disk == 13, "unexpected Ubuntu directory disk")
        self.limits = {i: p.stat().st_size for i, p in self.paths.items()}
        self.limits[end] = boundary
        self.handles = {}


def rgb_bytes(member: Member, compressed: bytes) -> tuple[bytes, int, int, int]:
    """Accept only checked, non-interlaced, RGB8/RGBA8. Omit ancillary data before decoding."""
    require(0 < member.size <= MAX_PNG and 0 < len(compressed) == member.compressed <= MAX_PNG,
            "compressed_size")
    inflater = zlib.decompressobj(-15)
    raw = inflater.decompress(compressed, member.size + 1)
    require(len(raw) == member.size and inflater.eof and not inflater.unused_data
            and not inflater.unconsumed_tail and zlib.crc32(raw) == member.crc, "zip_crc_or_size")
    require(len(raw) >= 45 and raw[:16] == b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", "png_header")
    width, height, depth, color, compression, filtering, interlace = struct.unpack_from(">IIBBBBB", raw, 16)
    require(depth == 8 and color in (2, 6) and compression == filtering == interlace == 0, "png_mode")
    require(32 <= width <= 16384 and 32 <= height <= 16384 and width * height <= 36_000_000,
            "png_dimensions")
    view, sanitized, pos = memoryview(raw), [raw[:8]], 8
    chunks = 0
    has_pixels = False
    while pos + 12 <= len(raw):
        size, tag = struct.unpack_from(">I4s", raw, pos)
        end = pos + 8 + size
        chunks += 1
        require(chunks <= 4096 and end + 4 <= len(raw), "png_chunk_bounds")
        require(zlib.crc32(view[pos+4:end]) == struct.unpack_from(">I", raw, end)[0], "png_crc")
        if tag == b"IHDR":
            require(pos == 8, "second_png_header")
        elif tag == b"IDAT":
            has_pixels = True
        elif tag == b"IEND":
            require(has_pixels and size == 0 and end + 4 == len(raw), "png_ending")
            sanitized.append(view[pos:end+4])
            return b"".join(sanitized), width, height, color
        elif tag == b"tRNS":
            raise ValueError("ambiguous_transparency")
        elif tag[:1].isupper():
            raise ValueError("unsupported_critical_chunk")
        if tag in (b"IHDR", b"IDAT"):
            sanitized.append(view[pos:end+4])
        pos = end + 4
    raise ValueError("png_ending")


def canvas_label(action: Action, size: tuple[int, int]) -> dict:
    """Verify the inverse map on the PNG canvas. Never infer unavailable monitor dimensions."""
    box = box_for(*size)
    left, top, width, height = box
    require(width > 0 and height > 0, "empty_content_box")
    require((action.action in COORDINATE) == (action.xy is not None), "coordinate_mask")
    encoded = action.canvas(box)
    if action.xy is not None:
        x, y = encoded["xy"]
        reverse = ((x * WIDTH - left) / width, (y * HEIGHT - top) / height)
        for original, actual in zip(action.xy, reverse, strict=True):
            require(0.0 <= original <= 1.0 and abs(actual - original) <= 1e-8, "coordinate_roundtrip")
    return encoded


def decode(member: Member, compressed: bytes, action: Action) -> tuple[np.ndarray, tuple[int, int], int]:
    png, w, h, color = rgb_bytes(member, compressed)
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    channels = 4 if color == 6 else 3
    require(image is not None and image.dtype == np.uint8 and image.shape == (h, w, channels), "png_decode")
    if channels == 4:
        require(int(image[..., 3].min()) == 255, "ambiguous_transparency")
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    canvas_label(action, (w, h))
    left, top, ww, hh = box_for(w, h)
    result = np.zeros(SHAPE, dtype=np.uint8)
    scaled = cv2.resize(image, (ww, hh), interpolation=cv2.INTER_AREA)
    cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB, dst=result[top:top+hh, left:left+ww])
    return result, (w, h), color


@dataclass(frozen=True, slots=True)
class Placement:
    slots: tuple[int, ...]
    size: tuple[int, int]


def placement(sequence: list[tuple[int, tuple[int, int]] | None]) -> Placement | None:
    if not sequence or any(x is None for x in sequence):
        return None
    sizes = {x[1] for x in sequence}
    if len(sizes) != 1:
        return None
    return Placement(tuple(x[0] for x in sequence), sizes.pop())


def load_frames(archive: UbuntuArchive, tasks: dict[str, Task], target: Path, jobs: int):
    """Decode in disk order. Failed members invalidate the full source, including successful siblings."""
    require(1 <= jobs <= 5 and bool(tasks), "invalid import workload")
    missing = set()
    placements = {}
    members = []
    for key, task in tasks.items():
        if any(step.image not in archive.members for step in task.steps):
            missing.add(key)
            continue
        placements[key] = [None] * len(task.steps)
        members.extend((archive.members[step.image], key, i) for i, step in enumerate(task.steps))
    members.sort(key=lambda record: (record[0].disk, record[0].offset))
    require(bool(members), "no complete archive matches")
    matrix = np.lib.format.open_memmap(target, mode="w+", dtype=np.uint8, shape=(len(members), *SHAPE))
    counts, failures, invalid = Counter(), Counter(), {}
    pending = deque()

    def finish():
        slot, key, i, future = pending.popleft()
        try:
            rgb, size, color = future.result()
        except (ValueError, cv2.error, zlib.error) as exc:
            reason = str(exc) if type(exc) is ValueError else "codec_failure"
            failures[reason] += 1
            invalid.setdefault(key, "decode_failed")
            return
        matrix[slot] = rgb
        placements[key][i] = (slot, size)
        counts["decoded_rgb" if color == 2 else "decoded_rgba_opaque"] += 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for slot, (member, key, i) in enumerate(members):
            try:
                raw = archive.compressed(member)
            except ValueError as exc:
                failures[str(exc)] += 1
                invalid.setdefault(key, "read_failed")
                continue
            future = pool.submit(decode, member, raw, tasks[key].steps[i].label)
            pending.append((slot, key, i, future))
            if len(pending) >= jobs * 3:
                finish()
        while pending:
            finish()
    matrix.flush()
    del matrix
    accepted = {}
    for key, sequence in placements.items():
        item = placement(sequence)
        if item is None:
            invalid.setdefault(key, "unstable_png_dimensions")
        else:
            require(key not in invalid, "contradictory decode status")
            accepted[key] = item
    invalid.update({key: "missing_member" for key in missing})
    removed = Counter()
    for key, reason in invalid.items():
        removed[reason] += len(tasks[key].steps)
    require(len(tasks) == len(accepted) + len(invalid), "incomplete decode accounting")
    return accepted, {
        "archive": dict(archive.counts), "members": counts, "failed_members": failures,
        "rejected_sources": Counter(invalid.values()), "rejected_rows": removed,
        "accepted_sources": len(accepted), "accepted_rows": sum(len(p.slots) for p in accepted.values()),
        "coordinate_reference": "PNG width and height with normalized labels only",
        "physical_monitor_size_known": False, "elapsed_time_known": False,
    }
