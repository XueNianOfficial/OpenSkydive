"""Validate only the pinned training manifest. Pixel access is separate and position-checked."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

PIN = "26edd1d3e36e5174d793ceaa4ce5e99ca28035417d7c657bca553aa86c25d5c8"
APPS = ("excel", "vscode", "blender")
SHAPE = (71964, 224, 384, 3)
BYTES = 224*384*3


@dataclass(frozen=True, repr=False)
class Clip:
    app: str
    group: str
    indices: tuple[int, ...]


def load_manifest(root: Path):
    source = root/"processed"/"video"
    raw = (source/"train.jsonl").read_bytes()
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("This experiment only accepts its pinned training manifest")
    audit = json.loads((root/"data-reports"/"audit.json").read_bytes())
    reference = json.loads((root/"data-reports"/"working-set.json").read_bytes())
    if audit["passed"] is not True or reference["video"]["sha256"]["train.jsonl"] != PIN:
        raise ValueError("Missing the processing audit or training pin")
    used = set()
    rows = defaultdict(list)
    for line in raw.splitlines():
        row = json.loads(line)
        idx = row["index"]
        if (type(idx) is not int or idx < 0 or idx >= SHAPE[0] or idx in used or
                row["app"] not in APPS or row["split"] != "train" or not row["group"]):
            raise ValueError("Invalid training index or split")
        used.add(idx)
        rows[row["video"]].append((row["step"], idx, row["pts_s"], row["previous_index"],
                                  row["app"], row["group"]))
    if len(used) != 56819 or len(rows) != 114:
        raise ValueError("Unexpected sample count")
    result = []
    for items in rows.values():
        items.sort()
        if len({item[4:] for item in items}) != 1 or len(items) < 161:
            raise ValueError("Mixed application, mixed component or truncated sequence")
        for pos, item in enumerate(items):
            if (item[0] != pos or item[3] != (-1 if pos == 0 else items[pos-1][1])
                    or not np.isfinite(item[2]) or (pos and item[2] <= items[pos-1][2])):
                raise ValueError("Bad chronology")
        result.append(Clip(items[0][4], items[0][5], tuple(x[1] for x in items)))
    return result


def fold_map(clips):
    by_group = defaultdict(list)
    for i, record in enumerate(clips):
        by_group[record.group].append(i)
    if Counter(map(len, by_group.values())) != {1: 77, 37: 1}:
        raise ValueError("Unexpected connected component sizes")
    a = {k for k, v in by_group.items() if len(v) == 37}
    for app, amount in zip(APPS, (11, 7, 2)):
        solo = [r.group for r in clips if r.app == app and len(by_group[r.group]) == 1]
        solo.sort(key=lambda g: sha256(("v-mem-20261229/"+g).encode("utf-8")).digest())
        a.update(solo[:amount])
    folds = tuple(tuple(i for i, clip in enumerate(clips) if (clip.group in a) == is_a)
                  for is_a in (True, False))
    for fold in folds:
        if Counter(clips[i].app for i in fold) != {key: 19 for key in APPS}:
            raise ValueError("Fold balance failed")
    if {clips[i].group for i in folds[0]} & {clips[i].group for i in folds[1]}:
        raise ValueError("A component crosses the two folds")
    return folds


def gaps(length):
    split = (length-24)//2
    return (range(24, split), range(split+24, length-24))


def permitted_rows(clips, fold):
    return frozenset(idx for i in fold for idx in clips[i].indices)


class CheckedFrames:
    """No matrix mapping. Each seek is limited to the authorized side of one train-only fold."""
    def __init__(self, root: Path, allowed):
        self.base = root/"processed"/"video"
        self.allowed = frozenset(allowed)
        self.count = 0

    def __enter__(self):
        mat, sha = self.base/"frames.npy", self.base/"frame-hashes.txt"
        if mat.stat().st_size != 128+SHAPE[0]*BYTES or sha.stat().st_size != SHAPE[0]*65:
            raise ValueError("Unexpected archive sizes")
        self.frames = mat.open("rb", buffering=0)
        try:
            if np.lib.format.read_magic(self.frames) != (2, 0):
                raise ValueError("Unexpected array encoding")
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(self.frames)
            if shape != SHAPE or fortran or dtype != np.uint8 or self.frames.tell() != 128:
                raise ValueError("Unexpected array schema")
            self.proof = sha.open("rb", buffering=0)
        except BaseException:
            self.frames.close()
            raise
        return self

    def __exit__(self, *_):
        self.frames.close()
        self.proof.close()

    def read(self, index):
        if type(index) is not int or index not in self.allowed or index < 0 or index >= SHAPE[0]:
            raise ValueError("Index is outside this authorized fold")
        self.frames.seek(128+index*BYTES)
        self.proof.seek(index*65)
        frame = self.frames.read(BYTES)
        expected = self.proof.read(65).strip()
        if len(frame) != BYTES or sha256(frame).hexdigest().encode() != expected:
            raise ValueError("Training row failed its content check")
        self.count += 1
        import cv2
        rgb = np.frombuffer(frame, np.uint8).reshape(SHAPE[1:])
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
