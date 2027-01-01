"""Read-only V1 train selection. No text, commands or paths in returned summaries."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

# V1 train manifests and full NPY digests, see research/DESKTOP_REPRODUCTION.md.
LOCKS = {
    "agentnet": (
        "0a32ddc1ad61430201fea155b1a69ad26fa112d272c841d291e1af2b10f37539",
        "d12140d42939ff199797fb7e75ac757f7b2730a14a24b74c77ae8b502501a529",
    ),
    "video": (
        "26edd1d3e36e5174d793ceaa4ce5e99ca28035417d7c657bca553aa86c25d5c8",
        "3651502778875746ad180657a2b69971082d9d589e07704f3883f3b53dc666e9",
    ),
}
N = {"agentnet": (47685, 59607), "video": (56819, 71964)}
LIMIT = 96
WIDTH, HEIGHT = 384, 224


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root):
    """Check complete files bytewise before decoding only selected training rows."""
    for source, expected in LOCKS.items():
        for name, sha in zip(("train.jsonl", "frames.npy"), expected, strict=True):
            if digest(Path(root)/source/name) != sha:
                raise ValueError(f"Unexpected {source} {name} digest")


def key(source, *parts):
    data = json.dumps(["refer.transfer.v1", source, *parts],
                      ensure_ascii=False, separators=(",", ":")).encode("utf8")
    return hashlib.sha256(data).digest()


@dataclass(frozen=True)
class Pair:
    before: int
    after: int
    box: tuple[int, int, int, int]


def collect(source, rows):
    """Require a previously seen, same-source, same-group step predecessor."""
    field = {"agentnet": "trajectory", "video": "video"}[source]
    groups = set()
    pairs = defaultdict(list)
    known = {}
    last = -1
    for record in rows:
        i, group, step = record["index"], record["group"], record["step"]
        left, top, width, height = box = tuple(record["box"])
        if (record["split"] != "train" or type(i) is not int
                or not last < i < N[source][1] or not (0 <= left < left+width <= WIDTH)
                or not (0 <= top < top+height <= HEIGHT)):
            raise ValueError("Invalid training index, extent or partition")
        last = i
        prev = record["previous_index"]
        if known.get(prev) == (group, record[field], step-1, box):
            pairs[group].append(Pair(prev, i, box))
        known[i] = (group, record[field], step, box)
        groups.add(group)
    report = dict(rows=len(known), groups=len(groups), consecutive_groups=len(pairs),
                  consecutive_pairs=sum(len(v) for v in pairs.values()))
    return groups, pairs, report


def select(metadata):
    shared = set.intersection(*(value[0] for value in metadata.values()))
    result = {}
    for source, (_, by_group, support) in metadata.items():
        valid = sorted(set(by_group)-shared, key=lambda g: key(source, "group", g))
        chosen = [
            min(by_group[g], key=lambda p: key(source, "pair", g, p.before, p.after))
            for g in valid[:LIMIT]
        ]
        result[source] = (chosen, dict(support, shared_groups=len(shared),
                                       eligible_groups=len(valid), selected_groups=len(chosen)))
    return result


def read_pairs(root):
    verify(root)
    meta = {}
    for source in LOCKS:
        with (Path(root)/source/"train.jsonl").open(encoding="utf8") as f:
            meta[source] = collect(source, (json.loads(line) for line in f))
        if meta[source][2]["rows"] != N[source][0]:
            raise ValueError("Unexpected number of manifest rows")
    return select(meta)


def pixels(root, source):
    a = np.load(Path(root)/source/"frames.npy", mmap_mode="r", allow_pickle=False)
    if a.dtype != np.uint8 or a.flags.writeable or a.shape != (N[source][1], HEIGHT, WIDTH, 3):
        raise ValueError("Unexpected RGB array")
    return a


def exact(frame, patch):
    """All exact 32×32 RGB matches, independent of OpenCV and model scores."""
    if (frame.dtype != np.uint8 or patch.dtype != np.uint8
            or frame.shape != (HEIGHT, WIDTH, 3) or patch.shape != (32, 32, 3)):
        raise ValueError("Unexpected RGB geometry")
    # Each valid whole patch must contain this row, even if the crop is uniform.
    row = int(patch.astype(np.float64).var(axis=1).sum(1).argmax())
    data, needle = frame.tobytes(), patch[row].tobytes()
    start, matches = 0, []
    while (pos := data.find(needle, start)) != -1:
        start = pos+1
        if pos % 3:
            continue
        y, x = divmod(pos//3, WIDTH)
        y -= row
        if x <= WIDTH-32 and 0 <= y <= HEIGHT-32 and np.array_equal(frame[y:y+32, x:x+32], patch):
            matches.append((x+16, y+16))
    return matches


def tiles(frame, box, source, rank):
    """Select on the earlier frame only. No response, label or later pixels."""
    left, top, width, height = box
    coords = [(x, y) for x in range(24, WIDTH, 48) for y in range(40, HEIGHT, 48)
              if left+16 <= x <= left+width-16 and top+16 <= y <= top+height-16]
    if len(coords) < 7:
        return "extent", None
    coords.sort(key=lambda xy: key(source, "tile", rank, *xy))
    rich, distinct = 0, {}
    for x, y in coords:
        crop = frame[y-16:y+16, x-16:x+16]
        if crop.std(axis=(0, 1)).max() >= 8:
            rich += 1
            distinct.setdefault(crop.tobytes(), ((x, y), crop))
    if rich < 7:
        return "low_texture", None
    if len(distinct) < 7:
        return "repeated", None
    first, rest = [], []
    for point, crop in distinct.values():
        if len(first) < 2 and len(exact(frame, crop)) == 1:
            first.append((point, crop))
        else:
            rest.append((point, crop))
    if len(first) != 2:
        return "nonunique", None
    dots, data = zip(*first, *rest[:5], strict=True)
    return "eligible", (dots, np.stack(data))
