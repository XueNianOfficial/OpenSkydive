"""Allowlisted split readers. Never concatenate, cache or fingerprint an entire RGB matrix."""

from __future__ import annotations

from collections import deque
import hashlib
import json
import math
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from openskydive.desktop_data.actions import CLASSES, COORDINATE, HISTORY, SENSITIVE, task_key
from openskydive.desktop_data.common import SHAPE, WIDTH, HEIGHT, box_for, digest, file_digest
from openskydive.desktop_policy.model import bytes_array, history_array

from .protocol import AUDITS, PINS, SPLITS, TRAIN_ROWS, read_verified, require

BASE = {"index", "id", "group", "split", "step", "previous_index", "box", "source_size"}
LABEL = {"action", "xy", "xy_valid"}
AGENT = BASE | LABEL | {"trajectory", "os", "apps", "instruction", "instruction_valid", "history"}
VIDEO = BASE | {"video", "app", "pts_s", "sample_s"}
HEX = re.compile(r"[0-9a-f]{64}")
SOURCE_ID = {"v1": 1, "v2": 2, "video": 3}


def directory(root: Path, name: str) -> Path:
    require(name in SOURCE_ID, "unauthorized dataset")
    return root / "continuity/v2" if name == "v2" else root


def verify_audits(root: Path) -> dict:
    """Anchor historical full-release audits without opening any held-out manifest or RGB."""
    sizes = {}
    for release, proofs in AUDITS.items():
        folder = directory(root, release) / "data-reports"
        audit = read_verified(folder / "audit.json", proofs["audit.json"])
        require(audit["passed"] is True, "unverified partition")
        if release == "v2":
            require(audit["published_sha256"] == proofs["published.json"]
                    and audit["schema"] == "desktop-continuity/2"
                    and all(audit[k] == 0 for k in
                            ("old_sha256_hits", "old_dhash_unresolved", "cross_component_visual_hits")),
                    "V2 quarantine or audit changed")
            published = read_verified(folder / "published.json", proofs["published.json"])
            require(published["schema"] == audit["schema"], "unexpected V2 schema")
            reports = {"v2": published}
        else:
            frozen = read_verified(folder / "working-set.json", proofs["working-set.json"])
            reports = {"v1": frozen["agentnet"], "video": frozen["video"]}
        for name, report in reports.items():
            hashes = report["sha256"]
            require(hashes["frame-hashes.txt"] == PINS[name]["rgb"], "RGB index anchor changed")
            sizes[name] = {}
            for split in ("train", "dev"):
                require(hashes[split + ".jsonl"] == PINS[name][split], "manifest anchor changed")
                sizes[name][split] = report["partitions"][split]["rows"]
    require(all(sizes[k]["train"] == v for k, v in TRAIN_ROWS.items()),
            "changed training population")
    return sizes


class Isolation:
    """Recheck visible keys and exact frame links. The pinned audits cover original keys and near links."""

    def __init__(self, excluded=()):
        self.excluded = set(excluded)
        self.owners = {}

    def add(self, name, source, group, text, rgb):
        owner = ("v2" if name == "v2" else "v1", group)
        keys = [("source", source), ("component", group), ("rgb", rgb)]
        if key := task_key(text):
            keys.append(("instruction", key))
        for kind, value in keys:
            witness = digest(kind + "/" + value)
            require(witness not in self.excluded, "train/development collision")
            require(self.owners.setdefault(witness, owner) == owner, "cross-component identity")

    def witnesses(self):
        # Local overlap proof for a later dev-only process. No text or raw RGB is retained.
        return np.asarray(sorted(self.owners), dtype="S64")


def point_in_source(event, box, *, allow_unknown=False):
    name, valid = event["action"], event["xy_valid"]
    require(name in CLASSES or (allow_unknown and name == "unknown"), "unsupported action")
    require(valid is (name in COORDINATE), "inconsistent location mask")
    x, y = event["xy"]
    if not valid:
        require(x == y == 0., "unmasked coordinate")
        return name, None
    left, top, width, height = box
    u, v = (x * WIDTH - left) / width, (y * HEIGHT - top) / height
    require(-1e-8 <= u <= 1 + 1e-8 and -1e-8 <= v <= 1 + 1e-8, "point in padding")
    return name, (u, v)


def validate_event(row, name, prior):
    step = row["step"]
    require(row["os"] in (("Ubuntu",) if name == "v2" else ("Windows", "Darwin")),
            "unexpected platform")
    if name == "v2":
        require(row["time_valid"] is False, "unexpected action timestamp")
    text = row["instruction"]
    require(isinstance(text, str) and row["instruction_valid"] is bool(text)
            and len(text) <= 512 and not SENSITIVE.search(text), "invalid instruction")
    seq = row["history"]
    require(len(seq) == min(step, 32 if name == "v2" else HISTORY), "wrong history length")
    # Coordinates in a V1 prefix use the *current* box. Compare in unpadded coordinates.
    known = dict(prior)
    past = seq[-HISTORY:]
    for k, event in enumerate(past, step - len(past)):
        require(set(event) == LABEL, "extra history fields")
        action, xy = point_in_source(event, row["box"], allow_unknown=name == "v1")
        if k in known:
            a, p = known[k]
            require(a == action and (p is None or all(math.isclose(x, y, abs_tol=1e-9)
                                                       for x, y in zip(p, xy, strict=True))),
                    "prefix contradicts earlier label")
    prior.append((step, point_in_source(row, row["box"])))
    return past


class Partition:
    """Every pixel read goes through local row -> this release's global row -> checked RGB copy."""

    def __init__(self, root: Path, name: str, split: str, n: int, isolation: Isolation):
        require(name in SOURCE_ID and split in ("train", "dev") and n > 0, "unauthorized partition")
        self.name, self.split = name, split
        labeled = name != "video"
        folder = directory(root, name) / "processed" / ("agentnet" if labeled else "video")
        manifest = folder / (split + ".jsonl")
        hashes = folder / "frame-hashes.txt"
        self.sidecar = PINS[name][split]
        require(file_digest(manifest) == self.sidecar and file_digest(hashes) == PINS[name]["rgb"],
                "split or RGB index digest mismatch")
        self._frames = np.load(folder / "frames.npy", mmap_mode="r", allow_pickle=False)
        require(self._frames.dtype == np.uint8 and self._frames.ndim == 4
                and self._frames.flags.c_contiguous and self._frames.shape[1:] == SHAPE
                and hashes.stat().st_size == len(self._frames) * 65, "bad RGB matrix or digest index")
        self.indices = np.empty(n, dtype=np.int64)
        self.prev = np.full(n, -1, dtype=np.int64)
        self.nxt = np.full(n, -1, dtype=np.int64)
        self.dt = np.zeros(n, dtype=np.float32)
        self.action = np.full(n, -100, dtype=np.int64)
        self.point = np.zeros(n, dtype=bool)
        self.xy = np.zeros((n, 2), dtype=np.float64)
        self.history = np.zeros((n, HISTORY, 4), dtype=np.float32)
        self._proof = []
        self.io = {"frames": 0, "bytes": 0, "copy_s": 0., "hash_s": 0.}
        self.sources = np.empty(n, dtype="U64")
        self.groups = np.empty(n, dtype="U64")
        self.steps = np.empty(n, dtype=np.int64)
        fields = VIDEO if not labeled else AGENT | ({"time_valid"} if name == "v2" else set())
        messages, seen, previous = [], set(), None
        prior = deque(maxlen=HISTORY)
        consumed = hashlib.sha256()
        with manifest.open("rb") as rows, hashes.open("rb") as table:
            for i, line in zip(range(n), rows, strict=True):
                consumed.update(line)
                row = json.loads(line)
                require(set(row) == fields and row["split"] == split, "mixed split or bad metadata")
                source = row["trajectory" if labeled else "video"]
                group, step, index = row["group"], row["step"], row["index"]
                require(HEX.fullmatch(source) and HEX.fullmatch(group) and type(step) is int and step >= 0
                        and row["id"] == digest(f"{source}:{step}"), "wrong identity")
                require(type(index) is int and 0 <= index < len(self._frames)
                        and (not i or index > self.indices[i-1]), "bad global index")
                require(list(box_for(*row["source_size"])) == row["box"], "wrong letterbox")
                same = bool(i and source == self.sources[i-1])
                adjacent = same and self.steps[i-1] + 1 == step
                if not same:
                    require(source not in seen and (name == "v1" or step == 0), "partial source")
                    require(name != "v2" or not i or previous["action"] == "stop", "unterminated V2")
                    seen.add(source)
                    prior.clear()
                else:
                    require(group == self.groups[i-1] and index == self.indices[i-1] + 1
                            and step > self.steps[i-1] and (name == "v1" or adjacent),
                            "broken sequence")
                    if name == "v2":
                        require(previous["action"] != "stop" and previous["source_size"] == row["source_size"],
                                "V2 source changed after stop or resize")
                require(type(row["previous_index"]) is int
                        and row["previous_index"] == (index - 1 if adjacent else -1),
                        "noncausal or cross-source frame")
                if adjacent:
                    self.prev[i], self.nxt[i-1] = i-1, i
                self.indices[i], self.steps[i] = index, step
                self.sources[i], self.groups[i] = source, group
                message = ""
                if labeled:
                    past = validate_event(row, name, prior)
                    self.history[i] = history_array([past])[0]
                    message = row["instruction"]
                    require(not same or messages[-1] == message, "changed source instruction")
                    self.action[i], self.point[i], self.xy[i] = (
                        CLASSES.index(row["action"]), row["xy_valid"], row["xy"])
                else:
                    require(math.isfinite(row["pts_s"]), "nonfinite timestamp")
                    if adjacent:
                        self.dt[i] = 1000. * (row["pts_s"] - previous["pts_s"])
                        require(math.isfinite(self.dt[i]) and self.dt[i] > 0., "invalid PTS interval")
                messages.append(message)
                # The global table was authenticated above. Read only this authorized entry.
                table.seek(65 * index)
                entry = table.read(65).decode("ascii")
                require(entry.endswith("\n") and HEX.fullmatch(entry[:-1]), "malformed RGB proof")
                self._proof.append(bytes.fromhex(entry[:-1]))
                isolation.add(name, source, group, message, entry[:-1])
                previous = row
        require(consumed.hexdigest() == self.sidecar, "manifest changed during read")
        require(file_digest(hashes) == PINS[name]["rgb"], "RGB proof changed during read")
        require(name != "v2" or previous["action"] == "stop", "missing final V2 stop")
        self.tokens = bytes_array(messages).astype(np.int16)
        self.eligible = (np.arange(n) if labeled else np.flatnonzero((self.prev >= 0) & (self.nxt >= 0)))

    def __len__(self):
        return len(self.indices)

    def _rows(self, rows):
        a = np.asarray(rows)
        if (a.ndim != 1 or not np.issubdtype(a.dtype, np.integer)
                or np.any(a < 0) or np.any(a >= len(self))):
            raise IndexError("invalid local row")
        return a

    def _pixels(self, local):
        # Advanced indexing copies authorized rows. Verify that exact copy before any transfer.
        idx = self._rows(local)
        begin = perf_counter()
        result = self._frames[self.indices[idx]]
        copied = perf_counter()
        for i, frame in zip(idx, result, strict=True):
            require(hashlib.sha256(memoryview(frame)).digest() == self._proof[i],
                    "selected RGB does not match published digest")
        self.io["frames"] += len(result)
        self.io["bytes"] += result.nbytes
        self.io["copy_s"] += copied - begin
        self.io["hash_s"] += perf_counter() - copied
        return result

    def _optional(self, local):
        mask = local >= 0
        frames = np.zeros((len(mask), *SHAPE), dtype=np.uint8)
        if mask.any():
            frames[mask] = self._pixels(local[mask])
        return frames, mask

    def observe(self, rows):
        idx = self._rows(rows)
        prior, valid = self._optional(self.prev[idx])
        return dict(rgb=self._pixels(idx), prev_rgb=prior, prev_valid=valid, dt_ms=self.dt[idx],
                    tokens=self.tokens[idx].astype(np.int64), history=self.history[idx])

    def labels(self, rows):
        idx = self._rows(rows)
        future, valid = self._optional(self.nxt[idx])
        return dict(action=self.action[idx], xy=self.xy[idx].astype(np.float32), point=self.point[idx],
                    next_rgb=future, next_valid=valid)

    def stats(self):
        return dict(rows=len(self), eligible=len(self.eligible), sources=len(set(self.sources)),
                    groups=len(set(self.groups)), adjacent=int((self.prev >= 0).sum()),
                    labeled_points=int(self.point.sum()), instruction=int((self.tokens[:, 0] > 0).sum()),
                    stops=int((self.action == CLASSES.index("stop")).sum()), sidecar=self.sidecar)


def open_split(root: Path, split: str, excluded=(), *, timing=False):
    require(split in ("train", "dev"), "unauthorized split")
    require(not timing or split == "dev", "timing requires V1 development rows")
    counts = verify_audits(root)
    claims = Isolation(excluded)
    names = ("v1",) if timing else (*SPLITS, "video")
    data = {k: Partition(root, k, split, counts[k][split], claims) for k in names}
    return data, claims.witnesses()
