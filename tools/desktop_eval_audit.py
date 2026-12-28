"""Independent post-freeze audit. Never parse or execute a corpus action/program.

Reads the processed bundles and sanitized chunk metadata only after authorization.
The immutable split is not modified. All outputs remain under ROOT/eval.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from tools.desktop_eval_data import (
    COMMITMENT, HEX, SOURCE, action_reference, rows, valid_pairs, video_reference, visible,
)
from tools.desktop_eval_protocol import (
    BUNDLES, CLASSES, COORDINATE, SHAPE, SPLITS, check, read, registered, sha, write,
)

COMMON = {"id", "group", "split", "step", "box", "source_size", "previous_index"}
EVENT = {"action", "xy", "xy_valid"}
AGENT_FIELDS = COMMON | EVENT | {"trajectory", "apps", "os", "instruction",
                                 "instruction_valid", "history"}
VIDEO_FIELDS = COMMON | {"video", "app", "pts_s", "sample_s"}


def compact(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).digest()


def check_registration(root):
    path = root / "eval/desktop-v1.json"
    check(sha(path) == COMMITMENT and read(path) == registered(root), "registration changed")


def frame_store(root, name):
    data = np.load(root / "processed" / name / "frames.npy", mmap_mode="r", allow_pickle=False)
    check(data.dtype == np.uint8 and data.flags.c_contiguous and data.shape[1:] == SHAPE,
          "unexpected frame layout")
    return data


def check_frames(root, name, frames, *indices):
    """Bind the exact images consumed in each later pass to the audited snapshot."""
    ledger = root / "processed" / name / "frame-hashes.txt"
    check(sha(ledger) == registered(root)["files"][name]["frame-hashes.txt"], "image ledger")
    hashes = ledger.read_text("ascii").splitlines()
    check(len(hashes) == len(frames), "image ledger length")
    for i in np.unique(np.concatenate(indices)):
        if i >= 0:
            check(hashlib.sha256(memoryview(frames[i])).hexdigest() == hashes[i],
                  "observed image changed after audit")


def packed_event(event, box):
    action = event["action"]
    check(set(event) == EVENT and (action in CLASSES or action == "unknown"), "event schema")
    check(event["xy_valid"] is (action in COORDINATE), "event coordinate mask")
    x, y = event["xy"]
    if not event["xy_valid"]:
        check(x == y == 0, "unmasked point")
        return action, 0., 0.
    left, top, width, height = box
    x, y = (x * SHAPE[1] - left) / width, (y * SHAPE[0] - top) / height
    check(-1e-8 <= x <= 1.00000001 and -1e-8 <= y <= 1.00000001, "point outside content")
    return action, x, y


def check_prefix(batch):
    """Verify overlap even when the same event was mapped to a different display box."""
    events = {}
    seen_current = set()
    counts = Counter()
    source = None
    for r in batch:
        if r["trajectory"] != source:
            events, seen_current, source = {}, set(), r["trajectory"]
        h, step = r["history"], r["step"]
        check(len(h) == min(8, step), "missing prefix entries")
        for k, item in zip(range(step - len(h), step + 1),
                           [*h, {name: r[name] for name in EVENT}], strict=True):
            event = packed_event(item, r["box"])
            if k == step:
                check(k not in events and event[0] in CLASSES, "ambiguous supervised step")
                seen_current.add(k)
            elif k in seen_current:
                counts["history_label_overlap"] += 1
            else:
                counts["history_without_retained_image"] += 1
            prior = events.setdefault(k, event)
            check(prior[0] == event[0] and abs(prior[1] - event[1]) <= 1e-7
                  and abs(prior[2] - event[2]) <= 1e-7, "inconsistent prior action")
        counts["current"] += 1
    return dict(counts)


class Isolation:
    """Use independent candidate bands to audit only cross-partition image pairs."""

    def __init__(self):
        self.exact = {}
        self.signatures = []
        self.bands = {s: defaultdict(list) for s in SPLITS}
        self.counts = Counter()

    def inspect(self, frame, row, expected, d_hash):
        import cv2

        signature = hashlib.sha256(memoryview(frame)).hexdigest()
        check(signature == expected, "frame hash")
        identity = (row["split"], row["group"])
        check(self.exact.setdefault(signature, identity) == identity, "exact duplicate leakage")
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        tiny = cv2.resize(gray, (48, 28), interpolation=cv2.INTER_AREA)
        low = cv2.resize(tiny, (17, 8), interpolation=cv2.INTER_AREA)
        bits = int(np.packbits(low[:, :-1] < low[:, 1:]).tobytes().hex(), 16)
        check(f"{bits:032x}" == d_hash, "dHash mismatch")
        self.counts["frames"] += 1
        self.index(row["split"], bits, tiny)

    def index(self, split, bits, tiny):
        # Any distance <=3 agrees in at least one of four non-overlapping 32-bit bands.
        keys = [(j, (bits >> (32 * j)) & 0xffffffff) for j in range(4)]
        candidates = set()
        for other in SPLITS:
            if split != other:
                for key in keys:
                    candidates.update(self.bands[other].get(key, ()))
        brightness = int(tiny.sum())
        limit = 3 * tiny.size // 4
        self.counts["candidate_pairs"] += len(candidates)
        for j in candidates:
            code, intensity, image = self.signatures[j]
            if (bits ^ code).bit_count() > 3 or abs(brightness - intensity) > limit:
                continue
            delta = np.abs(np.subtract(tiny, image, dtype=np.int16))
            self.counts["pixel_checks"] += 1
            check(delta.max() > 24 or delta.sum() > limit, "near-duplicate leakage")
        slot = len(self.signatures)
        for key in keys:
            self.bands[split][key].append(slot)
        self.signatures.append((bits, brightness, tiny))


def provenance(root):
    # Chunks precede split assignment, retaining both sanitized and original task hashes.
    table = {}
    for r in rows(root / "processed/agentnet/chunks/rows.jsonl"):
        task, original = r.pop("_task"), r.pop("_original_task")
        check(HEX.fullmatch(task) and HEX.fullmatch(original), "task identifiers")
        proof = compact(r), task, original
        check(table.setdefault(r["id"], proof) == proof, "ambiguous sanitized source")
    return table


def validate(row, name):
    agent = name == "agentnet"
    check(set(row) == (AGENT_FIELDS if agent else VIDEO_FIELDS), "unexpected metadata")
    key = row[SOURCE[name]]
    check(HEX.fullmatch(key) and HEX.fullmatch(row["group"]), "source id")
    step = row["step"]
    check(isinstance(step, int) and step >= 0 and row["split"] in SPLITS, "split/step")
    check(row["id"] == hashlib.sha256(f"{key}:{step}".encode()).hexdigest(), "example id")
    w, h = row["source_size"]
    s = min(SHAPE[1]/w, SHAPE[0]/h)
    tw, th = round(w*s), round(h*s)
    check(row["box"] == [(SHAPE[1]-tw)//2, (SHAPE[0]-th)//2, tw, th], "geometry")
    if agent:
        check(row["os"] in ("Windows", "Darwin"), "unexpected OS")
        check(isinstance(row["instruction"], str) and len(row["instruction"]) <= 512
              and bool(row["instruction"]) is row["instruction_valid"], "instruction")
    else:
        check(row["app"] in ("excel", "blender", "vscode"), "video application")
        offset = (0., .1, .25, .5, *range(1, 10))
        check(math.isfinite(row["pts_s"]) and
              row["sample_s"] == 10*(step//len(offset)) + offset[step % len(offset)],
              "video timetable")


def inspect(root, name, visuals, memberships, provenance_by_id, expected):
    folder = root / "processed" / name
    parts = {s: list(rows(folder / (s + ".jsonl"))) for s in SPLITS}
    index = {s: iter(part) for s, part in parts.items()}
    for file, checksum in expected.items():
        if file != "frames.npy":
            check(sha(folder / file) == checksum, "manifest checksum")
    dh = root / "data-reports" / f"{name}-dhash128.txt"
    proof = read(root / "data-reports/components.json")["dhash128_sha256"][name]
    check(sha(dh) == proof, "visual descriptor ledger")
    frames = frame_store(root, name)
    ids = set()
    with (folder / "frames.npy").open("rb") as f:
        bundle = hashlib.sha256(f.read(frames.offset))
    sequence = rows(folder / "rows.jsonl")
    with (folder / "frame-hashes.txt").open(encoding="ascii") as fingerprints, \
            dh.open(encoding="ascii") as descriptors:
        for i, (row, image, f, bits) in enumerate(zip(
                sequence, frames, fingerprints, descriptors, strict=True)):
            validate(row, name)
            split, group, uid = row["split"], row["group"], row["id"]
            check(uid not in ids, "duplicate observed step")
            ids.add(uid)
            check(next(index[split]) == dict(index=i, **row), "split maps to other metadata")
            keys = [("source", row[SOURCE[name]]), ("group", group)]
            if name == "agentnet":
                h, task, original = provenance_by_id[uid]
                clean = {k: v for k, v in row.items() if k not in ("previous_index", "split", "group")}
                check(compact(clean) == h, "changed action/history/context after extraction")
                keys.extend([("task", task), ("original_task", original)])
            for key in keys:
                check(memberships.setdefault(key, (split, group)) == (split, group),
                      "source, component or task split leakage")
            bundle.update(memoryview(image))
            visuals.inspect(image, row, f.strip(), bits.strip())
    check(bundle.hexdigest() == expected["frames.npy"], "full frame matrix digest")
    check(all(next(it, None) is None for it in index.values()), "extra rows in split ledger")
    past = {}
    for split, part in parts.items():
        valid_pairs(part, name)
        if name == "agentnet":
            past[split] = check_prefix(part)
    return parts, dict(rows=len(ids), overlaps=past, d_hash_sha=proof)


def drift(train, test):
    keys = set(train) | set(test)
    return .5 * sum(abs(train[k] / train.total() - test[k] / test.total()) for k in keys)


def shift(partitions, biggest, name):
    """TV diagnostics, descriptive only. No labels or groups are reassigned."""
    train = partitions["train"]
    large = [r for r in train if r["group"] == biggest]
    rest = [r for r in train if r["group"] != biggest]
    check(len(rest) > 0, "only one training component")
    key = SOURCE[name]
    out = dict(large_rows=len(large), large_sources=len({r[key] for r in large}),
               fraction_of_train=len(large) / len(train))
    fields = ("os", "action", "apps") if name == "agentnet" else ("app", "app_by_video")
    for field in fields:
        def tally(batch):
            if field == "app_by_video":
                return Counter({r[key]: r["app"] for r in batch}.values())
            if field == "apps":
                return Counter(a for r in batch for a in r["apps"])
            return Counter(r[field] for r in batch)

        a, b, c = tally(train), tally(partitions["test"]), tally(rest)
        out[field] = dict(large=tally(large), train=a, test=b, train_without_largest=c,
                          tv=drift(a, b), tv_without_largest=drift(c, b))
    return out


def prefix_collision(parts):
    def token(r):
        return hashlib.sha256(visible(r["instruction"])).digest()

    trained = {token(r) for r in parts["train"] if r["instruction_valid"]}
    return np.array([r["instruction_valid"] and token(r) in trained for r in parts["test"]])


def prepare(root, run):
    import cv2

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    check_registration(root)
    manifest = registered(root)
    audit = dict(registration=COMMITMENT, corpus=manifest["data"])
    image_index, membership = Isolation(), {}
    chunks = provenance(root)
    data = {}
    for name in BUNDLES:
        data[name], audit[name] = inspect(
            root, name, image_index, membership, chunks, manifest["files"][name])
        print("verified", name, audit[name]["rows"], flush=True)
    audit["visual"] = dict(image_index.counts)
    audit["membership"] = dict(Counter(k[0] for k in membership))
    del image_index, membership, chunks
    counts = Counter(r["group"] for kind in data.values() for part in kind.values() for r in part)
    big, total = counts.most_common(1)[0]
    check(total == manifest["largest_component"] == 18684, "largest component")
    audit["largest"] = {name: shift(parts, big, name) for name, parts in data.items()}
    check(sum(x["large_rows"] for x in audit["largest"].values()) == total,
          "largest component not intact in train")
    agent, video = data["agentnet"], data["video"]
    a = action_reference(agent["test"], agent["train"], big)
    a["prefix_collision"] = prefix_collision(agent)
    audit["prompt_prefix_overlap"] = int(a["prefix_collision"].sum())
    v = video_reference(video["test"], frame_store(root, "video"), video["train"], big)
    check(len(np.unique(v["group"])) == 14, "unexpected video test cluster count")
    for name, obj in (("agentnet", a), ("video", v)):
        path = run / f"{name}-reference.npz"
        with path.open("xb") as f:
            np.savez_compressed(f, **obj)
        audit[name].update(reference=sha(path), evaluated=len(obj["index"]),
                           groups=len(np.unique(obj["group"])), sources=len(np.unique(obj["source"])))
    audit["seal"] = sha(run / "seal.json")
    write(run / "audit.json", audit)
    print("audit", sha(run / "audit.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--name", default="desktop-v1")
    args = p.parse_args()
    check(args.name.replace("-", "_").isidentifier(), "run name")
    run = args.root / "eval" / args.name
    check(read(run / "seal.json")["registration"] == COMMITMENT, "seal required")
    prepare(args.root, run)


if __name__ == "__main__":
    main()
