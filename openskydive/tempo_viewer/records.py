"""Build the offline comparison data from the independent, sealed A/B records.

This is a curation step, separate from public playback. It requires the original
144 compressed foreground records and the full A ledger. Never run a model here.
"""
from __future__ import annotations

import argparse
import base64
import csv
import gzip
import hashlib
import io
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..revision_memory.scenario import Episode, FIRST, HORIZON
from ..tempo.scene import BRANCHES, Deck, make_scene
from ..tempo.score import request, score

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "research" / "tempo_evidence"
RESULTS = PUBLIC / "results"
PRIVATE = ROOT / "artifacts" / "tempo" / "judge"
FIXTURE = PUBLIC / "replay" / "tempo.json.gz"
HELD = ("p3/raw", "p3/agree", "learned/raw", "learned/agree")
RULES = ("p0", "p1", "p2", "p3", "p4", "rule", "table", "learned", "no_history")
TRIALS = ("proposals", "guarded", "actions", "veto")
FIELDS = ("ready", "goal", "success", "strict", "understood", "signed", "effect", "delivered",
          "target", "early", "late", "wrong", "wrong_cancel", "presigned", "extras", "possible",
          "instant", "held", "post_commit", "cancel")


def _read(path):
    return json.loads(path.read_bytes())


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _check(path, expected):
    if _digest(path) != expected:
        raise ValueError(f"Digest mismatch for {path.name}")


def _typed(entry):
    return {k: v if k in (*TRIALS, "policy", "arm", "truth", "permission", "answer") else int(v)
            for k, v in entry.items()}


def _cell(row):
    return (row["h"] - 1) * 4 + row["c"] * 2 + row["swap"]


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


class Frames:
    """Lossless RGB atlas for the exact pre-decision and post-queue states."""
    def __init__(self):
        self.values = {}

    def add(self, rgb):
        if rgb.shape != (3, 48, 80) or rgb.dtype != np.uint8:
            raise ValueError("Unexpected frame format")
        key = np.ascontiguousarray(rgb.transpose(1, 2, 0)).tobytes()
        return self.values.setdefault(key, len(self.values))

    def pack(self):
        image = Image.new("RGB", (80 * 8, 48 * ((len(self.values) + 7) // 8)))
        for raw, index in self.values.items():
            image.paste(Image.frombytes("RGB", (80, 48), raw), (80 * (index % 8), 48 * (index // 8)))
        buf = io.BytesIO()
        image.save(buf, format="PNG", compress_level=7)
        return base64.b64encode(buf.getvalue()).decode()


def _trail(p, entry, atlas, cache):
    fields = score(p, entry, entry["truth"])
    if any(entry[k] != v for k, v in fields.items()):
        raise ValueError("Saved judgment differs from replay")
    out = {k: entry[k] for k in (*TRIALS, *FIELDS, "answer")}
    env = Episode(p, FIRST, bool(entry["swap"]))
    frames = []

    def snapshot():
        key = (*env.labels(), env.location, env.held)
        if key not in cache:
            cache[key] = atlas.add(env.rgb())
        frames.append(cache[key])

    snapshot()
    for t, action in enumerate(entry["actions"]):
        if entry["receipt"] == t:
            env.revise(request(p, entry["truth"], t))
        env.advance(int(action))
        snapshot()
    # Keep effects after the inclusive deadline visible. No new command is sent.
    while env.t < HORIZON - 1 + p.lag:
        env.t += 1
        env._apply()
        snapshot()
    final = env.finish()
    if final.success != bool(entry["success"]) or final.effect_tick != (
            entry["effect"] if entry["effect"] >= 0 else None):
        raise ValueError("Settled queue diverged from score")
    out["frames"] = frames
    return out


def _case(entries, deck, *, live=None, text=None, category=None, example=None):
    anchor = entries[0]
    n = anchor["rank"]
    atlas, cache, aux = Frames(), {}, {}
    streams, variants, bank = {}, {}, {}
    for i, row in enumerate(entries):
        keys = ("rank", "band", "truth", "receipt", "lag", "exchange", "permit")
        if any(row[k] != anchor[k] for k in keys):
            raise ValueError("Compared different trials")
        j = _cell(row)
        if (row["h"], row["c"], bool(row["swap"])) != BRANCHES[j]:
            raise ValueError("Unrecognized physical branch")
        if j // 2 not in streams:
            p = make_scene(n, row["h"], row["c"], deck)
            streams[j // 2] = p
            aux[j // 2] = dict(cues=[atlas.add(p.frames[v]) for v in p.cue_indices],
                               times=[int(p.times_ms[v]) for v in p.cue_indices],
                               sides=list(p.sides))
        p = streams[j // 2]
        trail = _trail(p, row, atlas, cache)
        name = row["policy"] if live is None else row["policy"] + "/" + row["arm"]
        if name in variants.setdefault(j, {}):
            raise ValueError("Repeated branch")
        variants[j][name] = trail
        if live is None:
            continue
        recorded = live["episodes"][i]
        if any(row[k] != v for k, v in recorded.items()):
            raise ValueError("Foreground order differs from the live record")
        if i % 8 != j or HELD[i // 8] != name:
            raise ValueError("Foreground multiplexing changed")
        dirs = live["direction"][j // 2]
        activations = []
        for tick, step in enumerate(live["steps"]):
            # While pending (or after 'unsure'), the original motor still
            # proposes a command. Only the actual send is overridden.
            slot = row["goal"] if 0 <= row["ready"] <= tick and row["goal"] >= 0 else FIRST
            head = int(np.argmax(dirs[slot])) if slot < 2 else slot
            scores = step["scores"][i][head]
            if int(np.argmax(scores)) != int(row["proposals"][tick]):
                raise ValueError("Displayed motor head does not explain its action")
            values = step["estimates"][i // 16]
            estimate = None if values is None else values[i % 16]
            # Deduplicate exact numeric vectors without altering their precision.
            detail = (head, tuple(scores), tuple(step["sensors"][i]),
                      tuple(tuple(v) for v in estimate) if estimate is not None else None)
            activations.append(bank.setdefault(detail, len(bank)))
        trail["vectors"] = activations

    if live is not None and (sorted(variants) != list(range(8))
                             or any(set(x) != set(HELD) for x in variants.values())):
        raise ValueError("Missing foreground comparison")
    if live is None and (len(variants) != 1 or set(variants[j]) != set(RULES)):
        raise ValueError("Missing movement policy")
    result = dict(rank=n, truth=anchor["truth"], lag=p.lag, gate=p.gate_tick, shift=p.swap_tick,
                  receipt=anchor["receipt"], band=anchor["band"], branches=variants,
                  atlas=atlas.pack(), history=aux)
    if live is None:
        result.update(example=example, delay=anchor["delay"])
    else:
        result.update(
            text=text, category=category, vectors=list(bank),
            stage_ns=[np.diff([live["edges_ns"][t], *v["stamps"]]).tolist()
                      for t, v in enumerate(live["steps"])],
            **{k:live[k] for k in ("answer", "adopted", "delay", "probe", "decisions", "ready_ns",
                                   "probe_start_ns", "probe_done_ns", "decide_start_ns", "edges_ns",
                                   "start_ns", "elapsed_ns", "direction", "stamps", "onsets", "seen",
                                   "history_ns", "write_ns")},
        )
    return result


def _foreground(directory, deck):
    inventory = _read(RESULTS / "inventory.json")
    items, labels = [_read(RESULTS / f"{name}.json") for name in ("items", "labels")]
    cases = []
    with gzip.open(RESULTS / "foreground.csv.gz", "rt", encoding="utf8", newline="") as f:
        table = csv.DictReader(f)
        for n, (info, truth) in enumerate(zip(items, labels, strict=True)):
            filename = f"live/{n:03}.json.gz"
            path = directory / filename
            _check(path, inventory[filename])
            live = json.loads(gzip.decompress(path.read_bytes()))
            if (live["rank"] != n or live["id"] != info["id"] or live["id"] != truth["id"]
                    or (live["receipt"], live["band"]) != (info["receipt"], info["band"])):
                raise ValueError("Mismatched labels or schedule")
            group = [_typed(next(table)) for _ in range(32)]
            if group[0]["rank"] != n or group[0]["truth"] != truth["truth"]:
                raise ValueError("Mismatched foreground score")
            cases.append(_case(group, deck, live=live, text=info["text"], category=truth["kind"]))
        if next(table, None) is not None or len(cases) != 144:
            raise ValueError("Expected 144 complete foreground groups")
    return cases


def _matches(methods):
    row, other = methods["learned"], methods["p3"]
    if row["receipt"] == -1:
        if row["success"] and other["success"] and row["effect"] < other["effect"]:
            yield "faster", "p3"
        if row["success"] and other["success"] and row["effect"] > other["effect"]:
            yield "slower", "p3"
        return
    if row["presigned"] and not row["success"] and other["success"]:
        yield "committed", "p3"
    if row["delay_limited"] and not row["success"] and not other["success"]:
        yield "deadline", "p3"
    for name in ("p3", "table", "no_history"):
        if row["success"] and not methods[name]["success"]:
            yield "gain-" + name, name
        if not row["success"] and methods[name]["success"] and not row["presigned"]:
            yield "loss-" + name, name


def _pick_a(path, deck):
    meta = _read(path.parent / "sealed.json")["files"]["A"]
    _check(path, meta["sha256"])
    chosen, used = {}, set()
    with gzip.open(path, "rt", encoding="utf8", newline="") as f:
        rows = csv.DictReader(f)
        count = 0
        for n, group in itertools.groupby(rows, key=lambda x: x["rank"]):
            cases = {}
            for row in group:
                count += 1
                key = tuple(int(row[k]) for k in ("receipt", "delay", "band", "h", "c", "swap"))
                pool = cases.setdefault(key, {})
                if row["policy"] in pool:
                    raise ValueError("Duplicated A policy")
                pool[row["policy"]] = _typed(row)
            if len(cases) != 312 or any(set(pool) != set(RULES) for pool in cases.values()):
                raise ValueError("Incomplete A scene")
            for key in sorted(cases):
                for topic, baseline in _matches(cases[key]):
                    if topic not in chosen and (n,key) not in used:
                        chosen[topic] = _case([cases[key][r] for r in RULES], deck,
                                              example=[topic, baseline])
                        used.add((n, key))
        if count != meta["n"] or count != 404352:
            raise ValueError("Expected all main A trajectories")
    return list(chosen.values()), meta["sha256"]


def export(directory, a_csv, destination):
    manifest = _read(RESULTS / "manifest.json")
    for name in ("inventory.json", "foreground.csv.gz", "items.json", "labels.json", "scene.json"):
        _check(RESULTS / name, manifest["files"][name])
    deck = Deck("formal", _read(RESULTS / "scene.json")["nonce"])
    b = _foreground(directory, deck)
    a, ledger = _pick_a(a_csv, deck)
    packet = dict(schema="tempo-viewer-v1", B=b, A=a, evidence=dict(
        a_sha256=ledger, b_sha256=manifest["files"]["foreground.csv.gz"],
        inventory_sha256=manifest["files"]["inventory.json"]))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as f:
        f.write(gzip.compress(_json(packet), compresslevel=9, mtime=0))
    print(json.dumps(dict(B=len(b), A=len(a), size=destination.stat().st_size, sha256=_digest(destination))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, default=PRIVATE / "sealed01")
    parser.add_argument("--a-csv", type=Path, default=PRIVATE / "recovery01/accepted01/replay/A.csv.gz")
    parser.add_argument("--out", type=Path, default=FIXTURE)
    args = parser.parse_args()
    export(args.live, args.a_csv, args.out)
