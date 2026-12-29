"""Build the offline L3 reader from measured fixed traces, without importing any policy or GPU."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import struct
import zlib

import numpy as np

from .scenario import Episode, HORIZON, TICK_MS, make_prefix
from .score_language_fast import INTENTS, check_timing, physical, supervision, unpack


BASE = Path(__file__).resolve().parents[2]
SCORES = BASE/"research/revision_evidence/language_fast"
INPUTS = BASE/"research/revision_evidence/language_fast_inputs"
TRACE = BASE/"artifacts/language/fast_formal01/traces.jsonl"
DEFAULT = BASE/"artifacts/demo/language.html"
TRACE_SHA = "300dd591c756efcb987578a0ffb61be5d678ca16e85950dc28c5e34a50f7ec53"
ROLES = ("wait", "learned", "rule")
CONDITIONS = tuple((r, h, swap) for r in (4, 2) for h in (1, 2) for swap in (False, True))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def png(image):
    """Lossless 80x48 RGB for direct offline image rendering."""
    if image.shape != (3, 48, 80) or image.dtype != np.uint8:
        raise ValueError("Unexpected source raster")

    def segment(name, content):
        length = struct.pack(">I", len(content))
        checksum = struct.pack(">I", zlib.crc32(name+content))
        return length+name+content+checksum

    header = segment(b"IHDR", struct.pack(">IIBBBBB", 80, 48, 8, 2, 0, 0, 0))
    raw = b"".join(b"\0"+r.tobytes() for r in image.transpose(1, 2, 0))
    data = b"\x89PNG\r\n\x1a\n"+header+segment(b"IDAT", zlib.compress(raw))+segment(b"IEND", b"")
    return base64.b64encode(data).decode("ascii")


class Atlas:
    def __init__(self):
        self.images = []
        self.states = []
        self.image_id = {}
        self.state_id = {}

    def frame(self, frame):
        key = hashlib.sha256(frame.tobytes()).digest()
        if key not in self.image_id:
            self.image_id[key] = len(self.images)
            self.images.append(png(frame))
        return self.image_id[key]

    def motor(self, logits):
        values = np.asarray(logits, dtype=np.float64)
        assert values.shape == (4, 5) and np.isfinite(values).all()
        key = tuple(round(float(v), 4) for v in values.flat)
        if key not in self.state_id:
            self.state_id[key] = len(self.states)
            self.states.append(list(key))
        return self.state_id[key]


def visual_replay(prefix, ep, truth, atlas):
    """Only signed commands advance the reconstructed scene. Truth changes the judge alone."""
    env = Episode(prefix, 0, ep["swap"])
    receipt = ep["receipt_tick"]
    actions = ep["actions"]
    assert len(actions) == HORIZON and all(type(a) is int and 0 <= a <= 4 for a in actions)
    frames = []
    for i, action in enumerate(actions):
        if i == receipt and truth is not None:
            env.revise(INTENTS[truth])
        frames.append(atlas.frame(env.rgb()))
        env.advance(action)
    result = env.finish()
    assert len(env.effects) == HORIZON
    for i, (signed, at, action, _, _, _) in enumerate(env.effects):
        assert signed == i and at == i+prefix.lag and action == actions[i]
    # Render the post-deadline tail using the simulator's executed effect log, never proposals.
    tail = Episode(prefix, 0, ep["swap"])
    for t in range(HORIZON, HORIZON+prefix.lag):
        _, at, _, tail.offset, tail.held, tail.location = env.effects[t-prefix.lag]
        assert at == t
        tail.t = t
        frames.append(atlas.frame(tail.rgb()))
    assert np.array_equal(env.rgb(), tail.rgb())
    assert result.final_offset == env.offset and result.delivered == env.location
    assert result.cancelled == env.cancelled and result.held == env.held
    return result, frames


def index_scores(folder):
    verified = read(folder/"verified.json")
    assert verified["trace_sha"] == TRACE_SHA
    for name, expected in verified["files"].items():
        assert digest(folder/name) == expected
    branches = {}
    for r in unpack(folder/"branches.csv.gz"):
        if r["role"] not in ROLES:
            continue
        key = (int(r["rank"]), r["role"], int(r["receipt"]), int(r["history"]), bool(int(r["swap"])))
        assert key not in branches
        branches[key] = r
    assert len(branches) == 96*len(CONDITIONS)*len(ROLES)
    return unpack(folder/"calls.csv"), branches


def lane(row, prefix, ep, truth, expected, atlas):
    role = ep["role"]
    side = row["fast_roles"][role]
    assert int(expected["side"]) == side
    check_timing(row, ep, side, row["fast_ready_ns"][role])
    counts = physical(row["seed"], ep, truth)
    assert all(value == int(expected[key]) for key, value in counts.items())
    terminal, frames = visual_replay(prefix, ep, truth, atlas)
    if truth is not None:
        assert terminal.success == bool(counts["ok"])
        assert terminal.wrong == bool(counts["wrong"])
    assert terminal.held == bool(counts["held"])
    assert terminal.cancelled == bool(counts["cancelled"])
    assert terminal.late == bool(counts["late"])
    state = dict(ok=None if truth is None else terminal.success, held=terminal.held,
                 cancelled=terminal.cancelled, delivered=terminal.delivered, late=terminal.late,
                 effect=terminal.effect_tick, signed=terminal.signed_tick, target=terminal.target,
                 premoves=counts["premoves"], away=counts["away"], extras=counts["stop_extras"])
    if truth is None:
        state["target"] = None
    return dict(frames=frames, actions=ep["actions"], proposals=ep["proposals"], guard=ep["guarded"],
                motors=[atlas.motor(v) for v in ep["scores"]], state=state)


def event(row, call, branches, truth, text, atlas):
    assert row["mode"] == "preview" and row["seed"] == 60000+row["rank"]
    assert int(call["rank"]) == row["rank"] and row["prediction"] == call["pred"]
    assert (truth or "unscored") == call["truth"]
    assert row["prediction"] == tuple(INTENTS)[int(np.argmax(row["logits"]))]
    assert len(row["logits"]) == len(row["fast_scores"]["learned"]) == 6
    assert row["latency_ms"] == row["host_ready_ns"]/1e6
    assert abs(float(call["latency_ms"])-row["latency_ms"]) < .0001
    groups = {(e["receipt_tick"], e["history"], e["swap"], e["role"]): e
              for e in row["episodes"] if e["role"] in ROLES}
    assert len(groups) == len(ROLES)*len(CONDITIONS)
    samples = {i: make_prefix(row["seed"], i, split="dev") for i in (1, 2)}
    conditions = []
    for r, h, swap in CONDITIONS:
        prefix = samples[h]
        first = groups[r, h, swap, "wait"]
        assert first["available_tick"] is not None
        vals = {}
        for role in ROLES:
            ep = groups[r, h, swap, role]
            for name in ("cache_ms", "initial_read", "start_ns", "sent_ns", "advanced_ns",
                         "available_tick", "pending"):
                assert ep[name] == first[name]
            assert ep["actions"][:r] == first["actions"][:r]
            expected = branches[row["rank"], role, r, h, swap]
            vals[role] = lane(row, prefix, ep, truth, expected, atlas)
            assert vals[role]["frames"][:r+1] == vals["wait"]["frames"][:r+1]
        stored = [list(prefix.times_ms).index(stamp) for stamp in first["cache_ms"]]
        assert len(stored) == 2 and stored[0] < stored[1]
        anchors = [atlas.frame(prefix.frames[i]) for i in stored]
        times = [[row["decision_ns"][t+4-r], first["start_ns"][t], first["sent_ns"][t],
                  first["advanced_ns"][t]] for t in range(HORIZON)]
        conditions.append(dict(receipt=r, order=h, swap=swap, lag=prefix.lag, gate=prefix.gate_tick,
                               flip=prefix.swap_tick, apply=first["available_tick"], times=times,
                               cache=anchors, stamps=first["cache_ms"], read=first["initial_read"],
                               lanes=vals))
    return dict(rank=row["rank"], text=text, style=call["style"], truth=truth,
                pred=row["prediction"], raw=row["raw_token"], token=row["raw_token_id"],
                logits=row["logits"], length=row["input_tokens"],
                slow=[row[k] for k in ("worker_start_ns", "worker_done_ns", "host_ready_ns")],
                scores=row["fast_scores"]["learned"], choice=row["fast_roles"]["learned"],
                rule=row["fast_roles"]["rule"], fast=row["fast_ready_ns"]["learned"],
                ruleNs=row["fast_ready_ns"]["rule"], branches=conditions)

def shortcuts(items):
    """First measured rank, then t4, order 1 before 2, and unchanged before swapped."""
    selected = {}
    for item in items:
        i, branches = item["rank"], item["branches"]
        if item["style"] == "twice":
            selected.setdefault("twice", [i, 0])
        if item["truth"] is None:
            if item["pred"] != "unsure":
                selected.setdefault("unclear", [i, 0])
            continue
        for key, a, b in (("rescue", "learned", "wait"), ("loss", "wait", "learned")):
            if all(c["lanes"][a]["state"]["ok"] for c in branches[:4]):
                for j, branch in enumerate(branches[:4]):
                    if not branch["lanes"][b]["state"]["ok"]:
                        selected.setdefault(key, [i, j])
                        break
    assert len(selected) == 4
    return selected


def summarize(items, folder):
    known = [item for item in items if item["truth"] is not None]
    assert len(items) == 96 and len(known) == 80
    output = {}
    grades = {r["role"]: r for r in unpack(folder/"rates.csv") if r["group"] == "all"}
    for name in ROLES:
        by_item = [sum(c["lanes"][name]["state"]["ok"] for c in row["branches"]) for row in known]
        assert sum(by_item) == int(grades[name]["passed"])
        assert by_item.count(8) == int(grades[name]["pass_all"])
        output[name] = [by_item.count(8), sum(by_item)]
    return output


def build(trace=TRACE, scores=SCORES, inputs=INPUTS):
    if not __debug__ or digest(trace) != TRACE_SHA:
        raise ValueError("Use only the independently verified L3 measurement")
    atlas = Atlas()
    calls, branches = index_scores(scores)
    prompts = supervision(inputs)
    words = {r["id"]: r["text"] for name in ("inputs", "unclear")
             for r in read(inputs/(name+".json"))["items"]}
    assert len(words) == 96
    items = []
    with trace.open("r", encoding="utf-8") as f:
        for rank, (raw, call, (key, truth, style)) in enumerate(zip(f, calls, prompts, strict=True)):
            row = json.loads(raw)
            assert row["id"] == key and row["rank"] == rank and call["style"] == style
            items.append(event(row, call, branches, truth, words[key], atlas))
    return dict(version=1, trace=TRACE_SHA, tick=TICK_MS, steps=HORIZON,
                items=items, images=atlas.images, states=atlas.states,
                totals=summarize(items, scores), shortcuts=shortcuts(items))


def page(data):
    from .language_replay_view import HTML
    payload = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    assert HTML.count("__L3_DATA__") == 1
    return HTML.replace("__L3_DATA__", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--trace", type=Path)
    source.add_argument("--public", action="store_true", help="Rebuild solely from portable records")
    parser.add_argument("--export-public", action="store_true",
                        help="Export only public fields and verify against original trace")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--verify-only", action="store_true")
    opts = parser.parse_args()
    if opts.public and opts.export_public:
        parser.error("Public export requires the original verified measurement")
    if opts.public:
        from .language_replay_public import load_public
        data = load_public()
    else:
        data = build(trace=opts.trace or TRACE)
    print("Recorded comparisons verified", data["totals"], data["shortcuts"], flush=True)
    html = page(data).encode("utf-8")
    if opts.export_public:
        from .language_replay_public import export
        export(data, html)
    if opts.verify_only:
        if opts.output.read_bytes() != html:
            raise ValueError("The generated report does not match the checked measurement")
    else:
        opts.output.parent.mkdir(parents=True, exist_ok=True)
        with opts.output.open("xb") as out:
            out.write(html)
    print("File bytes", len(html), "SHA-256", hashlib.sha256(html).hexdigest())


if __name__ == "__main__":
    main()
