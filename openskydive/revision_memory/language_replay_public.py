"""Compact L3 measured fields. All synthetic pixels are reconstructed from the signed tape."""
from __future__ import annotations

from copy import deepcopy
import gzip
import json

from .language_replay import (
    BASE, INPUTS, SCORES, TRACE_SHA, ROLES, CONDITIONS, Atlas, digest, index_scores,
    make_prefix, read, shortcuts, summarize, supervision, visual_replay,
)

PUBLIC = BASE/"research/revision_evidence/language_replay/public.json.gz"
PUBLIC_SHA = "27f9df94f52660ea2c3c4cfb4dce3501120c451f79f94ae5b17a7828eede839e"


def compact(data):
    if data["trace"] != TRACE_SHA:
        raise ValueError("Wrong L3 measurement")
    reduced = deepcopy(data)
    # Leave placeholders in insertion order to ensure a bytewise-identical rebuilt page.
    reduced["images"] = []
    for item in reduced["items"]:
        item["text"] = None
        assert len(item["raw"]) == 1 and item["raw"] in "ABCDEF"
        assert max(map(abs, (*item["slow"], item["fast"], item["ruleNs"]))) < 5_000_000_000
        for branch in item["branches"]:
            assert max(abs(n) for row in branch["times"] for n in row) < 5_000_000_000
            branch["cache"] = []
            for lane in branch["lanes"].values():
                lane["frames"] = []
    raw = json.dumps(reduced, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    assert all(key not in raw for key in (b"prompt-", b"data:image", b":/", b"\\", b"iVBORw0KGgo"))
    return gzip.compress(raw, compresslevel=9, mtime=0)


def restore(data, inputs=INPUTS, scores=SCORES):
    """Recheck outcomes and per-branch timing against the independent compact score data."""
    assert not data["images"] and data["trace"] == TRACE_SHA and data["version"] == 1
    calls, branches = index_scores(scores)
    words = {r["id"]: r["text"] for name in ("inputs", "unclear")
             for r in read(inputs/(name+".json"))["items"]}
    atlas = Atlas()
    for i, (item, call, (key, truth, style)) in enumerate(
            zip(data["items"], calls, supervision(inputs), strict=True)):
        assert item["rank"] == i == int(call["rank"]) and item["text"] is None
        assert item["truth"] == truth and item["style"] == style and item["pred"] == call["pred"]
        assert item["raw"] in "ABCDEF" and len(item["raw"]) == 1
        assert abs(item["slow"][2]/1e6-float(call["latency_ms"])) < .0001
        item["text"] = words[key]
        environments = {h: make_prefix(60000+i, h, split="dev") for h in (1, 2)}
        for b, (r, h, swap) in zip(item["branches"], CONDITIONS, strict=True):
            assert (b["receipt"], b["order"], b["swap"]) == (r, h, swap)
            prefix = environments[h]
            assert b["lag"] == prefix.lag and b["gate"] == prefix.gate_tick and b["flip"] == prefix.swap_tick
            assert not b["cache"]
            for role in ROLES:
                lane = b["lanes"][role]
                assert not lane["frames"]
                expected = branches[i, role, r, h, swap]
                assert int(expected["available"]) == b["apply"]
                assert lane["state"]["premoves"] == int(expected["premoves"])
                assert lane["state"]["away"] == int(expected["away"])
                assert lane["state"]["extras"] == int(expected["stop_extras"])
                for index in lane["motors"]:
                    assert 0 <= index < len(data["states"]) and len(data["states"][index]) == 20
                ep = dict(swap=swap, receipt_tick=r, actions=lane["actions"])
                outcome, lane["frames"] = visual_replay(prefix, ep, truth, atlas)
                state = lane["state"]
                assert state["ok"] == (None if truth is None else outcome.success)
                assert int(expected["ok"]) == (-1 if truth is None else int(outcome.success))
                assert state["target"] == (None if truth is None else outcome.target)
                assert state["signed"] == outcome.signed_tick and state["effect"] == outcome.effect_tick
                for name in ("delivered", "held", "cancelled", "late"):
                    assert state[name] == getattr(outcome, name)
                for t in range(r, b["apply"]):
                    assert lane["actions"][t] in (0, 1, 2)
                    if role == "wait":
                        assert lane["actions"][t] == 0
            stored = [list(prefix.times_ms).index(stamp) for stamp in b["stamps"]]
            assert len(stored) == 2 and stored[0] < stored[1]
            b["cache"] = [atlas.frame(prefix.frames[n]) for n in stored]
    data["images"] = atlas.images
    assert data["shortcuts"] == shortcuts(data["items"])
    assert data["totals"] == summarize(data["items"], scores)
    return data


def load_public():
    if not __debug__ or digest(PUBLIC) != PUBLIC_SHA:
        raise ValueError("L3 compact record SHA-256 mismatch")
    return restore(json.loads(gzip.decompress(PUBLIC.read_bytes())))


def export(data, raw_page):
    from .language_replay import page
    bundle = compact(data)
    if len(bundle) > 1_500_000:
        raise ValueError(f"Measured summary exceeds release budget at {len(bundle)} bytes")
    checked = restore(json.loads(gzip.decompress(bundle)))
    assert checked == data and page(checked).encode("utf-8") == raw_page
    PUBLIC.parent.mkdir(exist_ok=True, parents=True)
    with PUBLIC.open("xb") as f:
        f.write(bundle)
    print("Compact summary", len(bundle), digest(PUBLIC))
