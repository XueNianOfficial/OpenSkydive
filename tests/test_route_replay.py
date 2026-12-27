"""Exercise only invented frames and logits. Never open a historical archive."""

import json
import re
from copy import deepcopy
from decimal import Decimal
from hashlib import sha256

import pytest

from openskydive.routing import archive, replay

MS = 1_000_000


def rendered():
    raw = {"captures": [], "readings": []}
    s = {"frames": []}
    for seq, stamp, rgb in ((1, 0, "a" * 64), (2, 5, "b" * 64)):
        raw["captures"].append(
            {"seq": seq, "rgb": rgb, "start": stamp, "end": stamp + 2}
        )
        start = {
            "seq": seq,
            "entry_seq": seq,
            "entry": stamp + 3,
            "source": 1,
        }
        if seq == 1:
            start.update(scores=[Decimal("0.25")] * 29, cells=list(range(29)))
        raw["readings"].append(start)
        s["frames"].append(
            {
                "seq": seq,
                "start": stamp * MS,
                "T": {"at": (stamp + 2) * MS},
                "E": {"at": (stamp + 3) * MS},
                "entry": seq,
                "observation": {"source": 1},
                "flags": ["forward" if seq == 1 else "cache"],
            }
        )
    old = {
        "frames": [
            {
                "seq": c["seq"],
                "rgb": c["rgb"],
                "start": c["start"] * MS,
                "end": c["end"] * MS,
                "observation": {"source": 1},
            }
            for c in raw["captures"]
        ]
    }
    return s, raw, old


def test_vector_is_indexed_only_by_the_real_image():
    s, raw, old = rendered()
    bank = {}
    hashes = replay.reader_data(s, raw, old, bank)
    assert hashes == ["a" * 64, "b" * 64]
    assert list(bank) == [hashes[0]]
    assert bank[hashes[0]]["cells"] == list(range(29))
    assert hashes[s["frames"][1]["observation"]["source"] - 1] == hashes[0]
    with pytest.raises(ValueError):
        replay.reader_data(s, raw, old, {hashes[0]: {"cells": []}})


@pytest.mark.parametrize(
    "item",
    [
        "duplicate",
        "missing",
        "source",
        "capture",
        "rgb",
        "clock",
        "entry",
        "score",
        "position",
        "float_cell",
        "bad_forward",
        "bool_source",
        "bool_entry",
        "unrelated_seq",
    ],
)
def test_changed_model_or_clock_blocks_viewer(item):
    s, raw, old = rendered()
    readings = raw["readings"]
    if item == "duplicate":
        readings.append(readings[1])
    elif item == "missing":
        readings.pop()
    elif item == "source":
        readings[1]["source"] = 2
    elif item == "capture":
        raw["captures"][0]["end"] = 3
    elif item == "rgb":
        old["frames"][1]["rgb"] = "c" * 64
    elif item == "clock":
        s["frames"][0]["T"]["at"] += 1
    elif item == "entry":
        s["frames"][1]["entry"] = 1
    elif item == "score":
        readings[0]["scores"].pop()
    elif item == "position":
        readings[0]["cells"][2] = 540
    elif item == "float_cell":
        readings[0]["cells"][2] = 2.0
    elif item == "bad_forward":
        s["frames"][0]["flags"] = ["cache"]
    elif item == "bool_source":
        readings[1]["source"] = True
    elif item == "bool_entry":
        readings[0]["entry_seq"] = True
    elif item == "unrelated_seq":
        readings[0]["seq"] = 999
    with pytest.raises(ValueError):
        replay.reader_data(s, raw, old, {})


def actions():
    # A save first consumes one position in the effect journal. The viewer
    # should keep its timing in the report and omit its diagnostic values.
    one = {
        "seq": 3,
        "start": 32,
        "end": 33,
        "version": 1,
        "event": 6,
        "proposal": 0,
        "logits": [1] + [0] * 12,
    }
    values = [0.1, 0.2, 0.7]
    raw = {
        "commands": [one, {**one, "seq": 4, "version": 2, "start": 34, "end": 35}],
        "queries": [
            {
                "first_command": 0,
                "command": 1,
                "initial_seq": 3,
                "first_action": 1,
                "action_end": 2,
                "start": 30,
                "end": 61,
            }
        ],
        "effects": [
            {"ignored": "private save diagnostics"},
            {"start": 57, "end": 59, "raw": values, "verdict": "accept"},
        ],
        "actions": [
            {
                "kind": "save",
                "draft_seq": 1,
                "input": "unrelated contents",
                "issue": 10,
                "sent": 18,
                "checks": [{"seq": 2, "at": 29, "mismatch": "excluded"}],
            },
            {
                "kind": "open",
                "seq": 4,
                "issue": 40,
                "sent": 50,
                "checks": [{"seq": 5, "at": 60, "raw": values, "verdict": "accept"}],
            },
        ],
    }
    s = {
        "calls": [{"end": t * MS} for t in (15, 28, 31, 33, 56)],
        "queries": [
            {
                "source": 3,
                "initial_version": 1,
                "version": 2,
                "first_proposal": 33 * MS,
                "reread": "revision",
                "reread_source": 4,
                "ready": 36 * MS,
                "start": 30 * MS,
                "revision": 33 * MS,
                "end": 61 * MS,
                "actions": [1],
            }
        ],
        "actions": [
            {
                "issue": a["issue"] * MS,
                "sent": a["sent"] * MS,
                "kind": a["kind"],
                "before": a["draft_seq" if a["kind"] == "save" else "seq"],
                "checks": [
                    {"source": c["seq"], "call": c["seq"] - 1, "at": c["at"] * MS}
                    for c in a["checks"]
                ],
            }
            for a in raw["actions"]
        ],
    }
    return s, raw


def test_only_navigation_uses_original_effect_output():
    s, raw = actions()
    before = deepcopy(raw)
    cmds, nav = replay.navigation(s, raw)
    assert raw == before
    assert [c["seq"] for c in cmds[0]] == [3, 4]
    assert nav == {
        "5": {
            "effect": [57 * MS, 59 * MS],
            "verdict": "accept",
            "probabilities": [0.1, 0.2, 0.7],
        }
    }
    text = json.dumps([cmds, nav])
    assert all(x not in text for x in ("private", "unrelated", "excluded"))


@pytest.mark.parametrize(
    "damage",
    [
        "extra",
        "verdict",
        "probabilities",
        "start",
        "check",
        "kind",
        "route",
        "proposal",
        "revision",
        "version",
        "frame",
        "owner",
        "reordered",
        "missing",
        "null",
    ],
)
def test_damaged_navigation(damage):
    s, raw = actions()
    if damage == "extra":
        raw["effects"].append({"extra": 1})
    elif damage == "verdict":
        raw["effects"][1]["verdict"] = "wait"
    elif damage == "probabilities":
        raw["effects"][1]["raw"] = [0.1, 0.1, 0.8]
    elif damage == "start":
        raw["effects"][1]["start"] = 55
    elif damage == "check":
        raw["actions"][1]["checks"][0]["at"] += 1
    elif damage == "kind":
        raw["actions"][1]["kind"] = "save"
    elif damage == "route":
        s["queries"][0]["actions"] = []
    elif damage == "proposal":
        raw["commands"][0]["proposal"] = 2
    elif damage == "revision":
        s["queries"][0]["revision"] = None
    elif damage == "version":
        raw["commands"][1]["version"] = 1
    elif damage == "frame":
        raw["commands"][1]["seq"] = 3
    elif damage == "owner":
        raw["actions"][1]["seq"] = 3
    elif damage == "reordered":
        raw["commands"][0]["start"] = 34
    elif damage == "missing":
        raw["effects"].pop()
    elif damage == "null":
        raw["effects"].append(None)
    with pytest.raises(ValueError):
        replay.navigation(s, raw)


@pytest.mark.parametrize(
    "value",
    [[True], [None], ["1"], [float("nan")], [Decimal("Infinity")], [1, 2], (1,)],
)
def test_bad_model_numbers(value):
    with pytest.raises(ValueError):
        replay.vector(value, 1)


def test_template_is_standalone_and_inert():
    text = replay.document(
        {"example": "</script><b>", "vector": [Decimal("0.1")]}
    ).decode()
    assert text.count("</script>") == 2 and replay.SLOT not in text
    assert "connect-src 'none'" in text and "default-src 'none'" in text
    assert not re.search(
        r"(?i)https?:|file://|\b(fetch|WebSocket|XMLHttpRequest|sendBeacon)\s*\(", text
    )
    (data,) = re.findall(r'id="facts">(.*?)</script>', text)
    assert "<" not in data and json.loads(data)["example"] == "</script><b>"
    assert json.loads(data)["vector"] == [0.1]


@pytest.mark.parametrize("bad", [None, "rows", "sha", "meta", "additional"])
def test_read_only_projection_binding(tmp_path, monkeypatch, bad):
    path = tmp_path / "fiction.jsonl.gz"
    meta = {
        **archive.META,
        "arms": {},
        "primary": {},
        "consider_separate_design": False,
    }
    if bad == "meta":
        meta["primary_condition"] = "T/all"
    if bad == "additional":
        meta["extra"] = True
    _, data, _ = archive.encode(meta, [{}] * (47 if bad == "rows" else 48))
    path.write_bytes(data)
    monkeypatch.setattr(
        replay, "SHA", "wrong" if bad == "sha" else sha256(data).hexdigest()
    )
    if bad is None:
        assert replay.load(path) == (meta, [{}] * 48)
    else:
        with pytest.raises(ValueError):
            replay.load(path)
    assert path.read_bytes() == data
