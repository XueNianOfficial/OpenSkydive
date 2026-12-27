"""Render only invented records. Nothing here needs the page archive or Edge."""

import gzip
import json
import re
from decimal import Decimal
from hashlib import sha256

import pytest

from openskydive.demand import archive, replay


@pytest.fixture
def sample():
    # The first check, from a save, must be skipped in the navigation display.
    # Its terminal verdict reflects the Receipt override, not the Effect alone.
    output = [Decimal("0.98"), Decimal("0.01"), Decimal("0.01")]
    source = {
        "queries": [
            {
                "start": 7,
                "first_command": 0,
                "command": 0,
                "first_action": 1,
                "action_end": 2,
            }
        ],
        "commands": [
            {
                "start": 11,
                "end": 12,
                "seq": 2,
                "logits": [0, Decimal("1.5")] + [-1] * 11,
                "proposal": 1,
                "event": 6,
                "version": 2,
            }
        ],
        "actions": [
            {
                "kind": "save",
                "input": "never copy this value",
                "checks": [{"seq": 1, "raw": output, "verdict": "retry", "at": 6}],
            },
            {
                "kind": "open",
                "seq": 2,
                "input": [48, 48],
                "issue": 13,
                "sent": 17,
                "version": 2,
                "goal": "B",
                "checks": [{"seq": 3, "raw": output, "verdict": "accept", "at": 21}],
            },
        ],
        "effects": [
            {"start": 4, "end": 5, "raw": output, "verdict": "accept"},
            {"start": 19, "end": 20, "raw": output, "verdict": "accept"},
        ],
        "readings": [
            {
                "seq": i,
                "reason": "normal",
                "cells": list(range(29)),
                "scores": [Decimal("0.25")] * 29,
            }
            for i in (1, 2, 3)
        ],
        "captures": [
            {"seq": i, "start": start, "end": end, "rgb": rgb}
            for i, (start, end, rgb) in enumerate(
                [(1, 2, "a"), (8, 9, "a"), (17, 18, "b")], 1
            )
        ],
    }
    session = {
        "frames": [
            {
                "seq": f["seq"],
                "start": f["start"] * 10**6,
                "end": f["end"] * 10**6,
                "rgb": f["rgb"],
                "flags": ["forward"],
            }
            for f in source["captures"]
        ],
        "calls": [
            {"seq": i, "end": end * 10**6} for i, end in enumerate([3, 10, 19], 1)
        ],
        "queries": [
            {
                "clock_ns": {
                    "query": 7_000_000,
                    "proposal": 12_000_000,
                    "first_issue": 13_000_000,
                },
                "route": ["open"],
                "delivered": 2,
            }
        ],
    }
    return session, source


def test_projection_keeps_model_identity_and_real_effect_span(sample):
    readers = {}
    result = replay.join(*sample, readers)
    query = result["queries"][0]
    (command,) = query["commands"]
    (step,) = query["steps"]
    assert set(readers) == {"a", "b"}
    assert command["proposal"] == 1
    assert command["logits"][1] == Decimal("1.5")
    assert step["point"] == [48, 48]
    assert step["checks"][0]["effect"] == [19_000_000, 20_000_000]
    assert step["checks"][0]["at"] == 21_000_000
    assert "never copy" not in str(result)
    assert "steps" not in sample[0]["queries"][0]


@pytest.mark.parametrize(
    "case",
    [
        "identity",
        "missing",
        "cache",
        "vector",
        "cells",
        "proposal",
        "logits",
        "action",
        "timing",
        "point",
        "verdict",
        "read",
        "effect",
        "effect_order",
        "effect_end",
        "probability",
        "extra_check",
    ],
)
def test_projection_rejects_inconsistent_sources(sample, case):
    session, source = sample
    cmd = source["commands"][0]
    action = source["actions"][1]
    match case:
        case "identity":
            source["captures"][1]["start"] += 1
        case "missing":
            session["frames"].pop()
        case "cache":
            session["frames"][1]["flags"] = ["cache"]
        case "vector":
            source["readings"][1]["scores"][0] = 0
        case "cells":
            source["readings"][1]["cells"].pop()
        case "proposal":
            cmd["proposal"] = 0
        case "logits":
            cmd["logits"].append(9)
        case "action":
            action["kind"] = "save"
        case "timing":
            action["issue"] += 1
        case "point":
            action["input"] = [True, 48]
        case "verdict":
            action["checks"][0]["verdict"] = "retry"
        case "read":
            session["calls"][-1]["end"] += 1
        case "effect":
            source["effects"].pop()
        case "effect_order":
            source["effects"].reverse()
        case "effect_end":
            source["effects"][1]["end"] = 22
        case "probability":
            source["effects"][1]["raw"] = [1, 0, 0]
        case "extra_check":
            action["checks"].append(action["checks"][0])
    with pytest.raises(ValueError):
        replay.join(session, source, {})


def test_json_cannot_close_the_data_element():
    adversarial = "</script><script>throw 42</script>"
    text = replay.document({"field": adversarial, "p": Decimal("0.125")}).decode()
    assert adversarial not in text and text.count("</script>") == 2
    assert "default-src 'none'" in text and replay.MARKER not in text
    (packed,) = re.findall(r'id="facts">(.*?)</script>', text)
    assert json.loads(packed) == {"field": adversarial, "p": 0.125}
    assert not re.search(r"(?i)https?:|file://|\bfetch\s*\(", text)
    with pytest.raises(ValueError):
        replay.document({"v": float("nan")})
    with pytest.raises(TypeError):
        replay.document({"v": b"no binaries"})


@pytest.mark.parametrize(
    "field",
    ["original", "clock", "primary", "docs", "protocol", "source_sha256", "format"],
)
def test_replay_binds_the_reviewed_input(tmp_path, monkeypatch, field):
    header = {
        "original": archive.ORIGINAL,
        "clock": "original_session_ns",
        "primary": "V12",
        "docs": archive.DOCS,
        "protocol": archive.PROTOCOL,
        "source_sha256": archive.ARCHIVE,
        "format": archive.FORMAT,
    }
    path = tmp_path / "trace.gz"

    def write(n):
        data = gzip.compress(archive.contents(header, [{}] * n))
        path.write_bytes(data)
        monkeypatch.setattr(replay, "SHA", sha256(data).hexdigest())

    write(48)
    assert replay.load(path) == (header, [{}] * 48)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="archive"):
        replay.load(path)
    write(47)
    with pytest.raises(ValueError, match="analysis"):
        replay.load(path)
    header[field] = None
    write(48)
    with pytest.raises(ValueError, match="analysis"):
        replay.load(path)
