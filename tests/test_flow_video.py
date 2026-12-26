import asyncio
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from openskydive.flow.benchmark import Latest, StaticGate
from openskydive.flow.metrics import changes, summarize
from openskydive.flow.transport import HEADER, SIZE, clean, identify, unpack

DATA = Path(__file__).resolve().parents[1] / "research" / "flow"


def archived(name):
    with gzip.open(DATA / name / "video.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


@pytest.mark.parametrize(
    ("name", "count"),
    [("one", 32), ("four", 32), ("static", 16), ("motion", 18), ("contrast", 16)],
)
def test_audit_all_layouts(name, count):
    data = archived(name)
    assert len(data["trials"]) == count
    result = summarize(data)
    assert result == json.loads(
        (DATA / name / "summary.json").read_text(encoding="utf-8")
    )
    for stats in result.values():
        assert (
            stats["changes"]
            == stats["hit"] + stats["late"] + stats["unseen"] + stats["wrong_only"]
        )
        assert stats["within30"] <= stats["hit"] <= stats["changes"]


def marked(seq):
    pixels = np.zeros((288, 480, 3), np.uint8)
    for i in range(16):
        if i == 0 or (i > 1 and seq & (1 << (i - 2))):
            pixels[:8, i * 6 : i * 6 + 6] = 255
    return pixels


def test_stamp_is_removed_and_transport_keeps_rgb():
    assert identify(marked(1025)) == 1025
    assert np.array_equal(clean(marked(1)), clean(marked(1025)))
    assert identify(clean(marked(1))) == 0
    raw = HEADER.pack(1000, 1, 2) + bytes((30, 60, 90, 255)) * (288 * 480)
    frame, meta = unpack(raw)
    assert len(raw) == SIZE and list(frame[0, 0]) == [30, 60, 90]
    assert meta == {"pts": 1000, "start": 1, "ready": 2}


def test_failed_transport_is_not_a_performance_result():
    with pytest.raises(ValueError, match="source errors"):
        summarize(archived("rejected"))


def test_backlog_is_one_and_gate_ignores_stamp():
    queue = Latest(None)
    for seq in (0, 1, 2, 2, 1, 4):
        queue.offer(marked(seq), seq, {})
    assert queue.pending[0] == 4
    assert (queue.overwritten, queue.unknown, queue.repeated) == (2, 1, 2)
    gated = Latest(None, StaticGate())
    gated.offer(marked(1), 10, {})
    gated.offer(marked(2), 109.99, {})
    assert gated.pending[0] == 1 and gated.gate.skipped == [2]
    gated.offer(marked(3), 110, {})
    assert gated.pending[0] == 3
    changed = marked(4)
    changed[100, 100] = 1
    gated.offer(changed, 111, {})
    assert gated.pending[0] == 4
    # The area control is unsafe on tiny updates, including a one-pixel status.
    area = StaticGate(area=True)
    assert area.accept(marked(1), 0, 1)
    assert not area.accept(changed, 1, 2)
    changed[120, 0:127] = 1
    assert area.accept(changed, 2, 3)


def test_contrast_gate_misses_small_or_low_contrast_edits_until_refresh():
    gate = StaticGate(area=True, contrast=True)
    assert gate.accept(marked(1), 0, 1)
    low = marked(2)
    low[180:220, 20:60] = 32
    assert not gate.accept(low, 10, 2)
    small = marked(3)
    small[180:190, 20:30] = 255
    assert not gate.accept(small, 20, 3)
    assert gate.accept(small, 100, 4)


def test_pending_is_drained_once_on_shutdown(monkeypatch):
    async def exercise():
        queue = Latest(None)
        queue.offer(marked(2), 0, {})
        queue.closed = True
        await asyncio.wait_for(queue.encode(), timeout=2)
        assert [r["id"] for r in queue.rows] == [2]

    monkeypatch.setattr("openskydive.flow.benchmark.classify", lambda *_: [0] * 12)
    asyncio.run(exercise())


@pytest.mark.parametrize(
    "kind", ["sequence", "short", "order", "ready", "score", "count", "pts", "end"]
)
def test_rejects_bad_evidence(kind):
    trial = next(t for t in archived("one")["trials"] if t["mode"] == "video")
    row = trial["rows"][0]
    if kind == "sequence":
        trial["sequence"][1][1] = 2000
    elif kind == "short":
        trial["log"]["events"][1]["first"] = 2
    elif kind == "order":
        trial["rows"][1]["id"] = row["id"]
    elif kind == "ready":
        row["meta"]["ready"] = 1e9
    elif kind == "score":
        row["scores"][0] = float("nan")
    elif kind == "count":
        trial["log"]["posted"] = 0
    elif kind == "pts":
        trial["rows"][1]["meta"]["pts"] = row["meta"]["pts"]
    else:
        row["end"] = row["in"] - 1
    with pytest.raises(ValueError):
        list(changes(trial))


def test_no_evidence_and_wrong_prediction_do_not_make_deadline():
    trial = archived("one")["trials"][0]
    assert trial["mode"] == "pull"
    a, b, c = [e["first"] for e in trial["log"]["events"][1:4]]
    trial["rows"] = [r for r in trial["rows"] if not a <= r["id"] < b]
    for row in trial["rows"]:
        if b <= row["id"] < c:
            row["scores"] = [0] * 12
            row["scores"][(trial["sequence"][2][0] + 1) % 12] = 1
    first, second, *_ = changes(trial)
    assert first["rows"] == 0 and not first["hit"]
    assert second["rows"] and not second["correct"] and not second["within30"]
