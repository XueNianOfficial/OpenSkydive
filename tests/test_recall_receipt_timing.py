"""Timing and timeout regressions for the Recall save adapter. CPU only."""

import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from openskydive.recall import receipt_probe
from openskydive.recall.receipt_replay import proposals
from openskydive.recall.verified import Rejected, Ticket, validate
from openskydive.relay import APPS, CLASSES


@pytest.fixture(scope="module")
def delayed():
    path = Path(__file__).resolve().parents[1] / "research/recall/receipt-probe.json"
    report = json.loads(path.read_text(encoding="utf8"))
    return next(
        t["trace"]
        for t in report["trials"]
        if t["condition"] == "delay"
        and t["decision"] == "committed"
        and len(t["trace"]["actions"][0]["checks"]) > 1
    )


def _validate(row):
    action = row["actions"][0]
    ticket = Ticket(row["run"], action["version"], 0, action["goal"])
    return validate(row, ticket, action["checks"][-1]["at"])


@pytest.mark.parametrize("phase", ["draft", "terminal"])
@pytest.mark.parametrize("event", ["read", "encoding", "before_capture_end"])
def test_impossible_read_or_encoding_times_fail(delayed, phase, event):
    row = copy.deepcopy(delayed)
    _validate(row)
    action = row["actions"][0]
    seq = action["draft_seq"] if phase == "draft" else action["checks"][-1]["seq"]
    read = next(r for r in row["reads"] if r["seq"] == seq)
    encoded = next(r for r in row["readings"] if r["seq"] == read["source"])
    capture = next(c for c in row["captures"] if c["seq"] == read["source"])
    if event == "read":
        read["start"] = read["end"] + 1
    elif event == "encoding":
        encoded["start"] = encoded["end"] + 1
    else:
        encoded["start"] = capture["end"] - 1
    with pytest.raises(Rejected):
        _validate(row)


def test_wait_read_starts_after_previous_check_with_timeline_rounding(delayed):
    row = copy.deepcopy(delayed)
    first, second = row["actions"][0]["checks"][:2]
    assert first["verdict"] == "wait"
    read = next(r for r in row["reads"] if r["seq"] == second["seq"])
    # A producer may be running already, but a consumer cannot have asked
    # for the second observation before it decided to wait on the first.
    read["start"] = first["at"] - 0.00049
    _validate(row)
    read["start"] = first["at"] - 0.0006
    with pytest.raises(Rejected):
        _validate(row)


def test_first_post_save_timeout_leaves_no_frame_or_draft_write(monkeypatch):
    # Calls 1..5 prepare the scenario, 6 captures the draft, 7 times out
    # after capture, and 8 is the resume frame.
    frames = iter(range(1, 9))

    async def grab():
        return next(frames)

    def observe(reader, frame):
        if frame == 7:
            raise TimeoutError("simulated encoder timeout")
        return torch.full((CLASSES - 1,), frame / 10), torch.zeros(CLASSES - 1)

    async def dispatch(kind, value, valid, preview):
        await preview()

    async def run():
        trace = receipt_probe.Trace("test", grab, None)
        for _ in range(5):
            await trace.read()
        result = await receipt_probe.save(
            SimpleNamespace(dispatch=dispatch), trace, None, "A", 5, "sample"
        )
        assert result is None
        assert trace.row["actions"][0]["timed_out"]
        assert trace.row["actions"][0]["checks"] == []
        assert trace.row["receipts"] == []
        seq, rgb, _ = await trace.read()
        assert (seq, rgb) == (7, 8)
        assert trace.images == [1, 2, 3, 4, 5, 6, 8]
        for field in ("captures", "reads", "readings"):
            assert [item["seq"] for item in trace.row[field]] == list(range(1, 8))
        return trace.row

    monkeypatch.setattr(receipt_probe, "observe", observe)
    row = asyncio.run(run())

    # Each additional invocation of the policy changes the predicted index.
    # Only the four setup commands and the resume command are allowed.
    def model(x, state):
        step = (state or 0) + 1
        logits = torch.zeros(1, 1, len(APPS) + 1)
        logits[0, 0, step] = 1
        return logits, step

    def gate(scores):
        return torch.tensor([0.0, 1.0])

    expected = model(None, 4)[0][0, 0].tolist()
    trial = {
        "trace": row,
        "decision": "timed_out",
        "arms": {arm: {"logits": expected} for arm in ("visual", "verified")},
    }
    assert proposals(trial, model, gate) == {
        "visual_twice": 5,
        "visual_once": 5,
        "accept_once": 5,
        "verified": 5,
    }
