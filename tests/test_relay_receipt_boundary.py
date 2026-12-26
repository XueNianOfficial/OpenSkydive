"""Relay terminal receipt cancellation contracts, using only in-memory fakes."""

import asyncio
import threading
from copy import deepcopy
from types import SimpleNamespace

import pytest

from openskydive.paired.archive import archived
from openskydive.paired.audit import verify_trial
from openskydive.recall.verified import Rejected, Ticket, validate
from openskydive.relay.runtime import MODES, Pipeline

MAIL = "\u90ae\u4ef6"
CALENDAR = "\u65e5\u5386"
OPEN = "\u6253\u5f00"
SAVE = "\u8bb0\u5f55\u300c\u6d4b\u8bd5\u300d"
STOP = "\u6682\u505c"


class FakeLanguage:
    tok = SimpleNamespace(apply_chat_template=lambda rows, **kw: rows[-1]["content"])

    def generate_stream_json(self, prompt, limit, publish, cancelled):
        return (CALENDAR if CALENDAR in prompt else MAIL), 1


class BlockingReceiptFrames:
    def __init__(self, mismatch):
        self.vision = self.receipt = self
        self.seq = 0
        self.first_mismatch = mismatch
        self.compares = 0
        self.entered = threading.Event()
        self.release = threading.Event()

    async def get(self, after, seq=0):
        self.seq += 1
        assert seq < self.seq
        return SimpleNamespace(
            view=self,
            frame=SimpleNamespace(seq=self.seq, rgb=None, ms=1),
            start=0,
            end=0.001,
        )

    def locate(self, goal):
        return "open", goal

    def judge(self, *args):
        return "accept", [1, 0, 0]

    def changed(self, *args):
        self.compares += 1
        if self.compares == 1:
            self.entered.set()
            assert self.release.wait(5), "synthetic comparison barrier"
            return self.first_mismatch
        return 0.0


async def pending_comparison(mode, mismatch, replacement):
    frames = BlockingReceiptFrames(mismatch)
    sent = []

    async def dispatch(kind, value, valid, preview):
        assert valid()
        sent.append((kind, value))
        if kind == "save":
            await preview()

    pipe = Pipeline(FakeLanguage(), frames, dispatch, MODES[mode])
    old = pipe.submit(OPEN + MAIL + "\uff0c" + SAVE)
    try:
        assert await asyncio.to_thread(frames.entered.wait, 5)
        save = pipe.actions[-1]
        assert save["kind"] == "save" and not save["checks"]
        assert (sent[0][0], sent[1][0]) == ("open", "save")
        new = pipe.submit(replacement)
        assert old.cancel.is_set() == (mode != "queued")
        # A new request may plan meanwhile, but the single writer must wait.
        assert len(sent) == 2
    finally:
        frames.release.set()
    await pipe.finish()
    return pipe, old, new, save, frames, sent


@pytest.mark.parametrize("mismatch", [0.0, 0.9])
@pytest.mark.parametrize("replacement", [STOP, OPEN + CALENDAR])
def test_receipt_compare_cannot_publish_a_live_terminal_after_preempt(
    mismatch, replacement
):
    pipe, old, new, save, frames, sent = asyncio.run(
        asyncio.wait_for(pending_comparison("parallel", mismatch, replacement), 12)
    )
    # Preserve the computed evidence for the audit stream, but don't let it
    # masquerade as a valid terminal action after the request was invalidated.
    assert len(save["checks"]) == 1
    check = save["checks"][0]
    assert check["mismatch"] == mismatch
    assert check["verdict"] == ("accept" if mismatch < 0.5 else "retry")
    assert save["issue"] < old.invalidated <= check["at"]
    assert old.status == "cancelled"
    assert save.get("interrupted") is True
    assert check.get("interrupted") is True
    assert frames.compares == 1
    assert sum(a["version"] == old.version for a in pipe.actions) == 2
    if replacement == STOP:
        assert new.status == "stopped" and len(sent) == 2
    else:
        assert new.status == "complete" and sent[-1] == ("open", "E")


@pytest.mark.parametrize("mismatch", [0.0, 0.9])
def test_queued_request_does_not_invalidate_inflight_receipt(mismatch):
    pipe, old, new, save, frames, _ = asyncio.run(
        asyncio.wait_for(pending_comparison("queued", mismatch, STOP), 12)
    )
    assert old.status == "complete" and not old.cancel.is_set()
    assert not save.get("interrupted") and not save["checks"][0].get("interrupted")
    assert save["checks"][0]["verdict"] == ("accept" if mismatch < 0.5 else "retry")
    assert frames.compares == (1 if mismatch < 0.5 else 2)
    assert pipe.actions[-1]["checks"][-1]["verdict"] == "accept"
    assert new.status == "stopped"


def test_physical_audit_keeps_marked_check_but_memory_rejects_it():
    # Marker-only fixture mutation: this published row was NOT cancelled.
    # It isolates format compatibility and memory gating, not event replay.
    _, rows, _ = archived("pilot01")
    row = deepcopy(next(r for r in rows if r["run"] == "r01-c022-priority"))
    index = len(row["actions"]) - 1
    action = row["actions"][index]
    check = action["checks"][-1]
    ticket = Ticket(row["run"], action["version"], index, action["goal"])
    assert check["verdict"] == "accept" and check["mismatch"] < 0.5
    validate(row, ticket, check["at"])

    # Defend against an adapter that copied a check but lost its action flag.
    check["interrupted"] = True
    with pytest.raises(Rejected, match="interrupted"):
        validate(row, ticket, check["at"])

    action["interrupted"] = True
    with pytest.raises(Rejected, match="interrupted"):
        validate(row, ticket, check["at"])
    # Preserve the original effect/receipt/check evidence and physical verdict.
    # This audit reports physical evidence, not memory publication eligibility.
    verify_trial(row)
