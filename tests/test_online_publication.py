"""Live adapter wiring, offline journal copies and synthetic Windows records."""

import asyncio
from copy import deepcopy
from struct import pack
from types import SimpleNamespace

import pytest
import torch

from openskydive.online.actor import Actor
from openskydive.online.archive import archived, check
from openskydive.online.placement import (
    SCHEMA,
    Placement,
    cpu_classes,
    verify_placement,
)
from openskydive.online.run import consumer_contract
from openskydive.recall.verified import ONLINE_PUBLICATION, PAIRED_PUBLICATION


def manifest():
    return {
        "format": ONLINE_PUBLICATION,
        "receipt_publication_schema": ONLINE_PUBLICATION,
        "trace_receipt_contract": True,
        "publication": True,
        "publication_lifecycle": True,
    }


@pytest.fixture(scope="module")
def prior():
    return archived("memory07")


def test_historical_flags_alone_leave_consumer_unchanged(prior):
    meta, rows, old = prior
    assert consumer_contract(meta["manifest"]) is None
    # Offline compatibility only: use the actual signal/closing data in copies.
    meta, rows = deepcopy((meta, rows))
    m = meta["manifest"]
    m.update(manifest())
    for r in rows:
        r.update(consumer_contract(m))
        for t in r["transactions"]:
            if t["delivery"]:
                t["delivery"]["receipt_publication_schema"] = ONLINE_PUBLICATION
                t["delivery"]["live_producer_end"] = False
    assert check(meta, rows) == old
    assert "format" not in prior[1][0]


def test_default_consumer_traces_none_without_backfilling_shutdown(prior):
    meta, rows, old = deepcopy(prior)
    meta["manifest"]["trace_receipt_contract"] = True
    for r in rows:
        for tx in r["transactions"]:
            if tx["delivery"]:
                tx["delivery"].update(
                    receipt_publication_schema=None, live_producer_end=False
                )
    assert check(meta, rows) == old
    d = next(t["delivery"] for t in rows[0]["transactions"] if t["delivery"])
    del d["receipt_publication_schema"]
    with pytest.raises(ValueError, match="receipt consumer"):
        check(meta, rows)


@pytest.mark.parametrize(
    "change",
    [
        {"format": PAIRED_PUBLICATION},
        {"receipt_publication_schema": None},
        {"trace_receipt_contract": 1},
        {"receipt_publication_schema": PAIRED_PUBLICATION},
        {"publication": 1},
        {"publication_lifecycle": False},
        {"publication_schema": ONLINE_PUBLICATION},
        {"publications": []},
        {"publication_audit": True},
        {"publication_audit_error": None},
    ],
)
def test_selection_rejects_invalid_or_paired_fields(change):
    with pytest.raises(ValueError):
        consumer_contract({**manifest(), **change})


@pytest.mark.parametrize("key", list(manifest()))
def test_incomplete_selection_does_not_downgrade(key):
    m = manifest()
    del m[key]
    with pytest.raises(ValueError):
        consumer_contract(m)


@pytest.mark.parametrize(
    "change",
    [
        "undeclared",
        "extra_delivery",
        "missing_delivery",
        "manifest_only",
        "missing_lifecycle",
        "mixed",
        "wrong_ticket",
        "missing_publication",
        "backfill",
        "untraced",
    ],
)
def test_reject_mixed_and_unbound_declarations(prior, change):
    meta, rows = deepcopy(prior[:2])
    m = meta["manifest"]
    r = rows[0]
    if change not in ("undeclared", "extra_delivery"):
        m.update(manifest())
    if change not in ("manifest_only", "extra_delivery"):
        for row in rows:
            row.update(consumer_contract(manifest()))
            for tx in row["transactions"]:
                if tx["delivery"]:
                    tx["delivery"]["receipt_publication_schema"] = ONLINE_PUBLICATION
                    tx["delivery"]["live_producer_end"] = False
    d = next(t["delivery"] for t in r["transactions"] if t["condition"] == "clean")
    if change == "extra_delivery":
        d["receipt_publication_schema"] = ONLINE_PUBLICATION
    if change == "missing_delivery":
        del d["receipt_publication_schema"]
    if change == "backfill":
        d["live_producer_end"] = True
    if change == "untraced":
        del d["live_producer_end"]
    if change == "wrong_ticket":
        d["receipt_publication_schema"] = PAIRED_PUBLICATION
    if change == "missing_lifecycle":
        del r["producer_end"]
    if change == "mixed":
        r["publications"] = []
    if change == "missing_publication":
        seq = r["actions"][d["ordinal"]]["checks"][-1]["seq"]
        del next(o for o in r["readings"] if o["seq"] == seq)["published_at"]
    with pytest.raises(ValueError):
        check(meta, rows)


class Gate(torch.nn.Module):
    def forward(self, x):
        return torch.tensor([-1.0, 1.0])


class Policy(torch.nn.Module):
    def forward(self, x, state):
        return torch.zeros(1, 1, 13), torch.ones(1)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "change", ["none", "missing", "changed", "closing", "generation", "late"]
)
def test_live_lists_are_rechecked_on_candidate_return(prior, enabled, change):
    """Real consumer; deterministic toy gate and policy, copied historical evidence."""

    async def scenario():
        row = deepcopy(prior[1][0])
        tx = next(t for t in row["transactions"] if t["condition"] == "clean")
        now = tx["delivery"]["start"]
        frames = [SimpleNamespace(**f) for f in row["captures"]]
        j = SimpleNamespace(at=lambda x=None: now if x is None else x, frames=frames)
        models = SimpleNamespace(
            nets={"delta": Policy(), "gate": Gate()},
            vision=SimpleNamespace(receipt=None),
        )
        eyes = SimpleNamespace(journal=j, signal=SimpleNamespace(lifecycle=True))
        actor = Actor(
            row["run"],
            eyes,
            None,
            models,
            publication_contract=consumer_contract(manifest()) if enabled else None,
        )
        for key in (
            "requests",
            "actions",
            "boundaries",
            "readings",
            "reads",
            "receipts",
        ):
            setattr(j, key, row[key])
        live = actor.evidence()
        assert ("format" in live) == enabled
        assert all(
            live[k] is getattr(j, k)
            for k in (
                "requests",
                "actions",
                "boundaries",
                "readings",
                "reads",
                "receipts",
            )
        )
        assert "producer_end" not in live
        assert actor.memory._lane is None
        actor.memory.submit(tx["version"])
        ticket = actor.memory.expect(tx["version"], tx["ordinal"], tx["goal"])
        original = actor.memory.session
        seq = j.actions[tx["ordinal"]]["checks"][-1]["seq"]
        reading = next(o for o in j.readings if o["seq"] == seq)

        def after_forward():
            assert change == "changed"
            assert reading["published_at"] > reading["end"]
            reading["published_at"] = reading["end"]

        if change == "missing":
            del reading["published_at"]
        if change == "closing":
            reading["signal_closing"] = True
        if change == "generation":
            reading["signal_generation"] += 1
        if change == "late":
            reading["published_at"] = (
                next(x for x in j.reads if x["seq"] == seq)["end"] + 0.01
            )
        out = await actor.memory.delivery(
            ticket, live, "candidate" if change == "changed" else "clean", after_forward
        )
        reasons = {
            "none": "committed",
            "missing": "publication_missing",
            "changed": "changed_publication",
            "closing": "publication_state",
            "generation": "publication_state",
            "late": "publication_time",
        }
        assert out["result"] == (reasons[change] if enabled else "committed")
        assert (actor.memory.session is original) == (out["result"] != "committed")
        assert out["duplicate"] == "obsolete"
        assert out["live_producer_end"] is False
        assert "receipt_publication_schema" in out
        assert ("computed" in out) == (not enabled or change in ("none", "changed"))
        assert out.get("receipt_publication_schema") == (
            ONLINE_PUBLICATION if enabled else None
        )
        j.producer_end = row["producer_end"]
        assert ("producer_end" in actor.evidence()) == enabled

    asyncio.run(scenario())


def record(group=1, number=2, efficiency=3):
    return pack("<IIIH4BBB12x", 32, 0, 111, group, number, 4, 5, 6, efficiency, 0)


def test_variable_sized_cpu_sets_keep_only_class_and_endpoint_equality():
    # Same processor number in two groups is a distinct processor.
    raw = record() + pack("<II", 8, 99) + record(2, 2, 0) + record(1, 4, 3)
    p = Placement.__new__(Placement)
    p.classes = cpu_classes(raw)
    assert p.classes == {(1, 2): 3, (2, 2): 0, (1, 4): 3}
    p.current = lambda: (1, 4)
    assert p.manifest() == {"format": SCHEMA, "classes": [[0, 1], [3, 2]]}
    for initial in p.classes:
        data = p.endpoints(initial)
        assert data == {
            "before_class": p.classes[initial],
            "after_class": 3,
            "same_processor": initial == (1, 4),
        }
        verify_placement(
            {"reader_placement": p.manifest()}, [dict(start=0, end=1, **data)]
        )


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"x",
        pack("<II", 0, 0),
        record()[:-1],
        record() + record(),
        pack("<II", 8, 0),
        pack("<II", 8, 1),
    ],
)
def test_missing_or_ambiguous_cpu_classes_fail(raw):
    with pytest.raises(ValueError):
        cpu_classes(raw)


@pytest.mark.parametrize(
    "change",
    [
        "old",
        "private",
        "missing",
        "unknown",
        "bool",
        "impossible",
        "mismatch",
        "duplicated",
        "format",
        "count",
        "invalid",
    ],
)
def test_bad_endpoint_metadata_rejected(change):
    m = {"reader_placement": {"format": SCHEMA, "classes": [[0, 1], [1, 2]]}}
    span = {
        "start": 1,
        "end": 2,
        "before_class": 0,
        "after_class": 1,
        "same_processor": False,
    }
    verify_placement(m, [span])
    if change == "old":
        m.clear()
    if change == "private":
        span["processor_id"] = 17
    if change == "missing":
        del span["before_class"]
    if change == "unknown":
        span["after_class"] = 2
    if change == "bool":
        span["before_class"] = False
    if change == "impossible":
        span["after_class"] = 0
    if change == "mismatch":
        span["same_processor"] = True
    if change == "duplicated":
        m["reader_placement"]["classes"].append([1, 2])
    if change == "format":
        m["reader_placement"]["format"] = "unknown"
    if change == "count":
        m["reader_placement"]["classes"][0][1] = True
    if change == "invalid":
        span["same_processor"] = 0
    with pytest.raises(ValueError):
        verify_placement(m, [span])
