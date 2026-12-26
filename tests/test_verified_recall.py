"""Exercise real capture, split timestamp, cache provenance and cancellation semantics."""

import asyncio
import copy
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from openskydive.recall import Policy
from openskydive.recall.receipt_probe import save
from openskydive.recall.verified import Rejected, Ticket, VerifiedMemory, validate
from openskydive.relay import APPS

DATA = Path(__file__).resolve().parents[1] / "research" / "recall"


@pytest.fixture(scope="module")
def original():
    return json.loads((DATA / "receipt-eight.json").read_text(encoding="utf8"))


@pytest.fixture
def row(original):
    return copy.deepcopy(
        next(t["trace"] for t in original["trials"] if t["condition"] == "clean")
    )


def gate(scores):
    return torch.tensor([0.0, 1.0])


def setup(row, classifier=gate):
    act = row["actions"][0]
    t = act["checks"][-1]["at"]
    memory = VerifiedMemory(row["run"], Policy("gru").eval(), classifier, lambda: t)
    memory.submit(1)
    return memory, memory.expect(1, 0, act["goal"])


def test_consumes_at_most_once(row):
    async def run():
        memory, ticket = setup(row)
        assert await memory.consume(copy.copy(ticket), row) == "obsolete"
        assert await memory.consume(ticket, row) == "committed"
        state = memory.session.state
        assert await memory.consume(ticket, row) == "obsolete"
        assert memory.session.tick == 1 and memory.session.state is state
        with pytest.raises(Rejected):
            memory.expect(1, 0, ticket.goal)
        with pytest.raises(Rejected):
            memory.submit(1)

    asyncio.run(run())


def test_reject_visual_veto(row):
    memory, ticket = setup(row, lambda scores: torch.tensor([1.0, 0.0]))
    assert asyncio.run(memory.consume(ticket, row)) == "visual_gate"
    assert memory.session.state is None


@pytest.mark.parametrize(
    "mutation",
    [
        "generation",
        "source",
        "future",
        "duplicate_read",
        "new_version",
        "invalidation",
        "invalid_draft",
        "check",
        "wrong_foreground",
        "other_run",
        "missing_receipt",
        "nan",
        "unequal",
        "bad_boundary",
        "late_receipt",
        "unknown",
        "stale_word",
        "expired_action",
        "ambiguous",
        "timed_out",
        "newer_read",
        "bad_scores",
    ],
)
def test_corrupted_evidence_never_changes_state(row, mutation):
    memory, ticket = setup(row)
    a = row["actions"][0]
    check = a["checks"][-1]
    read = row["reads"][-1 - 1]
    obs = row["readings"][-1 - 1]
    assert obs["seq"] == read["seq"] == check["seq"]
    match mutation:
        case "generation":
            read["generation"] += 1
        case "source":
            read["source"] = a["draft_seq"]
        case "future":
            check["at"] += 1
        case "duplicate_read":
            row["reads"].append(read)
        case "new_version":
            row["requests"].append({"version": 2, "submitted_at": check["at"]})
        case "invalidation":
            row["requests"][0]["invalidated_at"] = check["at"]
        case "invalid_draft":
            a["draft_seq"] = a["seq"]
        case "check":
            check["verdict"] = "retry"
        case "wrong_foreground":
            obs["scores"][13 + APPS.index(ticket.goal)] = 0.0
        case "other_run":
            row["run"] = "other"
        case "missing_receipt":
            row["receipts"].clear()
        case "nan":
            check["mismatch"] = float("nan")
        case "unequal":
            row["receipts"][0]["mismatch"] += 0.01
        case "bad_boundary":
            read["boundary"] = a["sent"] - 1
        case "late_receipt":
            row["receipts"][0]["end"] = check["at"] + 1
        case "unknown":
            del check["mismatch"]
        case "stale_word":
            check["mismatch"] = row["receipts"][0]["mismatch"] = 0.5
        case "expired_action":
            row["boundaries"].append({"at": check["at"]})
        case "ambiguous":
            obs["scores"][13 + (APPS.index(ticket.goal) + 1) % 12] = 0.99
        case "timed_out":
            a["timed_out"] = True
        case "newer_read":
            row["reads"].append(dict(read, seq=100, generation=10))
        case "bad_scores":
            check["raw"] = [0.0, 0.0, 0.0]
        case _:
            raise AssertionError(mutation)
    assert asyncio.run(memory.consume(ticket, row)) != "committed"
    assert memory.session.state is None and memory.session.tick == 0


@pytest.mark.parametrize(
    "interrupt", ["cancel", "version", "user", "save", "invalidate", "race"]
)
def test_preemption_while_inference_is_live(row, interrupt):
    async def run():
        entered, release = Event(), Event()

        def blocked(scores):
            entered.set()
            if not release.wait(3):
                raise TimeoutError
            return gate(scores)

        memory, ticket = setup(row, blocked)
        task = asyncio.create_task(memory.consume(ticket, row))
        try:
            async with asyncio.timeout(2):
                while not entered.is_set():
                    await asyncio.sleep(0)
            assert await memory.consume(ticket, row) == "obsolete"
            if interrupt == "cancel":
                task.cancel()
            elif interrupt == "version":
                memory.submit(2)
            elif interrupt == "user":
                memory.command(torch.tensor(row["readings"][0]["scores"]), "暂停")
            elif interrupt == "save":
                memory.expect(1, 1, ticket.goal)
            elif interrupt == "invalidate":
                row["requests"][0]["invalidated_at"] = 0
            else:
                row["readings"][-2]["scores"][0] = 0.32
            state = memory.session.state
        finally:
            release.set()
        if interrupt == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert await task in {"obsolete", "expired", "changed_observation"}
        assert memory.session.state is state
        assert memory.session.tick == int(interrupt == "user")

    asyncio.run(run())


def test_cache_source_must_be_newer_than_draft_and_wait(row):
    a = row["actions"][0]
    check = a["checks"][0]
    old = check["seq"]
    check["seq"] = old + 1
    row["readings"].pop()
    row["captures"].pop()
    row["reads"].pop()
    r = row["readings"][-1]
    cache = dict(r, seq=old + 1, reason="cache")
    del cache["scores"]
    row["readings"].append(cache)
    row["captures"].append(dict(row["captures"][-1], seq=old + 1))
    row["reads"][-1]["seq"] = old + 1
    _, ticket = setup(row)
    assert validate(row, ticket, check["at"]).shape == (29,)
    cache["source"] = row["reads"][-1]["source"] = a["draft_seq"]
    with pytest.raises(Rejected, match="source"):
        validate(row, ticket, check["at"])


def test_repeated_wait_cannot_reuse_one_prediction(original):
    row = copy.deepcopy(
        next(
            t["trace"]
            for t in original["trials"]
            if t["condition"] == "delay" and t["decision"] == "committed"
        )
    )
    a = row["actions"][0]
    _, ticket = setup(row)
    at = a["checks"][-1]["at"]
    validate(row, ticket, at)
    first, second = a["checks"][:2]
    for group in ("reads", "readings"):
        event = next(r for r in row[group] if r["seq"] == second["seq"])
        event["source"] = first["seq"]
    with pytest.raises(Rejected, match="source"):
        validate(row, ticket, at)


@pytest.mark.parametrize(
    ("legacy", "until", "expected"),
    [(True, 10, "wait"), (False, 10, "accept"), (False, 100, "wait")],
)
def test_wait_by_elapsed_time(legacy, until, expected):
    class FakeTrace:
        def __init__(self):
            self.row = {"actions": [], "receipts": [], "requests": [{"version": 3}]}
            self.tick = 0
            self.legacy = legacy

        def now(self):
            return self.tick * 20.0

        def mark(self, a, key):
            a[key] = self.now()

        async def read(self, *args):
            self.tick += 1
            return self.tick, None, SimpleNamespace(scores=None)

    async def dispatch(kind, value, valid, preview):
        await preview()

    trace = FakeTrace()
    models = SimpleNamespace(
        judge=lambda *args: ("accept" if trace.tick > until else "wait", None),
        receipt=SimpleNamespace(changed=lambda *args: 0.0),
    )

    def revise(seq, scores):
        trace.row["requests"].append({"version": 4, "seq": seq})

    asyncio.run(
        save(
            SimpleNamespace(dispatch=dispatch),
            trace,
            models,
            "A",
            0,
            "sample",
            on_first_wait=revise,
        )
    )
    a = trace.row["actions"][0]
    assert a["version"] == 3
    assert trace.row["requests"][1:] == [{"version": 4, "seq": a["checks"][0]["seq"]}]
    assert a["checks"][-1]["verdict"] == expected
    assert bool(a.get("timed_out")) == (until == 100)
    if legacy:
        assert len(a["checks"]) == 8


@pytest.mark.parametrize("prefix", ["receipt-eight", "receipt-probe"])
def test_published_edge_results(prefix):
    original = json.loads((DATA / f"{prefix}.json").read_text(encoding="utf8"))
    ablation = json.loads((DATA / f"{prefix}-ablation.json").read_text(encoding="utf8"))
    matched = {r["run"]: r["predictions"] for r in ablation["records"]}
    assert len(matched) == len(original["trials"])
    for trial in original["trials"]:
        p = matched[trial["trace"]["run"]]
        assert p["verified"] == trial["arms"]["verified"]["proposal"]
        assert p["visual_twice"] == trial["arms"]["visual"]["proposal"]
    for condition, arms in ablation["summary"].items():
        subset = [t for t in original["trials"] if t["condition"] == condition]
        for arm, n in arms.items():
            assert n == sum(
                matched[t["trace"]["run"]][arm] == APPS.index(t["expected"])
                for t in subset
            )

    for t in original["trials"]:
        row = t["trace"]
        a = row["actions"][0]
        assert t["duplicate"] == "obsolete"
        if t["decision"] == "committed":
            validate(row, Ticket(row["run"], 1, 0, a["goal"]), a["checks"][-1]["at"])
        for arm in t["arms"].values():
            opened = [e["event"] for e in arm["events"] if e["event"] != ">"]
            assert arm["correct"] == (
                opened == [t["expected"]]
                and all(e["outcome"] == "applied" for e in arm["events"])
            )
    for condition, measured in original["summary"].items():
        subset = [t for t in original["trials"] if t["condition"] == condition]
        assert len(subset) == original["per_condition"]
        for arm in ("verified", "visual"):
            assert measured[arm] == sum(t["arms"][arm]["correct"] for t in subset)


def test_paired_summary_consistent():
    report = json.loads((DATA / "paired-receipts.json").read_text(encoding="utf8"))
    groups = report["groups"].values()
    assert len(groups) == 16
    assert sum(g["files"] for g in groups) == report["files"] == 448
    assert (
        sum(g["written"] for g in groups)
        == report["decisions"]["committed"]
        == report["outcomes"]["applied_written"]
    )
    assert sum(g["blocked"] for g in groups) == report["decisions"]["not_accepted"]
    assert (
        sum(report["decisions"].values())
        == report["duplicates_blocked"]
        == sum(report["outcomes"].values())
    )
