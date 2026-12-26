"""Strict live publication evidence contracts, without a producer, model or GUI."""

import asyncio
from functools import partial

import pytest

from openskydive.recall.receipt_lane_probe import Episode, until
from openskydive.recall.verified import (
    ONLINE_PUBLICATION,
    PAIRED_PUBLICATION,
    Rejected,
    VerifiedMemory,
    validate,
)

SCHEMAS = (ONLINE_PUBLICATION, PAIRED_PUBLICATION)


def episode(schema, bounded):
    return Episode(
        bounded, memory_type=partial(VerifiedMemory, publication_schema=schema)
    )


def attach(journal, schema):
    """Declare existing formats, mirroring metadata, not a producer implementation."""
    if schema == ONLINE_PUBLICATION:
        journal.update(
            format=schema, publication=True, publication_lifecycle=True
        )
        for r in journal["readings"]:
            r.update(
                published_at=r["end"],
                signal_generation=r["generation"],
                signal_closing=False,
            )
    else:
        journal.update(publication_audit=True, publication_schema=schema)
        journal["publications"] = [
            {
                "seq": r["seq"],
                "source": r["source"],
                "generation": r["generation"],
                "fresh_generation": r["generation"],
                "closing": False,
                "status": "published",
                "published_at": r["end"],
            }
            for r in journal["readings"]
        ]


def pub(journal, schema, seq=None):
    rows = journal["readings"] if schema == ONLINE_PUBLICATION else journal["publications"]
    return rows[-1] if seq is None else next(r for r in rows if r["seq"] == seq)


def closing_key(schema):
    return "signal_closing" if schema == ONLINE_PUBLICATION else "closing"


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("bounded", [False, True])
def test_strict_consistent_publication_commits(schema, bounded):
    async def run():
        e = episode(schema, bounded)
        e.gate.release.set()
        ticket = e.add()
        attach(e.journal, schema)
        assert validate(e.journal, ticket, e.now, publication_schema=schema).shape
        assert await e.memory.consume(ticket, e.journal) == "committed"
        assert (e.gate.started, e.memory.session.tick) == (1, 1)
        await e.memory.close_staging()

    asyncio.run(run())


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("late", "publication_time"),
        ("early", "publication_time"),
        ("closing", "publication_state"),
        ("wrong_generation", "publication_state"),
        ("missing_stamp", "publication_missing"),
        ("missing_declaration", "publication_schema"),
        ("disabled_declaration", "publication_schema"),
        ("unknown_declaration", "publication_schema"),
    ],
)
def test_strict_rejects_inconsistent_or_missing_explicit_evidence(
    schema, bounded, mutation, reason
):
    async def run():
        e = episode(schema, bounded)
        e.gate.release.set()
        ticket = e.add()
        attach(e.journal, schema)
        p = pub(e.journal, schema)
        if mutation == "late":
            p["published_at"] = e.journal["reads"][-1]["end"] + 0.05
        elif mutation == "early":
            p["published_at"] = e.journal["readings"][-1]["end"] - 0.05
        elif mutation == "closing":
            p[closing_key(schema)] = True
        elif mutation == "wrong_generation":
            key = "signal_generation" if schema == ONLINE_PUBLICATION else "fresh_generation"
            p[key] += 1
        elif mutation == "missing_stamp":
            if schema == ONLINE_PUBLICATION:
                del p["published_at"]
            else:
                e.journal["publications"].pop()
        elif mutation == "disabled_declaration":
            key = "publication_lifecycle" if schema == ONLINE_PUBLICATION else "publication_audit"
            e.journal[key] = False
        elif mutation in ("missing_declaration", "unknown_declaration"):
            key = "format" if schema == ONLINE_PUBLICATION else "publication_schema"
            if mutation == "missing_declaration":
                del e.journal[key]
            else:
                e.journal[key] = "unknown"
        assert await e.memory.consume(ticket, e.journal) == reason
        assert await e.memory.consume(ticket, e.journal) == "obsolete"
        assert (e.gate.started, e.memory.session.tick) == (0, 0)
        await e.memory.close_staging()

    asyncio.run(run())


@pytest.mark.parametrize("schema", SCHEMAS)
def test_default_legacy_is_explicitly_unchanged(schema):
    async def run():
        e = Episode(False)
        e.gate.release.set()
        ticket = e.add()
        attach(e.journal, schema)
        pub(e.journal, schema)[closing_key(schema)] = True
        assert await e.memory.consume(ticket, e.journal) == "committed"
        assert e.memory.session.tick == 1

    asyncio.run(run())


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("terminal", "publication_unavailable"),
        ("terminal_promoted", "publication_state"),
        ("duplicate", "publication_missing"),
        ("wrong_source", "publication_identity"),
        ("audit_error", "publication_unknown"),
    ],
)
def test_paired_v2_terminal_and_binding_are_not_legacy_fallback(mutation, reason):
    async def run():
        e = episode(PAIRED_PUBLICATION, True)
        e.gate.release.set()
        ticket = e.add()
        attach(e.journal, PAIRED_PUBLICATION)
        p = pub(e.journal, PAIRED_PUBLICATION)
        if mutation == "terminal":
            p.update(status="terminal_unpublished", closing=True,
                     terminal_reason="closing", terminal_at=p.pop("published_at"))
        elif mutation == "terminal_promoted":
            # A closing terminal falsified to the published-shaped record
            # must not be admitted, even though its timestamp is plausible.
            p["closing"] = True
        elif mutation == "duplicate":
            e.journal["publications"].append(dict(p))
        elif mutation == "wrong_source":
            p["source"] -= 1
        elif mutation == "audit_error":
            e.journal["publication_audit_error"] = "unknown outcome"
        assert await e.memory.consume(ticket, e.journal) == reason
        assert e.gate.started == 0 and e.memory.session.tick == 0

    asyncio.run(run())


def add_cached_read(e):
    j = e.journal
    original = j["readings"][-1]
    cache = dict(original, seq=3, reason="cache", start=9.2, end=9.4)
    del cache["scores"]
    j["readings"].append(cache)
    j["captures"].append({"seq": 3, "start": 9.1, "end": 9.2})
    j["reads"][-1].update(seq=3, source=2, end=9.5)
    j["actions"][-1]["checks"][-1]["seq"] = 3
    j["receipts"][-1]["start"] = 9.5


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("missing_source", [False, True])
def test_cache_requires_published_original_source(schema, missing_source):
    async def run():
        e = episode(schema, False)
        e.gate.release.set()
        ticket = e.add()
        add_cached_read(e)
        attach(e.journal, schema)
        if missing_source:
            if schema == ONLINE_PUBLICATION:
                del pub(e.journal, schema, 2)["published_at"]
            else:
                e.journal["publications"].remove(pub(e.journal, schema, 2))
        result = await e.memory.consume(ticket, e.journal)
        assert result == ("publication_missing" if missing_source else "committed")
        assert e.memory.session.tick == int(not missing_source)

    asyncio.run(run())


def test_unconsumed_v2_terminal_does_not_make_prior_valid_read_unpublished():
    async def run():
        e = episode(PAIRED_PUBLICATION, True)
        e.gate.release.set()
        ticket = e.add()
        j = e.journal
        original = j["readings"][-1]
        j["readings"].append(dict(original, seq=3, source=3, source_start=9.1,
                                  start=9.2, end=9.3))
        j["captures"].append({"seq": 3, "start": 9.1, "end": 9.2})
        attach(j, PAIRED_PUBLICATION)
        terminal = pub(j, PAIRED_PUBLICATION)
        terminal.update(status="terminal_unpublished", closing=True,
                        terminal_reason="closing", terminal_at=terminal.pop("published_at"))
        # This final reading was never consumed. The previously published
        # receipt can still be valid; this is not a new visibility claim.
        assert await e.memory.consume(ticket, j) == "committed"
        assert e.memory.session.tick == 1

    asyncio.run(run())


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("change", ["closing", "different_valid_stamp", "lost_declaration"])
def test_strict_revalidates_after_physical_candidate(schema, change):
    async def run():
        e = episode(schema, True)
        ticket = e.add()
        j = e.journal
        j["reads"][-1]["end"] += 0.1
        j["receipts"][-1]["start"] += 0.1
        attach(j, schema)
        task = asyncio.create_task(e.memory.consume(ticket, j))
        try:
            await until(lambda: e.gate.started == 1)
            if change == "closing":
                pub(j, schema)[closing_key(schema)] = True
                expected = "publication_state"
            elif change == "different_valid_stamp":
                pub(j, schema)["published_at"] += 0.05
                expected = "changed_publication"
            else:
                del j["format" if schema == ONLINE_PUBLICATION else "publication_schema"]
                expected = "publication_schema"
        finally:
            e.gate.release.set()
        assert await task == expected
        assert e.memory.session.tick == 0 and e.gate.started == 1
        await e.memory.close_staging()

    asyncio.run(run())


@pytest.mark.parametrize("schema", SCHEMAS)
def test_strict_revalidates_waiting_receipt_before_computation(schema):
    async def run():
        e = episode(schema, True)
        first_ticket = e.add()
        attach(e.journal, schema)
        first = asyncio.create_task(e.memory.consume(first_ticket, e.journal))
        await until(lambda: e.gate.started == 1)
        try:
            second_ticket = e.add()
            attach(e.journal, schema)
            second = asyncio.create_task(e.memory.consume(second_ticket, e.journal))
            await until(lambda: e.memory._lane.waiter is not None)
            pub(e.journal, schema)[closing_key(schema)] = True
        finally:
            e.gate.release.set()
        assert await first == "obsolete"
        assert await second == "publication_state"
        assert e.memory.session.tick == 0 and e.gate.started == 1
        await e.memory.close_staging()

    asyncio.run(run())


@pytest.mark.parametrize("schema", SCHEMAS)
def test_cancel_strict_candidate_cannot_publish(schema):
    async def run():
        e = episode(schema, True)
        ticket = e.add()
        attach(e.journal, schema)
        task = asyncio.create_task(e.memory.consume(ticket, e.journal))
        try:
            await until(lambda: e.gate.started == 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            close = asyncio.create_task(e.memory.close_staging())
            await asyncio.sleep(0)
            assert not close.done() and e.gate.live == 1
        finally:
            e.gate.release.set()
        await close
        assert e.memory.session.tick == 0 and e.gate.live == 0

    asyncio.run(run())


def test_unknown_contract_rejected_by_constructor_and_direct_validate():
    e = Episode(False)
    ticket = e.add()
    with pytest.raises(Rejected, match="publication_schema"):
        episode("unknown", False)
    with pytest.raises(Rejected, match="publication_schema"):
        validate(e.journal, ticket, e.now, publication_schema="unknown")


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("invalid_wait", [False, True])
def test_wait_chain_requires_intermediate_publication(schema, invalid_wait):
    async def run():
        e = episode(schema, True)
        e.gate.release.set()
        ticket = e.add()
        j = e.journal
        wait = j["actions"][0]["checks"][0]
        wait.update(at=10, verdict="wait", raw=[0, 1, 0])
        del wait["mismatch"]
        j["actions"][0]["checks"].append(
            {"seq": 3, "at": 11, "verdict": "accept", "raw": [1, 0, 0], "mismatch": 0}
        )
        original = j["readings"][-1]
        j["readings"].append(dict(original, seq=3, source=3, source_start=10.1,
                                  start=10.2, end=10.3))
        j["captures"].append({"seq": 3, "start": 10.1, "end": 10.2})
        j["reads"].append(dict(j["reads"][-1], seq=3, source=3, min_seq=2,
                               start=10, end=10.4))
        j["receipts"][0].update(start=10.5, end=10.6)
        attach(j, schema)
        if invalid_wait:
            pub(j, schema, 2)[closing_key(schema)] = True
        decision = await e.memory.consume(ticket, j)
        assert decision == ("publication_state" if invalid_wait else "committed")
        assert e.memory.session.tick == int(not invalid_wait)
        await e.memory.close_staging()

    asyncio.run(run())


@pytest.mark.parametrize("schema", SCHEMAS)
def test_initial_missing_publication_cannot_heal_while_lane_is_busy(schema):
    async def run():
        e = episode(schema, True)
        first_ticket = e.add()
        attach(e.journal, schema)
        first = asyncio.create_task(e.memory.consume(first_ticket, e.journal))
        await until(lambda: e.gate.started == 1)
        try:
            second_ticket = e.add()
            attach(e.journal, schema)
            if schema == ONLINE_PUBLICATION:
                stamp = pub(e.journal, schema).pop("published_at")
            else:
                stamp = e.journal["publications"].pop()
            assert await e.memory.consume(second_ticket, e.journal) == "publication_missing"
            if schema == ONLINE_PUBLICATION:
                pub(e.journal, schema)["published_at"] = stamp
            else:
                e.journal["publications"].append(stamp)
            assert await e.memory.consume(second_ticket, e.journal) == "obsolete"
        finally:
            e.gate.release.set()
        assert await first == "obsolete"
        assert e.gate.started == 1 and e.memory.session.tick == 0
        await e.memory.close_staging()

    asyncio.run(run())


@pytest.mark.parametrize("during_candidate", [False, True])
@pytest.mark.parametrize("closing_at", [8.95, 9.15])
def test_inline_reliable_closing_edge_not_guessed_and_rechecked(
    during_candidate, closing_at
):
    async def run():
        e = episode(ONLINE_PUBLICATION, True)
        ticket = e.add()
        j = e.journal
        attach(j, ONLINE_PUBLICATION)
        lifecycle = {"closing_at": closing_at, "drained_at": 10,
                         "generation": 1, "latest": 2, "unpublished": []}
        if not during_candidate:
            j["producer_end"] = lifecycle
            e.gate.release.set()
            result = await e.memory.consume(ticket, j)
        else:
            task = asyncio.create_task(e.memory.consume(ticket, j))
            try:
                await until(lambda: e.gate.started == 1)
                j["producer_end"] = lifecycle
            finally:
                e.gate.release.set()
            result = await task
        valid = closing_at >= j["reads"][-1]["end"]
        assert result == ("committed" if valid else "publication_state")
        assert e.memory.session.tick == int(valid)
        await e.memory.close_staging()

    asyncio.run(run())


def test_inline_partial_lifecycle_outcome_rejected():
    async def run():
        e = episode(ONLINE_PUBLICATION, False)
        e.gate.release.set()
        ticket = e.add()
        attach(e.journal, ONLINE_PUBLICATION)
        e.journal["producer_end"] = {"closing_at": 9.5}
        assert await e.memory.consume(ticket, e.journal) == "publication_lifecycle"
        assert e.gate.started == 0

    asyncio.run(run())


@pytest.mark.parametrize("during_candidate", [False, True])
@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("latest", "publication_lifecycle"),
        ("discarded", "publication_lifecycle"),
        ("both", "publication_lifecycle"),
        ("generation", "publication_state"),
    ],
)
def test_inline_final_disposition_cannot_contradict_consumed_publication(
    during_candidate, change, expected
):
    async def run():
        e = episode(ONLINE_PUBLICATION, True)
        ticket = e.add()
        j = e.journal
        attach(j, ONLINE_PUBLICATION)
        lifecycle = {
            "closing_at": j["reads"][-1]["end"] + 0.05,
            "drained_at": e.now, "generation": 1, "latest": 2, "unpublished": [],
        }
        if change in ("latest", "both"):
            lifecycle["latest"] = 1
        if change in ("discarded", "both"):
            lifecycle["unpublished"] = [j["reads"][-1]["seq"]]
        if change == "generation":
            lifecycle["generation"] = 0
        if not during_candidate:
            j["producer_end"] = lifecycle
            e.gate.release.set()
            result = await e.memory.consume(ticket, j)
        else:
            task = asyncio.create_task(e.memory.consume(ticket, j))
            try:
                await until(lambda: e.gate.started == 1)
                j["producer_end"] = lifecycle
            finally:
                e.gate.release.set()
            result = await task
        assert result == expected
        assert e.memory.session.tick == 0
        assert e.gate.started == int(during_candidate)
        await e.memory.close_staging()

    asyncio.run(run())


@pytest.mark.parametrize("discarded", [False, True])
def test_inline_final_summary_allows_prior_published_read(discarded):
    async def run():
        e = episode(ONLINE_PUBLICATION, True)
        e.gate.release.set()
        ticket = e.add()
        j = e.journal
        original = j["readings"][-1]
        j["readings"].append(dict(original, seq=3, source=3, source_start=9.1,
                                  start=9.2, end=9.4))
        j["captures"].append({"seq": 3, "start": 9.1, "end": 9.2})
        attach(j, ONLINE_PUBLICATION)
        if discarded:
            # Real lifecycle format: the final completed, never published
            # reading has no signal fields and appears only in unpublished.
            terminal = j["readings"][-1]
            for key in ("published_at", "signal_generation", "signal_closing"):
                del terminal[key]
        j["producer_end"] = {
            "closing_at": 9.3 if discarded else 9.5,
            "drained_at": 10, "generation": 1,
            "latest": 2 if discarded else 3,
            "unpublished": [3] if discarded else [],
        }
        assert await e.memory.consume(ticket, j) == "committed"
        assert e.memory.session.tick == 1
        await e.memory.close_staging()

    asyncio.run(run())


def test_inline_final_disposition_cannot_relabel_cache_source_unpublished():
    async def run():
        e = episode(ONLINE_PUBLICATION, False)
        e.gate.release.set()
        ticket = e.add()
        add_cached_read(e)
        attach(e.journal, ONLINE_PUBLICATION)
        e.journal["producer_end"] = {
            "closing_at": 9.6, "drained_at": 10, "generation": 1, "latest": 3, "unpublished": [2],
        }
        assert await e.memory.consume(ticket, e.journal) == "publication_lifecycle"
        assert e.memory.session.tick == 0 and e.gate.started == 0

    asyncio.run(run())


def test_paired_v2_rejects_conflicting_online_format_declaration():
    async def run():
        e = episode(PAIRED_PUBLICATION, True)
        e.gate.release.set()
        ticket = e.add()
        attach(e.journal, PAIRED_PUBLICATION)
        e.journal["format"] = ONLINE_PUBLICATION
        assert await e.memory.consume(ticket, e.journal) == "publication_schema"
        assert e.memory.session.tick == 0 and e.gate.started == 0

    asyncio.run(run())


def prefetch_wait(e, case):
    """Synthetic full interval chain: the next encode may precede WAIT completion."""
    j = e.journal
    wait = j["actions"][0]["checks"][0]
    wait.update(at=10, verdict="wait", raw=[0, 1, 0])
    del wait["mismatch"]
    j["reads"][-1]["end"] = 9.9
    src = 5 if case == "jump_generation" else 3
    generation = 2 if case == "jump_generation" else 1
    source_start, capture_end = 9.65, 9.8
    entry, start, end = 9.8, 9.85, 9.95
    if case in ("reversed", "cache_reversed"):
        source_start, capture_end = 9.1, 9.2
        entry, start, end = 9.2, 9.2, 9.3
    elif case == "entry_reversed":
        entry = 9.7
    elif case == "tie":
        source_start, capture_end = 9.7, 9.8
        entry = start = end = 9.8
    original = dict(
        j["readings"][-1], seq=src, source=src, source_start=source_start,
        start=start, end=end, entry=entry, generation=generation,
    )
    j["readings"].append(original)
    j["captures"].append({"seq": src, "start": source_start, "end": capture_end})
    seq = src
    if case.startswith("cache_"):
        seq = src + 1
        entry = 9.9 if case == "cache_entry_reversed" else 9.97
        cached = dict(original, seq=seq, reason="cache", entry=entry,
                      start=10, end=10.1)
        del cached["scores"]
        j["readings"].append(cached)
        j["captures"].append({"seq": seq, "start": 9.97, "end": 10})
    j["reads"].append(dict(j["reads"][-1], seq=seq, source=src, min_seq=2,
                           start=10, end=10.4, generation=generation))
    j["actions"][0]["checks"].append(
        {"seq": seq, "at": 11, "verdict": "accept", "raw": [1, 0, 0], "mismatch": 0}
    )
    j["receipts"][0].update(start=10.5, end=10.6)


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize(
    ("case", "valid"),
    [
        ("reversed", False),
        ("entry_reversed", False),
        ("prefetch", True),
        ("tie", True),
        ("jump_generation", True),
        ("cache_reversed", False),
        ("cache_entry_reversed", False),
        ("cache_ordered", True),
    ],
)
def test_consumed_publications_follow_same_producer_order(schema, bounded, case, valid):
    async def run():
        e = episode(schema, bounded)
        e.gate.release.set()
        ticket = e.add()
        prefetch_wait(e, case)
        attach(e.journal, schema)
        pub(e.journal, schema, 2)["published_at"] = 9.8
        result = await e.memory.consume(ticket, e.journal)
        assert result == ("committed" if valid else "publication_order")
        assert e.memory.session.tick == int(valid)
        assert e.gate.started == int(valid)
        await e.memory.close_staging()

    asyncio.run(run())


@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("conflict", ["producer_end", "inline_closing", "inline_stamp"])
def test_paired_v2_rejects_inline_evidence_fields(bounded, conflict):
    async def run():
        e = episode(PAIRED_PUBLICATION, bounded)
        e.gate.release.set()
        ticket = e.add()
        j = e.journal
        attach(j, PAIRED_PUBLICATION)
        if conflict == "producer_end":
            j["producer_end"] = {"latest": 1, "unpublished": [2]}
        elif conflict == "inline_closing":
            j["readings"][-1]["signal_closing"] = True
        else:
            # Even apparently consistent inline metadata is the wrong schema.
            j["readings"][-1]["published_at"] = j["readings"][-1]["end"]
        assert await e.memory.consume(ticket, j) == "publication_schema"
        assert e.memory.session.tick == 0 and e.gate.started == 0

    asyncio.run(run())


def lifecycle_for(e):
    return {"closing_at": e.journal["reads"][-1]["end"] + 0.05,
                "drained_at": e.now, "generation": e.journal["reads"][-1]["generation"],
                "latest": e.journal["readings"][-1]["seq"], "unpublished": []}


@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("change", ["delete", "drain_time", "latest", "discarded"])
def test_observed_online_terminal_summary_is_immutable_until_commit(bounded, change):
    async def run():
        e = episode(ONLINE_PUBLICATION, bounded)
        ticket = e.add()
        j = e.journal
        attach(j, ONLINE_PUBLICATION)
        j["producer_end"] = lifecycle_for(e)
        task = asyncio.create_task(e.memory.consume(ticket, j))
        try:
            await until(lambda: e.gate.started == 1)
            if change == "delete":
                del j["producer_end"]
            elif change == "drain_time":
                j["producer_end"]["drained_at"] += 0.05
            elif change == "latest":
                j["producer_end"]["latest"] += 1
            else:
                j["producer_end"]["unpublished"].append(3)
        finally:
            e.gate.release.set()
        assert await task == "changed_lifecycle"
        assert e.memory.session.tick == 0 and e.gate.started == 1
        await e.memory.close_staging()

    asyncio.run(run())


def test_online_lifecycle_first_seen_on_admission_cannot_disappear_afterwards():
    import threading

    import torch

    class TwoBarriers:
        def __init__(self):
            self.release = [threading.Event(), threading.Event()]
            self.lock = threading.Lock()
            self.started = 0

        def __call__(self, scores):
            with self.lock:
                index = self.started
                self.started += 1
            assert self.release[index].wait(5), "synthetic candidate barrier"
            return torch.tensor([0.0, 1.0])

    async def run():
        gate = TwoBarriers()
        e = Episode(True, gate, memory_type=partial(
            VerifiedMemory, publication_schema=ONLINE_PUBLICATION
        ))
        j = e.journal
        first_ticket = e.add()
        attach(j, ONLINE_PUBLICATION)
        first = asyncio.create_task(e.memory.consume(first_ticket, j))
        await until(lambda: gate.started == 1)
        try:
            second_ticket = e.add()
            attach(j, ONLINE_PUBLICATION)
            second = asyncio.create_task(e.memory.consume(second_ticket, j))
            await until(lambda: e.memory._lane.waiter is not None)
            # Valid first arrival during the bounded wait, observed on admission.
            j["producer_end"] = lifecycle_for(e)
            gate.release[0].set()
            await until(lambda: gate.started == 2)
            del j["producer_end"]
        finally:
            for event in gate.release:
                event.set()
        assert await first == "obsolete"
        assert await second == "changed_lifecycle"
        assert e.memory.session.tick == 0
        await e.memory.close_staging()

    asyncio.run(run())


def test_legacy_default_does_not_enable_chain_publication_validation():
    async def run():
        e = Episode(False)
        e.gate.release.set()
        ticket = e.add()
        prefetch_wait(e, "reversed")
        attach(e.journal, ONLINE_PUBLICATION)
        pub(e.journal, ONLINE_PUBLICATION, 2)["published_at"] = 9.8
        assert await e.memory.consume(ticket, e.journal) == "committed"

    asyncio.run(run())


def identified_prefetch(e, schema):
    """Frame 3 enters while WAIT is pending. Pacing replaces it with frame 5."""
    ticket = e.add()
    prefetch_wait(e, "jump_generation")
    j = e.journal
    j["captures"][-1:-1] = [
        {"seq": 3, "start": 9.4, "end": 9.5},
        {"seq": 4, "start": 9.55, "end": 9.6},
    ]
    for row in j["readings"]:
        row.update(entry_seq=row["seq"], entry=row.get("entry", row["start"]))
    j["readings"][-1]["entry_seq"] = 3
    attach(j, schema)
    pub(j, schema, 2)["published_at"] = 9.8
    return ticket


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize(
    "case",
    ["valid", "future", "reused", "boolean", "missing_id", "missing_time",
     "pending", "missing_frame", "duplicate_frame", "skipped_reading"],
)
def test_identified_entry_binds_the_frame_at_entry(schema, bounded, case):
    async def run():
        e = episode(schema, bounded)
        e.gate.release.set()
        ticket = identified_prefetch(e, schema)
        j = e.journal
        row = j["readings"][-1]
        if case == "future":
            row["entry_seq"] = 6
            j["captures"].append({"seq": 6, "start": 10, "end": 10.1})
        elif case == "reused":
            row["entry_seq"] = 2
        elif case == "boolean":
            j["readings"][0]["entry_seq"] = True
        elif case == "missing_id":
            del row["entry_seq"]
        elif case == "missing_time":
            del row["entry"]
        elif case == "pending":
            row["entry_seq"] = 5
            j["captures"][-1]["end"] = 9.83
        elif case == "missing_frame":
            del j["captures"][2]
        elif case == "duplicate_frame":
            j["captures"].append(j["captures"][2].copy())
        elif case == "skipped_reading":
            j["readings"].insert(-1, dict(row, seq=3, source=3))
        # Legacy consumers still use their original observation contract.
        assert validate(j, ticket, e.now).shape
        result = await e.memory.consume(ticket, j)
        valid = case == "valid"
        assert result == ("committed" if valid else "publication_entry")
        assert e.gate.started == e.memory.session.tick == int(valid)
        await e.memory.close_staging()

    asyncio.run(run())


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("target", ["source", "cache", "valid"])
def test_identified_cache_binds_both_entry_frames(schema, bounded, target):
    async def run():
        e = episode(schema, bounded)
        e.gate.release.set()
        ticket = e.add()
        prefetch_wait(e, "cache_ordered")
        j = e.journal
        for row in j["readings"]:
            row.update(entry_seq=row["seq"], entry=row["start"])
        if target == "source":
            j["readings"][-2]["entry_seq"] = 2
        elif target == "cache":
            j["readings"][-1]["entry_seq"] = 3
        attach(j, schema)
        result = await e.memory.consume(ticket, j)
        valid = target == "valid"
        assert result == ("committed" if valid else "publication_entry")
        assert e.gate.started == e.memory.session.tick == int(valid)
        await e.memory.close_staging()

    asyncio.run(run())


@pytest.mark.parametrize("schema", SCHEMAS)
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("change", ["id", "capture_end"])
def test_entry_cannot_be_rebound_during_inference(schema, bounded, change):
    async def run():
        e = episode(schema, bounded)
        ticket = identified_prefetch(e, schema)
        j = e.journal
        task = asyncio.create_task(e.memory.consume(ticket, j))
        try:
            await until(lambda: e.gate.started == 1)
            if change == "id":
                j["readings"][-1]["entry_seq"] = 4
            else:
                j["captures"][2]["end"] = 9.51
            # Either snapshot in isolation is possible. The binding changed.
            assert validate(j, ticket, e.now, publication_schema=schema).shape
        finally:
            e.gate.release.set()
        assert await task == "changed_publication"
        assert e.memory.session.tick == 0
        await e.memory.close_staging()

    asyncio.run(run())
