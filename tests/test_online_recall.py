"""Recompute the isolated browser memory evidence, then challenge individual joins."""

import asyncio
import threading
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from openskydive.online import CONDITIONS, SEED, schedule
from openskydive.online.actor import ObservedMemory, drain, interrupt_comparison
from openskydive.online.archive import archived, check
from openskydive.online.audit import check_trace, revision_hit
from openskydive.online.diagnostics import report
from openskydive.online.replay import review
from openskydive.online.run import order
from openskydive.online.score import same_image
from openskydive.paired.publication import Publication, verify_publications


@pytest.fixture(scope="module")
def pilot():
    return archived("memory02")


def test_distinct_layouts_and_order():
    jobs = order(8, 2)
    assert {item["seed"] for item in jobs} == set(range(SEED + 2, SEED + 10))
    for i, (x, y) in enumerate(zip(jobs[::2], jobs[1::2], strict=True)):
        assert x == schedule(4 + 2 * i + i % 2)
        assert x["jobs"] == y["jobs"] and x["work"] == y["work"]
        assert x["backup"] != y["backup"]
        assert {j["condition"] for j in x["jobs"]} == set(CONDITIONS)
        assert all(
            j["foreground"] not in (x["work"], x["backup"], y["backup"])
            for j in x["jobs"]
        )


def test_pilot_missing_publication_is_not_recovered_from_prediction_end():
    m, rows, s = archived("memory01")
    assert s["ms"]["capture_to_publication"]["n"] == 0
    assert not m["manifest"].get("publication")
    assert s["clicks"] == s["queries"] == 40
    rows[0]["readings"][0]["published_at"] = rows[0]["readings"][0]["end"]
    with pytest.raises(ValueError, match="unexpected publication"):
        check(m, rows)


def test_live_and_shadow_results_are_separate():
    m, rows, s = archived("memory03")
    assert m["postflight"]["torch_cuda_initialized"] is False
    assert s["clicks"] == s["queries"] == 352
    assert s["passed"] == s["sessions"] == 16
    assert s["deliveries"] == {"committed": 32, "not_accepted": 32, "obsolete": 96}
    assert s["attempts"] == {"ready": 688, "obsolete": 32, "changed_view": 16}
    assert s["injections"] == 112 and s["rejected_in_flight"] == 16
    assert s["paired_backup"] == s["same_rgb_and_command"] == 52
    assert s["proposals"]["delta"] == s["proposals"]["dictionary"]
    assert s["proposals"]["frame"]["matched_both"] == 0
    assert s["proposals"]["terminal_only"]["correct"] == 228
    assert s["proposals"]["no_replacements"]["correct"] == 234
    assert s["ms"]["initial_query_to_first_issue"]["under_30_ms"] == 52
    assert s["ms"]["initial_query_to_verified_open"]["under_30_ms"] == 0
    assert all(r["ticks"] == 57 for r in rows)
    assert all(revision_hit(r, t) for r in rows for t in r["transactions"])
    result = report(rows, s)
    assert result["all"]["ms"] == s["ms"]
    assert result["predictions"] == result["published"] == 5437
    assert result["drained_unpublished"] is None
    assert result["wait_checks"] == 252
    assert result["commits_ms"][0]["run"] == "s008"
    assert result["commits_ms"][0]["candidate"] > 160
    for arm, roles in result["by_role"].items():
        assert sum(d["queries"] for d in roles.values()) == 352
        assert (
            sum(d["correct"] for d in roles.values()) == s["proposals"][arm]["correct"]
        )
    assert result["first_half"]["ms"]["reader_forward"]["p50_p95"] == [26.676, 28.417]
    assert result["second_half"]["ms"]["reader_forward"]["p50_p95"] == [10.487, 13.908]


@pytest.fixture(scope="module")
def s004():
    _, rows, _ = archived("memory03")
    return next(r for r in rows if r["run"] == "s004")


@pytest.mark.parametrize(
    "change", ["ignored", "extra", "corrupt", "redirected", "move_save"]
)
def test_event_semantics_with_both_copies_changed(s004, change):
    row = deepcopy(s004)
    outcomes = row["outcomes"]
    refused = next(
        i for i, tx in enumerate(row["transactions"]) if tx["condition"] == "refuse"
    )
    corrupt = next(
        i for i, tx in enumerate(row["transactions"]) if tx["condition"] == "corrupt"
    )
    if change == "ignored":
        outcomes[refused]["events"][0]["outcome"] = "ignored"
    elif change == "extra":
        outcomes[refused]["events"][0]["truncated"] = True
    elif change == "corrupt":
        outcomes[corrupt]["events"][0]["truncated"] = 1
    elif change == "redirected":
        outcomes[0]["queries"][0]["events"][0]["redirected"] = "B"
    else:
        outcomes[1]["saves"].insert(0, outcomes[0]["saves"].pop())
    row["received"] = [
        e for out in outcomes for part in (out, *out["queries"]) for e in part["events"]
    ]
    with pytest.raises(
        ValueError, match="browser save event|navigation browser window"
    ):
        check_trace(row, row["schedule"])


@pytest.mark.parametrize(
    "change",
    ["early", "late", "retry", "save_before_select", "after_expect", "duplicate"],
)
def test_ready_attempt_belongs_to_decision_interval(s004, change):
    r = deepcopy(s004)
    q = next(q for q in r["queries"] if q["version"] == 11)
    cmd = r["commands"][q["command"]]
    a, b = [a for a in r["attempts"] if a["current"] == 11]
    act = r["actions"][q["first_action"]]
    save = next(t for t in r["attempts"] if t["kind"] == "save")
    if change == "early":
        a["at"] = (cmd["end"] + cmd["start"]) / 2
    elif change == "late":
        a["at"] = (q["ready"] + act["issue"]) / 2
    elif change == "retry":
        b["at"] = act["checks"][-1]["at"] - 0.001
    elif change == "save_before_select":
        save["at"] = next(t for t in r["commands"] if t["purpose"] == "select")["start"]
    elif change == "after_expect":
        save["at"] = r["actions"][0]["expected_at"]
    else:
        r["attempts"].insert(r["attempts"].index(a), a.copy())
    with pytest.raises(ValueError, match="dispatch attempt"):
        check_trace(r, r["schedule"])


def test_pair_requires_identical_encoded_image_and_event(pilot):
    _, records, s = pilot
    rows = deepcopy(records)
    pair = s["pairs"][0]
    row = rows[0]
    q = row["queries"][2 * pair["job"]]
    c = row["commands"][q["command"]]
    reading = next(o for o in row["readings"] if o["seq"] == c["seq"])
    f = row["captures"][reading["source"] - 1]
    original = f["rgb"]
    f["rgb"] = "a" * 64
    assert not same_image(rows, s["runs"])[0]["same_command_and_rgb"]
    f["rgb"] = original
    c["event"] += 1
    assert not same_image(rows, s["runs"])[0]["same_command_and_rgb"]


def test_viewer_exposes_worker_ordering_and_real_input(pilot):
    _, rows, s = pilot
    replay = review(rows[0], s)
    assert len(replay["jobs"]) == 11
    for job in replay["jobs"]:
        assert len(job["shadow"]) == 8
        assert len(job["decisions"]) == 2
        assert job["proposals"]["delta"] == job["targets"]
        times = [e["at"] for e in job["events"]]
        assert times == sorted(times)
        if job["condition"] in ("candidate", "in_comparison"):
            kinds = [e["kind"] for e in job["events"]]
            assert (
                kinds.index("worker") < kinds.index("revision") < kinds.index("block")
            )
        if job["condition"] == "before_issue":
            assert not job["outcome"]["events"]


@pytest.mark.parametrize(
    "change", ["cuda", "published", "order", "offset", "missing", "comparison"]
)
def test_reject_false_provenance(pilot, change):
    m, rows, _ = deepcopy(pilot)
    if change == "cuda":
        m["postflight"]["torch_cuda_initialized"] = True
    elif change == "published":
        m["manifest"]["publication"] = False
    elif change == "order":
        rows.reverse()
    elif change == "offset":
        m["manifest"]["offset"] += 1
    elif change == "missing":
        rows.pop()
    else:
        m["manifest"]["comparison"] = False
    with pytest.raises(ValueError):
        check(m, rows)


@pytest.mark.parametrize(
    "change",
    [
        "cpu_count",
        "cpu_end",
        "old_source",
        "stale_request",
        "bad_gate",
        "revive",
        "duplicate",
        "redelivery",
        "inflight",
        "candidate_time",
        "candidate_inf",
        "guard",
        "check",
        "check_start",
        "compare",
        "compare_extra",
        "proposal",
        "logits",
        "shadow",
        "wait",
        "event",
        "open",
        "window",
        "block",
        "generation",
        "settled",
        "untracked",
        "unexpected_language",
        "hash",
    ],
)
def test_tampered_live_trace_rejected(pilot, change):
    m, rows, _ = pilot
    r = deepcopy(rows[0])
    tx = {t["condition"]: t for t in r["transactions"]}
    d = tx["candidate"]["delivery"]
    a = r["actions"][tx["in_comparison"]["ordinal"]]
    if change == "cpu_count":
        r["timings"]["cpu_reader"].pop()
    elif change == "cpu_end":
        r["timings"]["cpu_reader"][0]["end"] = r["end"]
    elif change == "old_source":
        r["reads"][-1]["source"] -= 1
    elif change == "stale_request":
        r["requests"][0]["invalidated_at"] = None
    elif change == "bad_gate":
        d["gate_logits"] = [1, -1]
    elif change == "revive":
        d["result"] = "committed"
    elif change == "duplicate":
        d["duplicate"] = "committed"
    elif change == "redelivery":
        d["redelivery"]["ordinal"] += 1
    elif change == "inflight":
        d["in_flight_duplicate"]["at"] = d["computed"] - 0.05
    elif change == "candidate_time":
        d["worker_end"] = d["end"] + 1
    elif change == "candidate_inf":
        d["candidate_logits"][0] = float("inf")
    elif change == "guard":
        r["actions"][tx["before_enter"]["ordinal"]]["guards"][-1][1] = True
    elif change == "check":
        a["checks"][-1]["mismatch"] = 1
    elif change == "check_start":
        first, second = r["actions"][tx["delay"]["ordinal"]]["checks"][:2]
        next(rd for rd in r["reads"] if rd["seq"] == second["seq"])["start"] = (
            first["at"] - 0.1
        )
    elif change == "compare":
        a["checks"][-1]["comparison"]["logit"] += 10
    elif change == "compare_extra":
        r["actions"][tx["clean"]["ordinal"]]["checks"][-1]["comparison"] = {}
    elif change == "proposal":
        r["queries"][2]["proposal"] += 1
    elif change == "logits":
        r["commands"][0]["logits"][0] = float("nan")
    elif change == "shadow":
        r["shadow"]["delta"][0]["logits"][1] -= 1
    elif change == "wait":
        r["shadow"]["gru"].pop()
    elif change == "event":
        r["received"].pop()
    elif change == "open":
        r["outcomes"][0]["queries"][0]["opens"] = []
    elif change == "window":
        r["received"][1]["window"] = r["outcomes"][0]["queries"][0]["events"][0][
            "window"
        ] = "!"
    elif change == "block":
        r["attempts"] = [e for e in r["attempts"] if e["reason"] != "changed_view"]
    elif change == "generation":
        next(e for e in r["attempts"] if e["reason"] == "changed_view")[
            "generation"
        ] += 100
    elif change == "settled":
        r["outcomes"][0]["settled"] = 0
    elif change == "untracked":
        r["attempts"].pop()
    elif change == "unexpected_language":
        r["decoding"].append({})
    else:
        r["captures"][0]["rgb"] = "../not-a-key"
    with pytest.raises(ValueError):
        check_trace(r, m["manifest"]["order"][0])


def test_publication_and_passive_read_are_distinct():
    async def scenario():
        journal = SimpleNamespace(readings=[], at=iter([3, 4]).__next__)
        eyes = SimpleNamespace(worker=None, latest=None, journal=journal)
        signal = Publication(eyes, passive=True)
        watcher = asyncio.create_task(signal.watch())
        signal.set()
        eyes.latest = SimpleNamespace(frame=SimpleNamespace(seq=1))
        journal.readings.append({"seq": 1, "start": 1, "end": 2})
        signal.set()
        signal.set()
        signal.finish()
        await asyncio.wait_for(watcher, 1)
        assert journal.readings[0]["published_at"] == 3
        assert journal.readings[0]["observed_at"] == 4
        row = {
            "readings": journal.readings,
            "reads": [{"seq": 1, "end": 5}],
            "rejects": [],
        }
        verify_publications(row, passive=True)
        row["reads"][0]["end"] = 2
        with pytest.raises(ValueError, match="read before publication"):
            verify_publications(row, passive=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("crash", [False, True])
def test_repeated_cancellation_drains_real_thread_and_disarms_once(crash):
    async def scenario():
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()
        done = threading.Event()
        invalidated = []

        def work():
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(4)
            done.set()
            if crash:
                raise RuntimeError("physical failure")

        task = asyncio.create_task(asyncio.to_thread(work))
        owner = asyncio.create_task(
            drain(task, invalidate=lambda: invalidated.append(True))
        )
        try:
            await asyncio.wait_for(entered.wait(), 2)
            for n in range(3):
                owner.cancel(f"cancel-{n}")
                await asyncio.sleep(0)
                assert not owner.done() and not done.is_set()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError, match="cancel-0") as info:
            await owner
        assert done.is_set() and task.done() and invalidated == [True]
        assert isinstance(info.value.__cause__, RuntimeError) == crash

    asyncio.run(scenario())


def test_comparison_hook_is_removed_on_revision_failure():
    async def scenario():
        net = torch.nn.Identity()
        order = []

        def revise():
            order.append("revised")
            raise RuntimeError("aborted")

        with pytest.raises(RuntimeError, match="aborted"):
            await interrupt_comparison(
                net,
                lambda: net(torch.ones(1)),
                revise,
                lambda: order.append("forward"),
                {},
            )
        net(torch.ones(1))
        assert order == ["forward", "revised", "forward"]

    asyncio.run(scenario())


@pytest.mark.parametrize("crash", [False, True])
@pytest.mark.parametrize("condition", ["clean", "candidate"])
def test_aborted_delivery_drains_before_removing_hooks_or_reusing_state(
    pilot, crash, condition
):
    """Real consume and terminal evidence, blocked CPU test modules."""

    async def scenario():
        row = pilot[1][0]
        tx = next(t for t in row["transactions"] if t["condition"] == "clean")
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()
        ended = threading.Event()

        class Gate(torch.nn.Module):
            def forward(self, x):
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(4)
                ended.set()
                if crash:
                    raise RuntimeError("gate worker failed")
                return torch.tensor([-1.0, 1.0])

        class Policy(torch.nn.Module):
            def forward(self, x, state):
                return torch.zeros(1, 1, 13), torch.ones(1)

        nets = {"gate": Gate(), "delta": Policy()}
        memory = ObservedMemory(
            row["run"], SimpleNamespace(nets=nets), lambda: tx["delivery"]["start"]
        )
        memory.submit(tx["version"])
        ticket = memory.expect(tx["version"], tx["ordinal"], tx["goal"])
        original = memory.session
        assert memory._lane is None
        job = asyncio.create_task(
            memory.delivery(
                ticket, row, condition, lambda: pytest.fail("late revision")
            )
        )
        try:
            await asyncio.wait_for(entered.wait(), 2)
            for i in range(3):
                job.cancel(f"abort {i}")
                await asyncio.sleep(0)
                assert not job.done() and memory.record is not None
                assert memory.version == tx["version"] + 1
                assert memory.session is original and not ended.is_set()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError, match="abort 0") as err:
            await job
        assert isinstance(err.value.__cause__, RuntimeError) == crash
        assert memory.record is None and memory.resume.is_set() and ended.is_set()
        assert not any(n._forward_hooks for n in nets.values())
        assert memory.session is original and original.tick == 0
        assert await memory.consume(ticket, row) == "obsolete"

    asyncio.run(scenario())


def test_unpublished_final_encode_is_distinct_from_waking_waiters():
    async def scenario():
        entered = asyncio.Event()
        release = asyncio.Event()
        journal = SimpleNamespace(readings=[], at=iter([3, 6, 9]).__next__)
        eyes = SimpleNamespace(
            worker=None,
            latest=None,
            journal=journal,
            closing=False,
            _fresh_generation=0,
        )
        signal = Publication(eyes, lifecycle=True, passive=True)

        async def producer():
            journal.readings.append(
                {"seq": 1, "start": 1, "end": 2, "source": 1, "generation": 0}
            )
            eyes.latest = SimpleNamespace(frame=SimpleNamespace(seq=1))
            signal.set()
            entered.set()
            await release.wait()
            journal.readings.append(
                {
                    "seq": 2,
                    "start": 4,
                    "end": 8,
                    "generation": 0,
                    "source": 2,
                    "reason": "normal",
                }
            )
            # New producer drains the physical result but never assigns it to latest.
            signal.set()

        eyes.worker = asyncio.create_task(producer())
        await entered.wait()
        eyes.closing = True
        signal.set()
        with pytest.raises(ValueError, match="drained"):
            signal.finish()
        release.set()
        await eyes.worker
        signal.finish()
        await signal.watch()
        assert journal.producer_end["unpublished"] == [2]
        assert journal.producer_end["latest"] == 1
        assert (
            "published_at" not in journal.readings[1]
            and "observed_at" not in journal.readings[1]
        )
        row = {
            "readings": journal.readings,
            "end": 5,
            "producer_end": journal.producer_end,
            "reads": [{"seq": 1, "source": 1, "generation": 0, "end": 4}],
            "rejects": [],
        }
        verify_publications(row, lifecycle=True, passive=True)
        for mutate in (
            "read",
            "discard",
            "cache",
            "started_late",
            "fake_passive",
            "stale",
            "closing",
            "earlier",
        ):
            changed = deepcopy(row)
            a, b = changed["readings"]
            if mutate == "read":
                changed["reads"][0]["seq"] = 2
            elif mutate == "discard":
                changed["producer_end"]["unpublished"].clear()
            elif mutate == "cache":
                b["reason"] = "cache"
            elif mutate == "started_late":
                b["start"] = 7
            elif mutate == "fake_passive":
                b["observed_at"] = 9
            elif mutate == "stale":
                a["signal_generation"] = changed["producer_end"]["generation"] = 1
            elif mutate == "closing":
                a["signal_closing"] = True
            else:
                a["published_at"] = 1.5
            with pytest.raises(ValueError):
                verify_publications(changed, lifecycle=True, passive=True)

    asyncio.run(scenario())


def test_explicit_lifecycle_is_bound_to_all_sessions():
    meta, rows, summary = archived("memory05")
    assert meta["manifest"]["publication_lifecycle"] is True
    assert summary["clicks"] == summary["queries"] == 44
    for r in rows:
        assert not r["producer_end"]["unpublished"]
        assert all(not o["signal_closing"] for o in r["readings"])
        assert any(o["generation"] != o["signal_generation"] for o in r["readings"])
    meta["manifest"]["publication_lifecycle"] = False
    with pytest.raises(ValueError, match="lifecycle"):
        check(meta, rows)


def test_s024_next_job_waits_for_previous_second_query_to_settle():
    meta, rows, summary = archived("memory06")
    row = next(r for r in rows if r["run"] == "s024")
    second = row["outcomes"][0]["queries"][1]
    version = row["transactions"][1]["version"]
    submitted = row["requests"][version - 1]["submitted_at"]
    assert second["settled"] < submitted < 997.7375
    # The clock can round two sequential operations to the same timestamp.
    second["settled"] = submitted
    assert check(meta, rows) == summary
    # Still before the next pause command, but after submission and observation.
    second["settled"] = 997.7375
    with pytest.raises(ValueError, match="job submitted before preceding settlement"):
        check(meta, rows)


def test_real_reader_drains_at_close_without_fabricated_publication():
    meta, rows, summary = archived("memory07")
    assert summary["clicks"] == summary["queries"] == 44
    assert meta["manifest"]["close_in_reader"] is True
    d = report(rows, summary)
    assert d["predictions"] == 682 and d["published"] == 680
    assert d["drained_unpublished"] == 2 and not d["published_while_closing"]
    for r in rows:
        last = r["readings"][-1]
        assert "published_at" not in last
        assert last["seq"] not in [x["seq"] for x in r["reads"]]
        end = review(r, summary)["shutdown"]
        assert end["discarded"][0]["prediction"] == last
        assert end["discarded"][0]["frame"] == r["captures"][last["seq"] - 1]
        assert end["latest"] < last["seq"]
    corrupt = deepcopy(rows)
    corrupt[0]["close_probe"]["released_at"] = corrupt[0]["end"]
    with pytest.raises(ValueError, match="in-flight"):
        check(meta, corrupt)
    corrupt = deepcopy(rows)
    r = corrupt[0]
    last = r["readings"][-1]
    last.update(
        published_at=last["end"],
        signal_closing=True,
        signal_generation=r["producer_end"]["generation"],
    )
    r["producer_end"].update(latest=last["seq"], unpublished=[])
    with pytest.raises(ValueError, match="signal lifetime"):
        check(meta, corrupt)
    del meta["manifest"]["close_in_reader"]
    with pytest.raises(ValueError, match="probe declaration"):
        check(meta, rows)


@pytest.fixture(scope="module")
def s027():
    return archived("memory07")


@pytest.mark.parametrize(
    "part,i,field,value,reason",
    [
        ("readings", -1, "generation", 147, "generation beyond shutdown"),
        ("readings", -1, "entry_seq", 471, "Reader entry frame"),
        ("readings", -1, "entry_seq", 467, "Reader entry frame"),
        ("commands", 20, "end", 2425.0625, "revision command outside"),
        ("attempts", 36, "at", 7427.3314, "displacement outside"),
        ("attempts", 36, "at", 7451.0512, "displacement outside"),
    ],
)
def test_s027_independent_timing_and_disposition_mutations(
    s027, part, i, field, value, reason
):
    m, rows, _ = deepcopy(s027)
    row = next(r for r in rows if r["run"] == "s027")
    row[part][i][field] = value
    with pytest.raises(ValueError, match=reason):
        check(m, rows)


def test_generation_and_capture_provenance_on_unpublished_result(s027):
    m, rows, _ = deepcopy(s027)
    r = rows[0]
    r["producer_end"]["generation"] += 1
    r["readings"][-1]["generation"] = r["producer_end"]["generation"]
    with pytest.raises(ValueError, match="unexplained generation"):
        check(m, rows)
    m, rows, _ = deepcopy(s027)
    r = rows[0]
    last = r["readings"][-1]
    last["entry"] = r["captures"][last["entry_seq"] - 1]["end"] - 0.0001
    with pytest.raises(ValueError, match="Reader entry frame"):
        check(m, rows)


@pytest.mark.parametrize(
    "key",
    [
        "before_enter",
        "before_wait",
        "after_wait",
        "at_receipt",
        "candidate",
        "in_comparison",
    ],
)
def test_revision_cannot_outlive_synchronous_barrier(s027, key):
    m, rows, _ = deepcopy(s027)
    r = rows[0]
    tx = next(t for t in r["transactions"] if t["condition"] == key)
    a = r["actions"][tx["ordinal"]]
    cmd = next(
        c
        for c in r["commands"]
        if c["version"] == tx["revision"] and c["purpose"] == "revision"
    )
    if key == "before_enter":
        until = a["guards"][1][0]
    elif key in ("before_wait", "after_wait"):
        target = a["checks"][int(key == "after_wait")]["seq"]
        until = next(x["start"] for x in r["reads"] if x["seq"] == target)
    elif key == "in_comparison":
        until = a["checks"][-1]["comparison"]["released_at"]
    else:
        until = tx["delivery"]["worker_end" if key == "candidate" else "start"]
    assert cmd["end"] <= until
    cmd["end"] = until + 0.0001
    with pytest.raises(ValueError, match="revision command outside"):
        check(m, rows)


def test_memory05_s023_synthetic_last_frame_may_drain_but_never_publish_after_close():
    """Replicate the independent review mutation without touching the original archive."""
    meta, rows, _ = archived("memory05")
    r = next(x for x in rows if x["run"] == "s023")
    closing = r["producer_end"]["closing_at"]
    frame = r["captures"][-1]
    assert frame["seq"] == 347 and r["readings"][-1]["seq"] == 346
    frame["end"] = closing - 0.15
    last = deepcopy(r["readings"][-1])
    for key in ("signal_closing", "signal_generation", "published_at"):
        del last[key]
    last.update(
        entry=closing - 0.12,
        entry_seq=347,
        seq=347,
        source=347,
        source_start=frame["start"],
        start=closing - 0.10,
        end=closing + 0.01,
    )
    r["readings"].append(last)
    r["timings"]["cpu_reader"].append({"start": closing - 0.09, "end": closing + 0.005})
    r["producer_end"]["unpublished"] = [347]
    assert check(meta, rows)["clicks"] == 44
    r["producer_end"].update(latest=347, unpublished=[])
    for flag in (True, False):
        last.update(
            published_at=closing + 0.02, signal_closing=flag, signal_generation=155
        )
        with pytest.raises(ValueError, match="signal lifetime"):
            check(meta, rows)
    # Even a timestamp before the boundary cannot excuse a closing signal.
    last.update(end=closing - 0.05, published_at=closing - 0.01, signal_closing=True)
    r["timings"]["cpu_reader"][-1]["end"] = closing - 0.06
    with pytest.raises(ValueError, match="signal lifetime"):
        check(meta, rows)
