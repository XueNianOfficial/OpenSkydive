"""Language transport contracts. CPU fakes never execute browser actions."""

import asyncio
from copy import deepcopy
from types import SimpleNamespace

import pytest

from openskydive.duplex.streams import Mode
from openskydive.paired.archive import archived
from openskydive.paired.audit import verify_trial
from openskydive.paired.bridge import MeasuredPipeline, ScheduledEyes
from openskydive.paired.protocol import PROTOCOLS, SHARED, TASKS, shared_steps
from openskydive.paired.record import Journal
from openskydive.paired.sensitivity import sensitivity
from openskydive.relay.runtime import MODES, Request


def decode(arm, text, raw, n=8, cancel=False):
    async def run():
        journal = Journal()
        eyes = ScheduledEyes(None, None, Mode(), journal=journal)
        eyes.protocol = arm
        req = Request(1, text)

        def generate(prompt, limit, hook, cancelled):
            if arm in ("symbolic", "complete"):
                assert limit == 96 and hook is None
            if hook is not None:
                hook(raw)
            if cancel:
                req.cancel.set()
            return raw, n

        qwen = SimpleNamespace(
            tok=SimpleNamespace(
                apply_chat_template=lambda messages, **kw: messages[-1]["content"]
            ),
            generate_stream_json=generate,
        )
        pipe = MeasuredPipeline(
            qwen, eyes, None, MODES["parallel" if arm == "prefix" else "buffered"]
        )
        await pipe.language(req, req.text, asyncio.Queue())
        assert not eyes.llm_active.is_set() and not pipe.language_lock.locked()
        return req, journal

    return asyncio.run(run())


def test_protocol_cases_use_only_the_shared_navigation_vocabulary():
    assert len(PROTOCOLS) == 4 and len(TASKS) == 16
    assert all(
        not case.note and set(case.visits) <= set(SHARED.values()) for case in TASKS
    )
    assert shared_steps([("open", "mail", "", None, None)]) == "D"
    with pytest.raises(ValueError, match="shared"):
        shared_steps(
            [("open", "mail", "", None, None), ("open", "terminal", "", None, None)]
        )


@pytest.mark.parametrize(
    "arm,raw",
    [
        ("prefix", "邮件|日历"),
        ("buffered", "邮件|日历"),
        ("symbolic", "OPEN:MAIL|OPEN:CALENDAR"),
        ("complete", "PLAN\nOPEN:MAIL|OPEN:CALENDAR\nEND"),
    ],
)
def test_only_prefix_can_release_before_transport_finishes(arm, raw):
    req, journal = decode(arm, "先打开邮件，再打开日历", raw)
    trace = journal.decoding[0]
    assert not req.error and [c for _, c in trace["published"]] == ["D", "E"]
    assert (trace["published"][0][0] < trace["end"]) == (arm == "prefix")
    if journal.bindings:
        assert trace["end"] <= journal.bindings[0]["at"] <= trace["published"][0][0]


@pytest.mark.parametrize(
    "raw,n",
    [
        ("PLAN\nOPEN:MAIL|OPEN:CALENDAR", 7),
        ("PLAN\nOPEN:MAIL|OPEN:CALENDAR\nEND\nOPEN:MAIL", 12),
        ("PLAN\nOPEN:CALENDAR|OPEN:MAIL\nEND", 11),
        ("PLAN\nOPEN:MAIL|OPEN:CALENDAR\nEND", 96),
        ("PLAN\nOPEN:MAIL\nEND", 8),
    ],
)
def test_complete_does_not_leak_invalid_suffix_or_truncation(raw, n):
    req, journal = decode("complete", "先打开邮件，再打开日历", raw, n)
    assert req.error and not journal.decoding[0]["published"]
    assert (
        journal.bindings[0]["status"] == "invalid" and journal.decoding[0]["raw"] == raw
    )


def test_abstention_has_no_phantom_model_invocation_and_cancel_publishes_nothing():
    req, journal = decode("complete", TASKS[5].prompt, "not called")
    assert (
        req.error
        and not journal.decoding
        and journal.bindings[0]["status"] == "abstain"
    )
    req, journal = decode("complete", "打开邮件", "PLAN\nOPEN:MAIL\nEND", cancel=True)
    assert req.cancel.is_set() and not journal.decoding[0]["published"]
    assert journal.bindings[0]["status"] == "cancelled"


def test_legacy_prefix_has_a_real_partial_release_hazard():
    # The failure is an expected property of the baseline, not a live task.
    for arm in ("prefix", "buffered"):
        req, journal = decode(arm, "打开邮件，然后打开日历", "邮件|未知应用")
        assert req.error
        assert bool(journal.decoding[0]["published"]) == (arm == "prefix")


@pytest.fixture(scope="module")
def replayed():
    _, rows, summary = archived("protocol01")
    return {r["run"]: r for r in rows}, summary


def test_preserve_distinct_failures_and_correct_denominators(replayed):
    rows, summary = replayed
    assert len(rows) == 256
    assert rows["r01-c204-complete"]["bindings"][0]["status"] == "ready"
    assert rows["r01-c204-complete"]["opened"] == "ED"
    assert rows["r01-c204-complete"]["task"]["visits"] == "EED"
    assert not rows["r01-c205-complete"]["decoding"]
    assert (
        rows["r01-c206-prefix"]["opened"]
        == rows["r01-c206-buffered"]["opened"]
        == "DIE"
    )
    assert rows["r01-c206-complete"]["opened"] == "E"
    assert summary["paired_all"]["complete_minus_prefix"]["e2e_ms"]["n"] == 64
    assert summary["paired_completed"]["complete_minus_prefix"]["e2e_ms"]["n"] == 52


def test_pressure_sensitivity_pairs_whole_blocks(replayed):
    rows, summary = replayed
    result = sensitivity(list(rows.values()), summary["paired_all"])
    assert list(result["pressure_samples"]) == ["r03-c202-complete"]
    assert result["retained"] == 252 and result["excluded_blocks"] == [[3, 202]]
    assert result["completed_pairs"]["complete_minus_prefix"]["e2e_ms"]["n"] == 51


def test_demand_cannot_start_after_its_first_dispatch(replayed):
    row = deepcopy(replayed[0]["r01-c201-prefix"])
    assert row["demands"][1][0] < row["boundaries"][0]["at"] < 150
    row["demands"][1][0] = 150
    with pytest.raises(ValueError, match="dispatch without current demand"):
        verify_trial(row)


@pytest.mark.parametrize(
    "field", ["binding", "prompt", "publication", "early", "cuda", "demands", "cancel"]
)
def test_reject_tampered_transport_and_consumption(replayed, field):
    source = {"cancel": "r01-c213-complete", "early": "r01-c206-prefix"}.get(
        field, "r01-c204-complete"
    )
    row = deepcopy(replayed[0][source])
    trace = row["decoding"][0]
    if field == "binding":
        row["bindings"][0]["steps"].reverse()
    elif field == "prompt":
        trace["prompt"] = trace["prompt"] + "."
    elif field == "publication":
        trace["published"][0][0] = trace["end"] - 1
    elif field == "early":
        trace["published"][0][0] = trace["prefixes"][0][0] + 0.01
    elif field == "cuda":
        row["timings"]["qwen"].pop()
    elif field == "demands":
        row["demands"][1][2] = "I"
    else:
        row["bindings"][0]["raw"] = "PLAN\nOPEN:MAIL\nEND"
    with pytest.raises(ValueError):
        verify_trial(row)
