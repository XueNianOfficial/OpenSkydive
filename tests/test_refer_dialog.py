"""One-question authorization, timing boundaries, and no access to hypothetical replies."""
from dataclasses import replace
from itertools import product

import pytest

from openskydive.refer.dialog import (
    CONDITIONS, FIRST_LABELS, HORIZON, PERIOD_NS, POLICIES, REPLY_LABELS, OneQuestion, replay,
)


class Forbidden:
    def __getitem__(self, key):
        raise AssertionError(f"Undelivered data accessed: {key}")


def first(raw="unsure", agree=None, elapsed_ns=3 * PERIOD_NS):
    return {"raw": raw, "agree": raw if agree is None else agree, "elapsed_ns": elapsed_ns}


def reply(label="square", elapsed_ns=4 * PERIOD_NS):
    return {"prediction": label, "elapsed_ns": elapsed_ns}


def test_single_question_checks_epoch_and_query_id_at_both_boundaries():
    q = OneQuestion()
    ticket = q.ask()
    stale = replace(ticket, epoch=ticket.epoch - 1)
    wrong = replace(ticket, query_id=ticket.query_id + 1)
    unrelated = OneQuestion().ask()
    assert not q.consume(ticket)
    assert not any(q.receive(k) for k in (wrong, stale, unrelated))
    assert q.receive(ticket)
    assert not q.receive(ticket)
    assert not any(q.consume(k) for k in (stale, wrong, unrelated))
    assert q.consume(ticket)
    assert not q.consume(ticket)
    with pytest.raises(RuntimeError):
        q.ask()
    invalid = OneQuestion()
    ticket = invalid.ask()
    assert invalid.receive(ticket)
    invalid.invalidate()
    assert not invalid.consume(ticket)
    assert not invalid.receive(ticket)


@pytest.mark.parametrize(("policy", "asked", "status", "intent", "tick"), [
    ("reject", False, "not_asked", "unsure", None),
    ("raw_direct", False, "direct", "first", 3),
    ("agree_direct", False, "not_asked", "unsure", None),
    ("always_ask", True, "resolved", "square", 19),
    ("raw_ask", False, "direct", "first", 3),
    ("agree_ask", True, "resolved", "square", 19),
])
def test_paired_paths_do_not_leak_an_unasked_answer(policy, asked, status, intent, tick):
    result = replay(first("first", "unsure"), reply() if asked else Forbidden(), policy)
    assert (result["asked"], result["status"], result["intent"], result["adopted_tick"]) == (
        asked, status, intent, tick)
    assert result["first_tick"] == 3
    assert result["reply_adopted"] is asked
    if asked:
        assert (result["ask_tick"], result["reply_tick"], result["reply_ready_tick"]) == (3, 15, 19)
    else:
        assert result["reply_tick"] is result["reply_ready_tick"] is None


def test_domain_mismatch_does_not_become_a_target():
    blocked = replay(first("time"), Forbidden(), "raw_direct")
    assert blocked["first_choice"] == "time" and blocked["unsupported"]
    assert blocked["intent"] == "unsure" and blocked["adopted_tick"] is None
    clarified = replay(first("time"), reply("circle"), "raw_ask")
    assert clarified["asked"] and clarified["unsupported"] and clarified["intent"] == "circle"


@pytest.mark.parametrize("intent", ["hold", "cancel"])
def test_explicit_stop_and_cancel_are_not_silently_made_pending(intent):
    for policy in ("raw_direct", "agree_direct", "raw_ask", "agree_ask"):
        result = replay(first(intent), Forbidden(), policy)
        assert result["intent"] == intent and result["adopted_tick"] == 3
        assert not result["asked"]
    extra = replay(first(intent), reply(intent), "always_ask")
    assert extra["first_choice"] == intent and extra["asked"]
    assert extra["adopted_tick"] == 19


def test_no_answer_and_further_uncertainty_have_different_statuses():
    absent = replay(first(), Forbidden(), condition="no_reply")
    assert absent["status"] == "no_reply"
    assert not absent["reply_received"] and absent["events"][-1]["tick"] == HORIZON
    unclear = replay(first(), reply("unsure"))
    assert unclear["status"] == "unresolved" and unclear["reply_adopted"]
    assert unclear["intent"] == "unsure" and unclear["adopted_tick"] is None
    assert sum(e["kind"] == "asked" for e in unclear["events"]) == 1


def test_stale_ticket_never_reads_a_potential_prediction():
    before = replay(first(), Forbidden(), condition="expired_before")
    assert before["status"] == "expired" and before["reply_received"]
    assert not before["reply_submitted"] and before["invalidated_tick"] == 15
    wrong = replay(first(), Forbidden(), condition="wrong_query")
    assert wrong["status"] == "wrong_query" and not wrong["reply_submitted"] and wrong["pending"]
    assert wrong["events"][-1]["tick"] == HORIZON
    late = replay(first(), {"elapsed_ns": 4 * PERIOD_NS}, condition="expired_during")
    assert late["invalidated_tick"] == 17 and late["reply_ready_tick"] == 19
    assert late["status"] == "expired" and late["reply_submitted"] and not late["reply_adopted"]
    assert late["events"][-1]["kind"] == "rejected_at_adoption"
    # Even a zero-duration reply must lose to same-tick revocation.
    same = replay(first(elapsed_ns=0), {"elapsed_ns": 0}, condition="expired_during", reply_ms=0)
    assert same["status"] == "expired" and same["invalidated_tick"] == 0
    assert [e["kind"] for e in same["events"]][-2:] == ["invalidate", "rejected_at_adoption"]


def test_ceil_each_cost_independently_and_never_issue_at_tick_40():
    result = replay(first(elapsed_ns=PERIOD_NS + 1), reply("hold", 3 * PERIOD_NS + 1), reply_ms=600)
    assert (result["first_tick"], result["reply_tick"], result["adopted_tick"]) == (2, 14, 18)
    for ms, tick in [(200, 11), (600, 19), (1200, 31)]:
        assert replay(first(), reply(), reply_ms=ms)["adopted_tick"] == tick
    just_in_time = replay(first(), reply("cancel", 24 * PERIOD_NS))
    assert just_in_time["adopted_tick"] == 39
    late = replay(first(), {"elapsed_ns": 24 * PERIOD_NS + 1})
    assert late["status"] == "pending" and late["adopted_tick"] is None
    late_input = replay(first(), Forbidden(), reply_ms=1850)
    assert late_input["status"] == "pending" and not late_input["reply_received"]
    late_first = replay({"elapsed_ns": HORIZON * PERIOD_NS}, Forbidden())
    assert late_first["status"] == "pending" and not late_first["asked"]


def test_all_arms_and_conditions_authorize_only_the_active_utterance():
    for policy, condition, raw, answer in product(POLICIES, CONDITIONS, FIRST_LABELS, REPLY_LABELS):
        row = replay(first(raw), reply(answer), policy, condition)
        assert [e["tick"] for e in row["events"]] == sorted(e["tick"] for e in row["events"])
        assert (row["intent"] != "unsure") == (row["adopted_tick"] is not None)
        if not row["asked"]:
            assert not row["reply_received"] and not row["reply_adopted"]
            assert row["intent"] in {raw, "unsure"}
        elif condition == "fresh":
            assert row["intent"] == answer and row["reply_adopted"]
        else:
            assert row["intent"] == "unsure" and not row["reply_adopted"]


def test_malformed_clock_or_semantics_never_reach_consumer():
    for cost in (True, -1, 1.5):
        with pytest.raises(ValueError):
            replay(first(elapsed_ns=cost), Forbidden())
    with pytest.raises(ValueError):
        replay(first("circle"), reply())
    with pytest.raises(ValueError, match="veto"):
        replay(first("unsure", "cancel"), reply())
    with pytest.raises(ValueError):
        replay(first(), reply("first"))
    with pytest.raises(ValueError):
        replay(first(), reply(), "oracle")
    with pytest.raises(ValueError):
        replay(first(), reply(), condition="future")
