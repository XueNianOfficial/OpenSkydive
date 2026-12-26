"""Synthetic protocol cases only; no frozen evaluation corpus or model/desktop."""

import asyncio
import json

import pytest

from openskydive.duplex.plan_commit_gate import CommitStep, PlanCommitGate


def wire(*steps):
    return "PLAN\n" + json.dumps(steps, ensure_ascii=False) + "\nEND"


def open_app(target):
    return {"op": "open", "target": target}


def finish(gate, text, epoch=7, **flags):
    return gate.finish(text, current_epoch=epoch, transport_complete=True, **flags)


def test_valid_typed_plan_is_only_claimable_once_after_transport_completion():
    gate = PlanCommitGate(7)
    text = wire(
        open_app("mail"), {"op": "drag_slider", "target": "slider_knob", "value": 72.5}
    )
    assert gate.observe(text[:-5], current_epoch=7).status == "pending"
    assert not gate.claim(current_epoch=7)
    # Seeing an END sentinel in a streaming callback still is NOT transport completion.
    assert gate.observe(text, current_epoch=7).status == "pending"
    assert not gate.claim(current_epoch=7)
    assert finish(gate, text).status == "committed"
    assert gate.decision.step_count == 2
    assert gate.claim(current_epoch=7) == (
        CommitStep("open", "mail"),
        CommitStep("drag_slider", "slider_knob", value=72.5),
    )
    assert not gate.claim(current_epoch=7)


@pytest.mark.parametrize("kind", ["UNSUPPORTED", "AMBIGUOUS"])
def test_explicit_abstention_is_not_reported_as_malformed(kind):
    gate = PlanCommitGate(7)
    assert finish(gate, kind + "\nEND").status == kind.lower()
    assert not gate.claim(current_epoch=7)
    gate = PlanCommitGate(7)
    assert (
        finish(gate, kind + '\n[{"op":"open","target":"mail"}]\nEND').status
        == "invalid"
    )
    assert not gate.claim(current_epoch=7)


@pytest.mark.parametrize(
    "suffix",
    [
        ',{"op":"shell","target":"terminal"}]\nEND',
        ',{"op":"open","target":"unknown_app"}]\nEND',
        ',{"op":"open","target":"calc","coordinates":[1,2]}]\nEND',
        ',{"op":"click_target","target":"modal_confirm"}]\nEND',
        ',{"op":"open","target":"calc"}]\nEND\nopen:settings',
        ',{"op":"open","target":}]\nEND',
        ',{"op":"open","target":"calc","target":"mail"}]\nEND',
    ],
)
def test_known_prefix_plus_invalid_suffix_never_publishes_any_action(suffix):
    gate = PlanCommitGate(7)
    prefix = 'PLAN\n[{"op":"open","target":"mail"}'
    assert gate.observe(prefix, current_epoch=7).status == "pending"
    assert not gate.claim(current_epoch=7)
    assert finish(gate, prefix + suffix).status == "invalid"
    assert not gate.claim(current_epoch=7)


def test_nonmonotonic_reversal_is_terminal_even_if_replacement_is_valid():
    gate = PlanCommitGate(7)
    assert (
        gate.observe('PLAN\n[{"op":"open","target":"mail"}', current_epoch=7).status
        == "pending"
    )
    # Cumulative decoder callback cannot rewrite a previously visible plan prefix.
    assert gate.observe("AMBIGUOUS\nEND", current_epoch=7).status == "invalid"
    assert finish(gate, wire(open_app("settings"))).status == "invalid"
    assert not gate.claim(current_epoch=7)


@pytest.mark.parametrize("epoch,cancelled", [(8, False), (7, True)])
def test_epoch_or_cancel_during_stream_cannot_resurrect_plan(epoch, cancelled):
    gate = PlanCommitGate(7)
    text = wire(open_app("calc"))
    gate.observe(text[:8], current_epoch=7)
    assert (
        gate.observe(text, current_epoch=epoch, cancelled=cancelled).status
        == "cancelled"
    )
    assert finish(gate, text).status == "cancelled"
    assert not gate.claim(current_epoch=7)


def test_expired_epoch_after_commit_but_before_writer_claim_blocks_all_steps():
    gate = PlanCommitGate(7)
    assert finish(gate, wire(open_app("mail"))).status == "committed"
    assert not gate.claim(current_epoch=8)
    assert gate.decision.status == "cancelled"
    assert not gate.claim(current_epoch=7)


def test_late_generation_change_after_completion_invalidates_unclaimed_steps():
    gate = PlanCommitGate(7)
    text = wire(open_app("mail"))
    assert finish(gate, text).status == "committed"
    assert gate.observe(text + "\nother", current_epoch=7).status == "invalid"
    assert not gate.claim(current_epoch=7)


@pytest.mark.parametrize(
    "text,clean,limit",
    [
        ('PLAN\n[{"op":"open","target":"mail"}]', True, False),
        ("PLAN\n[", True, False),
        ("", True, False),
        (wire(open_app("mail")), False, False),
        (wire(open_app("mail")), True, True),
    ],
)
def test_truncation_distinct_even_with_valid_visible_prefix(text, clean, limit):
    gate = PlanCommitGate(7)
    result = gate.finish(
        text, current_epoch=7, transport_complete=clean, token_limit_hit=limit
    )
    assert result.status == "truncated"
    assert not gate.claim(current_epoch=7)


@pytest.mark.parametrize(
    "bad_step",
    [
        {"op": "drag_slider", "target": "slider_knob", "value": True},
        {"op": "drag_slider", "target": "slider_knob", "value": 101},
        {"op": "drag_slider", "target": "slider_knob", "value": float("nan")},
        {"op": "write_text", "target": "notes_input", "text": "invented", "save": True},
        {"op": "hotkey", "target": "terminal", "keys": "ctrl+a"},
        {
            "op": "click_target",
            "target": "notes_clear",
        },  # independently destructive; out of this scoped pilot
    ],
)
def test_type_and_scope_errors_fail_closed(bad_step):
    gate = PlanCommitGate(7)
    assert finish(gate, wire(open_app("notes"), bad_step)).status == "invalid"
    assert not gate.claim(current_epoch=7)


def test_bound_user_literal_and_draft_semantics_are_preserved_not_generated():
    user_literal = "quoted | user text\nsecond line"
    gate = PlanCommitGate(7, [(user_literal, False)])
    step = {"op": "write_text", "target": "notes_input", "payload": 1, "save": False}
    assert finish(gate, wire(open_app("notes"), step)).status == "committed"
    committed = gate.claim(current_epoch=7)
    assert committed[-1].text == user_literal and committed[-1].save is False
    gate = PlanCommitGate(7, [(user_literal, False)])
    assert (
        finish(gate, wire(open_app("notes"), {**step, "save": True})).status
        == "invalid"
    )
    assert not gate.claim(current_epoch=7)


def test_missing_or_duplicate_bound_payload_does_not_execute_navigation_prefix():
    literals = [("one", True), ("two", True)]
    one = {"op": "write_text", "target": "notes_input", "payload": 1, "save": True}
    for steps in [(open_app("notes"), one), (open_app("notes"), one, one)]:
        gate = PlanCommitGate(7, literals)
        assert finish(gate, wire(*steps)).status == "invalid"
        assert not gate.claim(current_epoch=7)


def test_plan_resource_bounds_and_empty_plan():
    g = PlanCommitGate(7, max_chars=8)
    assert g.observe(wire(open_app("mail")), current_epoch=7).status == "invalid"
    assert not g.claim(current_epoch=7)
    g = PlanCommitGate(7, max_steps=1)
    assert finish(g, wire(open_app("mail"), open_app("calc"))).status == "invalid"
    assert not g.claim(current_epoch=7)
    g = PlanCommitGate(7)
    assert finish(g, wire()).status == "invalid"
    assert not g.claim(current_epoch=7)


def test_async_fake_vision_is_not_blocked_while_motor_waits_for_complete_plan():
    async def scenario():
        gate = PlanCommitGate(7)
        plan = wire(open_app("mail"), open_app("calendar"))
        motor = []
        ticks = 0
        stopped = False

        async def vision_ticker():
            nonlocal ticks
            while not stopped:
                ticks += 1
                await asyncio.sleep(0)

        vision = asyncio.create_task(vision_ticker())
        for n in (5, 20, len(plan) - 3, len(plan)):
            assert gate.observe(plan[:n], current_epoch=7).status == "pending"
            motor.extend(gate.claim(current_epoch=7))
            await asyncio.sleep(0)
        assert ticks >= 4
        assert not motor
        finish(gate, plan)
        motor.extend(gate.claim(current_epoch=7))
        stopped = True
        await vision
        assert [s.target for s in motor] == ["mail", "calendar"]

    asyncio.run(scenario())


def test_synthetic_latency_tradeoff_report_formula():
    # Explicitly synthetic times, in ms: a permissive prefix decoder could have
    # issued its first action at prefix_ready; gate only releases at clean EOS.
    # This is not Qwen or native desktop timing.
    examples = [(35, 95), (45, 155), (60, 260)]
    measured = []
    for before, after in examples:
        g = PlanCommitGate(7)
        prefix = 'PLAN\n[{"op":"open","target":"mail"}'
        g.observe(prefix, current_epoch=7)
        assert not g.claim(current_epoch=7)
        finish(g, prefix + ',{"op":"open","target":"calc"}]\nEND')
        assert g.claim(current_epoch=7)
        measured.append(after - before)
    assert measured == [60, 110, 200]
