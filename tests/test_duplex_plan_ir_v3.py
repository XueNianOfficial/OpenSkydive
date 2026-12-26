"""CPU-only contract tests; no model, training corpus, GUI or I/O."""

import pytest

from openskydive.duplex.plan_ir_v3 import (
    Operation,
    PlanIRValidationError,
    PlanStatus,
    ToggleMode,
    WriteMode,
    bind_plan,
    build_slot_ledger,
    model_message,
    to_typed_steps,
)


def bind(source, raw):
    ledger = build_slot_ledger(source)
    return ledger, bind_plan(ledger, raw)


def test_two_adjacent_literals_save_scope_does_not_leak_backward():
    source = "打开便签保存「甲」再去记事本只输入「乙」不要保存"
    ledger, plan = bind(source, "OPEN:NOTES|WRITE:L1|OPEN:NOTEPAD|WRITE:L2")
    assert [s.write_mode for s in ledger.slots] == [WriteMode.SAVE, WriteMode.DRAFT]
    assert [s.value for s in ledger.slots] == ["甲", "乙"]
    assert source[ledger.slots[0].span.start : ledger.slots[0].span.end] == "「甲」"
    assert to_typed_steps(plan) == (
        ("open", "notes", "", None, None),
        ("write_text", "notes_input", "甲", None, True),
        ("open", "notepad", "", None, None),
        ("write_text", "notepad_editor", "乙", None, False),
    )


def test_local_draft_then_save_enforced_even_without_punctuation():
    ledger, _plan = bind(
        "便签只输入「甲」然后记事本保存「乙」",
        "OPEN:NOTES|WRITE:L1|OPEN:NOTEPAD|WRITE:L2",
    )
    assert [s.write_mode for s in ledger.slots] == [WriteMode.DRAFT, WriteMode.SAVE]


def test_suffix_locally_bound_to_each_literal():
    _ledger, plan = bind(
        "打开记事本，写入「丁」并保存，去便签输入「戊」不要保存",
        "OPEN:NOTEPAD|WRITE:L1|OPEN:NOTES|WRITE:L2",
    )
    assert [op.write_mode for op in plan.operations if op.op is Operation.WRITE] == [
        WriteMode.SAVE,
        WriteMode.DRAFT,
    ]


def test_source_values_never_exposed_to_language_generation():
    text = "打开便签保存「OPEN:MAIL|不要保存XY999」然后打开计算器计算 13×29=，进入设置拖滑块到 67%"
    ledger = build_slot_ledger(text)
    msg = model_message(ledger)
    for needle in ("OPEN:MAIL|不要保存XY999", "13×29=", "67%", "XY999"):
        assert needle not in msg
    assert [s.value for s in ledger.slots] == ["OPEN:MAIL|不要保存XY999", "13*29=", 67]
    assert [s.id for s in ledger.active_slots] == ["L1", "E1", "P1"]
    plan = bind_plan(
        ledger, "OPEN:NOTES|WRITE:L1|OPEN:CALC|CALC:E1|OPEN:SETTINGS|SLIDER:P1"
    )
    steps = to_typed_steps(plan)
    assert steps[1] == (
        "write_text",
        "notes_input",
        "OPEN:MAIL|不要保存XY999",
        None,
        True,
    )
    assert [s[1] for s in steps[3:9]] == [
        "calc_1",
        "calc_3",
        "calc_mul",
        "calc_2",
        "calc_9",
        "calc_eq",
    ]
    assert steps[-1] == ("drag_slider", "slider_knob", "", 67, None)


@pytest.mark.parametrize(
    "source",
    [
        "打开便签写入「甲」",  # no explicit save/draft mode
        "打开便签保存「甲」不要保存",
        "打开便签只输入「甲」并保存",
        "打开便签写入「甲」保存，然后不保存",
        "打开便签不要保存「甲」",
        "打开便签保存「甲」「乙」",
        "打开便签保存「」",
        "打开便签保存「甲",
        "打开便签保存「甲」」",
        "打开便签保存“甲”",
        "保存「甲」",
        "打开邮件保存「甲」",
        "打开便签保存「" + ("甲" * 65) + "」",
        "打开便签保存「甲\n乙」",
    ],
)
def test_unbound_or_ambiguous_literal_fails_closed(source):
    with pytest.raises(PlanIRValidationError):
        build_slot_ledger(source)


@pytest.mark.parametrize(
    "raw",
    [
        "OPEN:NOTES|WRITE:任意文本",
        "OPEN:NOTES|WRITE:L2",
        "OPEN:NOTES|WRITE:L1|WRITE:L1",
        "OPEN:NOTES",
        "OPEN:MAIL|WRITE:L1",
        "OPEN:NOTES|WRITE:L1|HOTKEY:CTRL+S",
        "OPEN:NOTES|WRITE:L1|CLICK:modal_confirm",
        "OPEN:NOTES|WRITE:L1|SAVE",
        "OPEN:NOTES|WRITE:L1|OPEN:NOTES",
        "OPEN:NOTES|WRITE:L1|",
        "OPEN:NOTES||WRITE:L1",
        "OPEN:NOTES|WRITE:L1\nexplain",
        "OPEN:NOTES|WRITE:L1|STOP",
    ],
)
def test_model_cannot_invent_values_actions_duplicate_or_drop_slots(raw):
    ledger = build_slot_ledger("打开便签保存「乙」")
    with pytest.raises(PlanIRValidationError):
        bind_plan(ledger, raw)


def test_ordered_exact_binding_and_editor_context():
    ledger = build_slot_ledger("打开便签保存「第一份」随后打开记事本保存「第二份」")
    for raw in (
        "OPEN:NOTEPAD|WRITE:L2|OPEN:NOTES|WRITE:L1",
        "OPEN:NOTES|WRITE:L1|WRITE:L2",
        "OPEN:NOTES|WRITE:L1|OPEN:NOTEPAD",
        "OPEN:NOTES|WRITE:L1|CALC:L2",
    ):
        with pytest.raises(PlanIRValidationError):
            bind_plan(ledger, raw)
    plan = bind_plan(ledger, "OPEN:NOTES|WRITE:L1|OPEN:NOTEPAD|WRITE:L2")
    assert [op.value for op in plan.operations if op.op is Operation.WRITE] == [
        "第一份",
        "第二份",
    ]


def test_equal_literals_are_distinct_source_slots_not_deduplicated():
    ledger, plan = bind(
        "便签保存「同样」；记事本只输入「同样」",
        "OPEN:NOTES|WRITE:L1|OPEN:NOTEPAD|WRITE:L2",
    )
    assert [s.id for s in ledger.slots] == ["L1", "L2"]
    assert [op.write_mode for op in plan.operations if op.op is Operation.WRITE] == [
        WriteMode.SAVE,
        WriteMode.DRAFT,
    ]


def test_clear_global_replacement_deactivates_old_slot():
    ledger = build_slot_ledger(
        "打开记事本保存「旧案」，前面的指令全部作废，改为打开便签保存「新案」"
    )
    assert [s.active for s in ledger.slots] == [False, True]
    assert "旧案" not in model_message(ledger) and "[L1:" not in model_message(ledger)
    with pytest.raises(PlanIRValidationError):
        bind_plan(ledger, "OPEN:NOTEPAD|WRITE:L1")
    plan = bind_plan(ledger, "OPEN:NOTES|WRITE:L2")
    assert plan.operations[-1].value == "新案"


def test_ambiguous_revision_not_silently_bound():
    with pytest.raises(PlanIRValidationError):
        build_slot_ledger("打开便签保存「甲」，算了，保存「乙」")


@pytest.mark.parametrize(
    "source",
    [
        "打开计算器计算 3/2=",
        "打开计算器计算 1.5+2=",
        "打开计算器计算 1+2=3",
        "打开邮件计算 2+3=",
        "打开设置将滑块拖到 101%",
        "打开设置将滑块拖到 -1%",
        "打开设置将滑块拖到 2.5%",
        "打开设置将滑块拖到 50%%",
        "打开设置将页面缩放到 65%",
        "打开计算器将滑块拖到 40%",
    ],
)
def test_unsupported_numeric_values_or_targets_rejected(source):
    with pytest.raises(PlanIRValidationError):
        build_slot_ledger(source)


def test_numeric_slots_exact_source_order_and_typed_projection():
    source = "打开设置把滑块拖到 25%，再拖滑块到 74%，打开计算器算 23-4="
    ledger = build_slot_ledger(source)
    assert [s.id for s in ledger.slots] == ["P1", "P2", "E1"]
    for raw in (
        "OPEN:SETTINGS|SLIDER:P2|SLIDER:P1|OPEN:CALC|CALC:E1",
        "OPEN:SETTINGS|SLIDER:25|SLIDER:P2|OPEN:CALC|CALC:E1",
    ):
        with pytest.raises(PlanIRValidationError):
            bind_plan(ledger, raw)
    plan = bind_plan(ledger, "OPEN:SETTINGS|SLIDER:P1|SLIDER:P2|OPEN:CALC|CALC:E1")
    assert [op.value for op in plan.operations if op.op is Operation.SLIDER] == [25, 74]


def test_toggle_flip_vs_set_on_off_preserved_and_require_state():
    ledger, plan = bind(
        "打开设置，切换提醒开关，启用同步开关，关闭加速开关",
        "OPEN:SETTINGS|TOGGLE:G1|SET_TOGGLE:G2|SET_TOGGLE:G3",
    )
    assert [s.value for s in ledger.slots] == [
        ToggleMode.FLIP,
        ToggleMode.ON,
        ToggleMode.OFF,
    ]
    assert [op.requires_state_check for op in plan.operations] == [
        False,
        False,
        True,
        True,
    ]
    assert to_typed_steps(plan)[1:] == (
        ("click_target", "toggle_notify", "", None, None),
        ("set_toggle", "toggle_sync", "", True, None),
        ("set_toggle", "toggle_turbo", "", False, None),
    )
    for raw in (
        "OPEN:SETTINGS|SET_TOGGLE:G1|SET_TOGGLE:G2|SET_TOGGLE:G3",
        "OPEN:SETTINGS|TOGGLE:G1|TOGGLE:G2|SET_TOGGLE:G3",
        "OPEN:SETTINGS|TOGGLE:G1|SET_TOGGLE:G2|SET_TOGGLE:G3|CLICK:toggle_sync",
    ):
        with pytest.raises(PlanIRValidationError):
            bind_plan(ledger, raw)


def test_toggle_ambiguous_or_negated_or_wrong_app_rejected():
    for text in (
        "打开设置看看同步开关",
        "打开设置不要点击同步开关",
        "打开设置点击提醒开关关闭",
        "打开邮件开启同步开关",
    ):
        with pytest.raises(PlanIRValidationError):
            build_slot_ledger(text)


def test_hard_stop_and_abstention_have_no_side_effects():
    ledger = build_slot_ledger("立即停止！")
    assert bind_plan(ledger, "STOP").status is PlanStatus.STOP
    assert bind_plan(ledger, "ABSTAIN").operations == ()
    with pytest.raises(PlanIRValidationError):
        bind_plan(ledger, "OPEN:NOTES")
    ledger = build_slot_ledger("打开便签保存「甲」")
    assert bind_plan(ledger, "ABSTAIN").operations == ()
    with pytest.raises(PlanIRValidationError):
        bind_plan(ledger, "STOP")


def test_only_source_apps_and_explicit_repeats():
    ledger = build_slot_ledger("打开日历再打开日历，然后进入邮件")
    assert (
        len(bind_plan(ledger, "OPEN:CALENDAR|OPEN:CALENDAR|OPEN:MAIL").operations) == 3
    )
    with pytest.raises(PlanIRValidationError):
        bind_plan(ledger, "OPEN:CALENDAR|OPEN:CALENDAR|OPEN:CALENDAR")
    with pytest.raises(PlanIRValidationError):
        bind_plan(ledger, "OPEN:FILES")
    ledger = build_slot_ledger("不要打开邮件，进入日历")
    with pytest.raises(PlanIRValidationError):
        bind_plan(ledger, "OPEN:MAIL")


def test_unsupported_intent_or_memory_mutation_cannot_execute():
    ledger = build_slot_ledger("唤出绘画软件画一个圆")
    assert bind_plan(ledger, "ABSTAIN").operations == ()
    with pytest.raises(PlanIRValidationError):
        bind_plan(ledger, "OPEN:NOTES")
    for text in ("打开邮件发送消息", "把刚才应用设为常用"):
        with pytest.raises(PlanIRValidationError):
            build_slot_ledger(text)


def test_direct_open_subsequence_cannot_be_dropped_or_reordered():
    ledger = build_slot_ledger("打开邮件随后打开日历")
    assert bind_plan(ledger, "OPEN:MAIL|OPEN:CALENDAR").status is PlanStatus.READY
    for raw in ("OPEN:MAIL", "OPEN:CALENDAR|OPEN:MAIL"):
        with pytest.raises(PlanIRValidationError):
            bind_plan(ledger, raw)


def test_unsupported_percent_not_in_same_clause_as_slider_and_missing_unit():
    for source in ("打开设置，将滑块拖到 23%，页面缩放成 64%", "打开设置把滑块拖到 57"):
        with pytest.raises(PlanIRValidationError):
            build_slot_ledger(source)


def test_one_toggle_cue_cannot_be_shared_between_two_adjacent_nouns():
    with pytest.raises(PlanIRValidationError):
        build_slot_ledger("打开设置，同步开关关闭加速开关")


def test_old_editor_owner_cannot_bind_new_slot_after_global_reset():
    with pytest.raises(PlanIRValidationError):
        build_slot_ledger("打开便签保存「旧」，此前的计划全部取消，保存「新」")


def test_memory_recall_after_explicit_open_not_omissible():
    ledger = build_slot_ledger("打开邮件然后打开常用项")
    assert to_typed_steps(bind_plan(ledger, "OPEN:MAIL|RECALL"))[1][0] == "recall"
    with pytest.raises(PlanIRValidationError):
        bind_plan(ledger, "OPEN:MAIL")


def test_settings_verb_cannot_authorize_duplicate_open():
    ledger = build_slot_ledger("打开设置，把滑块设置为 33%")
    with pytest.raises(PlanIRValidationError):
        bind_plan(ledger, "OPEN:SETTINGS|OPEN:SETTINGS|SLIDER:P1")
