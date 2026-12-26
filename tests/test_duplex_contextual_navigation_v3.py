from dataclasses import replace
import itertools

import pytest

from openskydive.duplex.contextual_navigation_v3 import (
    NavigationRevisionContext, build_contextual_navigation_ledger,
)
from openskydive.duplex.plan_ir_v3 import PlanIRValidationError
from openskydive.duplex.v3_language_route import decode_contextual_navigation_v3
from tools.duplex_navigation_revision_probe import Stub
from tools.duplex_navigation_context_probe import measure


VALID = NavigationRevisionContext("trial", "trial", 2, 1, 10.0, 10.1, 10.2)


def decode(text, plan, context=None):
    stub = Stub(plan)
    result = decode_contextual_navigation_v3(
        stub, text, lambda: False, revision_context=context,
        request_session="trial", request_version=2,
    )
    return stub, result


@pytest.mark.parametrize(("text", "wanted"), [
    ("不要打开云盘，先打开日历再打开邮件", ("calendar", "mail")),
    ("别启动邮箱，不用打开日程；打开云盘两次", ("files", "files")),
    ("先打开收件箱，再进入日程，最后去网盘", ("mail", "calendar", "files")),
    ("先去云盘，之后去日历，最后看邮件", ("files", "calendar", "mail")),
    ("打开网盘两次；打开邮箱；只保留打开云盘的操作", ("files", "files")),
    ("不要打开日程，先打开邮件；刚才的计划作废；改为打开云盘", ("files",)),
])
def test_explicit_boundary_is_source_exact(text, wanted):
    stub, result = decode(text, wanted)
    assert result.status == "ready" and stub.calls == 1
    assert tuple(s[1] for s in result.steps) == wanted
    alternatives = set(itertools.permutations(wanted)) | {
        wanted[:i] + wanted[i + 1:] for i in range(len(wanted))
    } | {wanted[:i] + (app,) + wanted[i + 1:]
         for i in range(len(wanted)) for app in ("mail", "files", "calendar")}
    for wrong in alternatives - {wanted, ()}:
        stub, result = decode(text, wrong)
        assert result.status == "invalid" and not result.steps and stub.calls == 1


@pytest.mark.parametrize("text", [
    "不要打开日程，打开日历",
    "不要打开云盘，打开网盘",
    "不要打开邮件，打开邮箱，刚才的计划作废，打开日历",
    "打开邮件，然后不要打开日历",
    "不要打开云盘",
    "不要打开云盘两次，打开邮件",
    "不要打开云盘和邮件，打开日历",
    "打开邮件，别打开日历，然后打开云盘",
    "不要打开邮件，打开日历，刚才的计划作废，打开邮件",
    "先打开云盘，最后看邮件内容",
    "请看邮件", "看邮件两次", "打开日历，再看两次邮件",
    "打开文件", "打开我手机的邮箱", "点击邮件", "打开收件箱里的未读邮件",
    "打开邮箱并发送邮件", "打开邮件，然后删除文件",
    "打开日历，看看邮件", "打开邮件然后看便签",
    "打开备忘录", "打开选项",
])
def test_no_partial_negation_or_generic_content_dispatch(text):
    stub, result = decode(text, ("mail",))
    assert result.status == "abstain" and not result.steps and not stub.calls


@pytest.mark.parametrize(("text", "wanted"), [
    ("改为打开邮件", ("mail",)),
    ("改成先打开日历，再打开云盘", ("calendar", "files")),
    ("算了，改成只打开日程", ("calendar",)),
    ("不对改为打开邮箱", ("mail",)),
    ("改成不要打开邮箱，打开日历", ("calendar",)),
])
def test_external_revision_requires_valid_context(text, wanted):
    assert decode(text, wanted)[1].status == "abstain"
    stub, result = decode(text, wanted, VALID)
    assert result.status == "ready" and stub.calls == 1
    assert tuple(s[1] for s in result.steps) == wanted


@pytest.mark.parametrize("context", [
    replace(VALID, current_session="another"),
    replace(VALID, predecessor_session=""),
    replace(VALID, current_version=1),
    replace(VALID, predecessor_version=0),
    replace(VALID, current_version=3),
    replace(VALID, current_version=True),
    replace(VALID, invalidated_at=10.3),
    replace(VALID, invalidated_at=9.9),
    replace(VALID, invalidated_at=float("nan")),
    replace(VALID, observed_at=float("inf")),
    replace(VALID, observed_at=10**1000),
    replace(VALID, current_session=123),
    {"current_version": 2, "predecessor_version": 1},
])
def test_context_metadata_rejects_forged_unordered_or_cross_session_replacement(context):
    stub, result = decode("改为打开邮件", ("mail",), context)
    assert result.status == "abstain" and not stub.calls and not result.steps


@pytest.mark.parametrize("identity", [
    {}, {"request_session": "another", "request_version": 2},
    {"request_session": "trial", "request_version": 3},
    {"request_session": "trial", "request_version": True},
])
def test_valid_old_context_cannot_authorize_a_different_request(identity):
    stub = Stub(("mail",))
    result = decode_contextual_navigation_v3(
        stub, "改为打开邮件", lambda: False, revision_context=VALID, **identity,
    )
    assert result.status == "abstain" and not stub.calls and not result.steps


@pytest.mark.parametrize("text", [
    "改为邮箱", "改成它", "改为打开邮件，再改成打开日历",
    "改为打开邮件，再执行命令", "算了，打开邮件", "改成打开邮件，然后关闭云盘",
])
def test_context_is_not_authorization_to_invent_actions(text):
    stub, result = decode(text, ("mail",), VALID)
    assert result.status == "abstain" and not stub.calls


def test_forbidden_alias_never_reaches_prompt_and_cancellation_never_releases():
    text = "不要打开收件箱，打开日历"
    ledger = build_contextual_navigation_ledger(text)
    assert ledger.required_opens == ("calendar",)
    assert "收件箱" not in ledger.planner_text and "邮件" not in ledger.planner_text
    assert decode(text, ("mail", "calendar"))[1].status == "invalid"
    stub = Stub(("calendar",))
    result = decode_contextual_navigation_v3(stub, text, lambda: bool(stub.calls))
    assert result.status == "cancelled" and not result.steps


def test_actual_public_archive_ablation_keeps_the_count_guard():
    r = measure()
    assert r["results"]["legacy"]["archived_ready_still_ready"] == 68
    assert r["results"]["revision"]["archived_ready_still_ready"] == 44
    assert r["results"]["contextual"]["archived_ready_still_ready"] == 64
    assert r["results"]["contextual"]["archived_abstain_newly_admitted"] == 4
    assert r["differences"]["contextual"] == {"204/v1:invalid": 4}
    assert r["results"]["contextual_without_context"]["archived_ready_still_ready"] == 56
    assert r["differences"]["contextual_without_context"] == {
        "204/v1:invalid": 4, "212/v2:predecode_abstain": 4, "214/v2:predecode_abstain": 4,
    }
