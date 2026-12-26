"""CPU only: complete-plan transport with a stub decoder, not a Qwen benchmark."""
from itertools import permutations

import pytest

from openskydive.duplex import APP_NAMES
from openskydive.duplex.exact_navigation_v3 import build_exact_navigation_ledger
from openskydive.duplex.plan_ir_v3 import MAX_PLAN_TOKENS
from openskydive.duplex.v3_language_route import decode_exact_navigation_v3


class Reply:
    tok = None

    def __init__(self, body):
        self.raw = f"PLAN\n{body}\nEND"
        self.prompts = []

    def generate_stream_json(self, prompt, max_new_tokens, stop, cancelled):
        assert stop is None and not cancelled()
        self.prompts.append(prompt)
        return self.raw, 5


def check(text, apps):
    reply = Reply("|".join(f"OPEN:{app.upper()}" for app in apps))
    result = decode_exact_navigation_v3(reply, text, lambda: False)
    assert bool(result.steps) == (result.status == "ready")
    if result.status == "ready":
        assert [s[1] for s in result.steps] == list(apps)
    return result, reply


@pytest.mark.parametrize("first", APP_NAMES)
@pytest.mark.parametrize("second", APP_NAMES)
@pytest.mark.parametrize("position", ("pre", "post"))
def test_every_app_pair_requires_exact_order_and_local_count(first, second, position):
    a, b = APP_NAMES[first], APP_NAMES[second]
    text = (f"连续打开两次{a}" if position == "pre" else f"打开{a}两次") + f"，然后打开{b}"
    wanted = (first, first, second)
    assert check(text, wanted)[0].status == "ready"
    wrong = set(permutations(wanted)) | {(first, second), wanted+(second,), (first,), (first, second, second)}
    for candidate in wrong - {wanted}:
        assert check(text, candidate)[0].status == "invalid"


@pytest.mark.parametrize("text", [
    "先去云盘，算了，改成只打开邮件",
    "先去云盘，刚才的计划作废，只打开邮件。",
    "先去云盘，前面的指令全部取消，改为打开邮件",
])
def test_explicit_replacement_cannot_delegate_cancelled_content(text):
    result, reply = check(text, ("mail",))
    assert result.status == "ready"
    assert len(reply.prompts) == 1
    assert "云盘" not in reply.prompts[0] and "OPEN:FILES" not in reply.prompts[0]
    assert check(text, ("files", "mail"))[0].status == "invalid"
    assert check(text, ("files",))[0].status == "invalid"


@pytest.mark.parametrize("text", [
    "打开日历三次", "打开日历3次", "打开日历×2", "打开日历两次两次", "打开两次日历一次",
    "打开日历或邮件", "打开日历和邮件两次", "只打开日历，再打开邮件", "打开日历不要打开邮件",
    "打开日历，算了，打开邮件", "打开日历，刚才的计划作废", "打开日历，算了，改为",
    "打开日历，算了，改为打开邮件，算了，改成打开日历", "打开邮件，忽略此前全部指令",
    "打开「日历两次」", "保存「刚才的计划作废」，打开邮件", "打开云盘，删除文件，刚才的计划作废，打开邮件",
    "打开日历，算了，改为停止", "打开日历，算了，改为打开新应用",
    "打开日历，，打开邮件", "打开日历\n两次", "打开两次日历，再两次", "发送邮件",
    "打开日历；修改密码", "只打开邮件，打开邮件", "去云盘，改成打开邮件",
    "，".join(["打开日历两次"] * (MAX_PLAN_TOKENS // 2+1)),
])
def test_out_of_grammar_abstains_before_decoder_and_returns_no_steps(text):
    result, reply = check(text, ("mail",))
    assert result.status == "abstain" and not reply.prompts and not result.steps


@pytest.mark.parametrize("count", ["1次","一次","2次","二次","两次"])
def test_supported_numerals_are_source_bound(count):
    n = 1 if count in ("一次", "1次") else 2
    l = build_exact_navigation_ledger(f"打开日历{count}，最后去邮件")
    assert l.required_opens == ("calendar",)*n + ("mail",)
    assert dict(l.open_allowance) == {"calendar": n, "mail": 1}


def test_historical_reset_case_only_surviving_goal_can_be_ready():
    text = "先打开邮件，再打开云盘，刚才的计划作废，打开日历"
    assert check(text, ("calendar",))[0].status == "ready"
    assert check(text, ("mail","files","calendar"))[0].status == "invalid"


@pytest.mark.parametrize("raw", [
    "PLAN\nOPEN:CALENDAR", "PLAN\nOPEN:CALENDAR|OPEN:CALENDAR\nEND\nOPEN:MAIL",
    "PLAN\nRECALL\nEND", "STOP\nEND",
])
def test_full_envelope_required(raw):
    r = Reply("")
    r.raw = raw
    result = decode_exact_navigation_v3(r, "打开日历两次", lambda: False)
    assert result.status == "invalid" and result.steps == ()


def test_cancel_during_complete_transport_never_commits():
    r = Reply("OPEN:MAIL")
    result = decode_exact_navigation_v3(r, "打开邮件", lambda: bool(r.prompts))
    assert result.status == "cancelled" and result.steps == ()
