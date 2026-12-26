import pytest

from openskydive.duplex.plan_ir_v3 import PlanIRValidationError
from openskydive.duplex.revision_navigation_v3 import build_revision_navigation_ledger
from openskydive.duplex.v3_language_route import decode_revision_navigation_v3
from tools.duplex_navigation_revision_probe import Stub, candidates, load_rows

@pytest.mark.parametrize("row", load_rows("development"), ids=lambda row: row["id"])
def test_development_oracle(row):
    if row["label"] == "explicit":
        result = decode_revision_navigation_v3(Stub(row["expect"]), row["text"], lambda: False)
        assert result.status == "ready"
        assert tuple(s[1] for s in result.steps) == tuple(row["expect"])
    for wrong in candidates(row):
        stub = Stub(wrong)
        result = decode_revision_navigation_v3(stub, row["text"], lambda: False)
        assert result.steps == ()
        if row["label"] != "explicit":
            assert result.status == "abstain" and not stub.calls
        else:
            assert result.status == "invalid" and stub.calls == 1


@pytest.mark.parametrize("text", [
    "打开日历 然后", "打开邮件，打开便签，然后关闭设置",
    "打开设置，然后打开日历，并且发送邮件",
    "请打开日历？", "打开两次云盘一下",
    "连续打开邮件一次", "重复打开终端",
    "打开终端后运行命令，再打开便签",
    "打开日历；之前的计划作废；把邮件设成常用",
    "先打开日历；刚才的计划作废；刚才的计划作废；打开邮件",
    "打开日历，打开云盘，只保留打开邮件的步骤",
    "打开日历，再去云盘，只保留打开日历的步骤，然后打开便签",
    "打开日历，改成只打开云盘，然后打开便签",
    "打开日历，打开云盘，不对，改为打开便签",
    "打开日历，算了，改成关闭邮件",
    "打开「邮件」", "请写下打开日历，然后只打开邮件",
    "打开邮件然后再", "打开日历后再帮我删除文件",
    "打开日历、邮件各一次", "打开日历\n打开邮件",
    "打开日历；" * 24 + "打开邮件；刚才的计划作废；打开便签",
])
def test_no_partial_matching_or_unresolved_revision(text):
    with pytest.raises(PlanIRValidationError):
        build_revision_navigation_ledger(text)
    stub = Stub(("calendar", "mail"))
    result = decode_revision_navigation_v3(stub, text, lambda: False)
    assert result.status == "abstain" and not result.steps and not stub.calls


@pytest.mark.parametrize("form", ("打开{n}日历", "打开日历{n}"))
@pytest.mark.parametrize("n", ("两次", "二次", "2 次", "两遍"))
def test_count_and_boundary(form, n):
    ledger = build_revision_navigation_ledger(form.format(n=n) + "随后打开一下设置")
    assert ledger.required_opens == ("calendar", "calendar", "settings")
    assert dict(ledger.open_allowance) == {"calendar": 2, "settings": 1}


def test_terminal_filter_preserves_all_source_occurrences_and_only_new_plan_reaches_model():
    text = "打开设置两次，然后打开日历，打开设置；只保留打开设置的操作"
    ledger = build_revision_navigation_ledger(text)
    assert ledger.required_opens == ("settings",)*3
    assert ledger.planner_text == "打开设置两次，打开设置"
    assert dict(ledger.open_allowance) == {"settings": 3}
    stub = Stub(("settings",)*3)
    prompts = []
    old = stub.generate_stream_json
    def capture(prompt, *args):
        prompts.append(prompt)
        return old(prompt, *args)
    stub.generate_stream_json = capture
    assert decode_revision_navigation_v3(stub, text, lambda: False).status == "ready"
    assert "日历" not in prompts[0] and "OPEN:CALENDAR" not in prompts[0]
    assert decode_revision_navigation_v3(Stub(("settings",)), text, lambda: False).status == "invalid"


def test_transport_still_requires_completion_and_live_request():
    stub = Stub(("mail",))
    text = "打开日历，算了，改为打开邮件"
    assert decode_revision_navigation_v3(stub, text, lambda: bool(stub.calls)).status == "cancelled"
    for bad in ("PLAN\nOPEN:MAIL", "PLAN\nOPEN:MAIL\nEND\nOPEN:CALENDAR", "STOP\nEND"):
        stub = Stub(("mail",))
        stub.raw = bad
        assert decode_revision_navigation_v3(stub, text, lambda: False).status == "invalid"
