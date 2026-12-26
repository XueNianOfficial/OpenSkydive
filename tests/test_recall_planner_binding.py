"""No weights required. Compare callback payloads against the fully bound plan."""

from types import SimpleNamespace

import pytest

from openskydive.duplex.fast_planner import stream_qwen_plan


class FakeQwen:
    """Drive the same cumulative-text callback as Qwen.generate_stream_json."""

    def __init__(self, raw, *, final=None):
        self.raw = raw
        self.final = final
        self.finished = False
        self.progress = 0
        self.tok = SimpleNamespace(apply_chat_template=lambda *args, **kw: "prompt")

    def generate_stream_json(self, prompt, max_new_tokens, stop_fn, cancel_check):
        text = ""
        for ch in self.raw[:max_new_tokens]:
            if cancel_check is not None and cancel_check():
                break
            text += ch
            self.progress = len(text)
            if stop_fn(text):
                break
        self.finished = True
        return self.final if self.final is not None else text, self.progress


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize(
    ("request_text", "raw", "field", "values"),
    [
        (
            "打开记事本写入「甲」，再打开便签写入「乙」",
            "记事本|写入|便签|写入",
            "text",
            ["甲", "乙"],
        ),
        (
            "打开计算器计算1+1=，再计算2+2=",
            "计算器|计算|计算",
            "expr",
            ["1+1=", "2+2="],
        ),
        ("打开设置把滑块调到20%，再调到70%", "设置|滑块|滑块", "percent", [20, 70]),
    ],
)
def test_bind_arguments_only_after_complete_plan(
    request_text, raw, field, values, streaming
):
    model = FakeQwen(raw)
    events = []
    steps, decoded, _ = stream_qwen_plan(
        model,
        request_text,
        lambda step: events.append((model.finished, step)),
        streaming=streaming,
    )
    assert decoded == raw
    assert [step for _, step in events] == steps
    assert [
        getattr(step, field) for step in steps if getattr(step, field) is not None
    ] == values
    assert [step for done, step in events if not done] == (
        steps[:1] if streaming else []
    )


@pytest.mark.parametrize(
    ("raw", "cap"),
    [
        ("记事本|写入|未知", 40),
        ("记事本|写入|便签|写入", len("记事本|写入|便签")),
        ("记事本|写入|", 40),
        ("记事本|写入| |便签", 40),
        ("记事本|写入|停止", 40),
        ("记事本|写入|-", 40),
    ],
)
def test_failed_suffix_never_publishes_argument_or_later_steps(raw, cap):
    sent = []
    with pytest.raises(ValueError):
        stream_qwen_plan(
            FakeQwen(raw),
            "打开记事本写入「甲」再去便签",
            sent.append,
            max_new_tokens=cap,
        )
    assert [step.token for step in sent] == ["记事本"]


@pytest.mark.parametrize("raw", ["-", "停止"])
def test_standalone_stop_is_a_valid_empty_plan(raw):
    sent = []
    result, _, _ = stream_qwen_plan(FakeQwen(raw), "打开便签", sent.append)
    assert result == sent == []


def test_transient_cancellation_cannot_revive_an_unfinished_request():
    model = FakeQwen("记事本|写入|便签|写入")
    sent = []

    def cancel_once():
        return not model.finished and model.progress == len("记事本|写入")

    result, _, _ = stream_qwen_plan(
        model, "记事本写入「甲」，便签写入「乙」", sent.append, cancel_once
    )
    assert result == []
    assert [step.token for step in sent] == ["记事本"]


def test_cancel_during_decode_keeps_only_the_stable_prefix():
    model = FakeQwen("日历|记事本|写入|便签|写入")
    sent = []
    result, _, _ = stream_qwen_plan(
        model,
        "先看日历，打开记事本写入「甲」，再打开便签写入「乙」",
        sent.append,
        lambda: model.progress >= len("日历|记事本|写入|便签|"),
    )
    assert result == []
    assert [step.token for step in sent] == ["日历", "记事本"]


def test_cancel_during_final_delivery_stops_the_remaining_actions():
    sent = []
    result, _, _ = stream_qwen_plan(
        FakeQwen("记事本|写入|便签|写入"),
        "打开记事本写入「甲」再打开便签写入「乙」",
        sent.append,
        lambda: len(sent) >= 2,
    )
    assert [step.token for step in sent] == ["记事本", "写入"]
    assert sent[-1].text == "甲"
    assert result == []


@pytest.mark.parametrize("final", ["日历|写入", "记事本|便签"])
def test_disagreeing_final_sequence_cannot_rewrite_the_observed_prefix(final):
    sent = []
    with pytest.raises(ValueError):
        stream_qwen_plan(
            FakeQwen("记事本|写入|", final=final), "记事本写入「甲」", sent.append
        )
    assert [step.token for step in sent] == ["记事本"]


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize(
    ("text", "raw"),
    [
        ("记事本写入「甲」，便签写入「乙」", "记事本|写入"),
        ("打开记事本写入「甲」", "记事本|写入|便签|写入"),
        ("计算器算1+1=，再算2+2=", "计算器|计算"),
        ("计算器算1+1=", "计算器|计算|计算"),
        ("打开设置滑块20%，再滑到70%", "设置|滑块"),
        ("打开设置滑块20%", "设置|滑块|滑块"),
    ],
)
def test_unmatched_argument_count_cannot_reuse_or_drop_values(streaming, text, raw):
    sent = []
    with pytest.raises(ValueError, match="Ambiguous argument count"):
        stream_qwen_plan(FakeQwen(raw), text, sent.append, streaming=streaming)
    assert [s.token for s in sent] == ([raw.split("|")[0]] if streaming else [])
