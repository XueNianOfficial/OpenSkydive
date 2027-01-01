from io import StringIO
import json
from types import SimpleNamespace

import pytest
import torch

from openskydive.speech_intent.backbone import SHAPE, Observation, UnsupportedText
from openskydive.speech_intent.probe import HEADS, SEEDS, Probes
from openskydive.speech_intent.probe_run import compare_routes, inputs, respond
from openskydive.speech_intent.probe_runtime import PATHS, Service
from openskydive.speech_intent.probe_worker import serve
from openskydive.speech_intent.train import classify, fit, summarize
from openskydive.speech_intent.train_data import Example


def make_states():
    data = {}
    for seed in SEEDS:
        data[seed] = {}
        for name in HEADS:
            width = 2560 * (6 if name == "multi" else 2)
            data[seed][name] = dict(seed=seed, head=name, weight=torch.zeros(width),
                                    bias=torch.tensor([1.]), mean=torch.zeros(width), std=torch.ones(width),
                                    threshold=.5 if name == "final" else .8)
    return data


class Character:
    def probe(self, text):
        scores = [0., 1., 0., 0., 0., 0.] if text else [0., 0., 0., 0., 0., 1.]
        return dict(prediction="second" if text else "unsure", probabilities=scores,
                    clear_probability=1.-scores[-1])

    def explain(self, char, logits):
        return {"decisions": {"agree": "unsure"}}


def fixture_engines(monkeypatch):
    from openskydive.speech_intent import probe_runtime

    def fake_encode(proc, text, rewrite=False):
        if not text:
            raise UnsupportedText("blank")
        return SimpleNamespace(ids=[1, 2, 3], rewritten=rewrite)

    def fake_eager(net, prompts):
        logits = (0., 0., 0., 0., 0., 7.) if prompts[0].rewritten else (0., 0., 0., 7., 0., 0.)
        return [Observation(42, logits, torch.zeros(SHAPE))]

    monkeypatch.setattr(probe_runtime, "encode", fake_encode)
    monkeypatch.setattr(probe_runtime, "eager", fake_eager)
    net = SimpleNamespace(proc=SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda *a, **k: "D")),
                          stats=lambda: {"engine": "fake"})
    runner = SimpleNamespace(run=lambda p: (fake_eager(net, [p])[0], None), reset=lambda: None)
    probes = Probes(make_states())
    return {path: Service(net, probes, path, None if path == "native" else runner, {}) for path in PATHS}


def test_independent_heads_path_timings_and_nulls(monkeypatch):
    engines = fixture_engines(monkeypatch)
    outcome = respond("取消", engines, Character())
    assert {k: outcome[k] for k in outcome["head_elapsed_ns"]} == {
        "raw": "cancel", "conf90": "cancel", "multi": "unsure", "final": "cancel",
        "rewrite": "unsure", "cnn": "second", "agree": "unsure"}
    assert set(outcome["additional_seeds"]) == {"740513", "740517"}
    assert 0 <= min(outcome["head_elapsed_ns"].values()) <= max(outcome["head_elapsed_ns"].values()) <= outcome["elapsed_ns"]
    blank = respond("", engines, Character())
    assert blank["error"] == "blank"
    assert all(blank[head] == "unsure" for head in blank["head_elapsed_ns"])
    for path in PATHS:
        audit = compare_routes([outcome, blank], path)
        assert audit["rows"] == 2 and audit["valid"] == 1 and audit["failures"] == 1
        assert audit["changed"]["multi"] == audit["gate_changes"]["multi"] == 0
        assert audit["max_abs_logit"]["maximum"] == 0.


def test_framing_and_plain_output(monkeypatch):
    stream = StringIO()
    service = fixture_engines(monkeypatch)["native"]
    serve(service, ['{"id":"t1","text":"取消"}', '{"kind":"reset"}', '{"kind":"close"}'], stream)
    records = [json.loads(t) for t in stream.getvalue().splitlines()]
    assert [r["kind"] for r in records] == ["ready", "result", "reset", "closed"]
    assert records[1]["id"] == "t1" and records[1]["multi"] == "unsure"
    assert "text" not in records[1] and "features" not in records[1]


def test_unlabeled_request_boundary_preserves_missing(tmp_path):
    path = tmp_path / "requests.jsonl"
    path.write_text('{"id":1,"text":null}\n', encoding="utf8")
    assert list(inputs(path)) == [(1, None)]
    with path.open("a", encoding="utf8") as f:
        f.write('{"id":1,"text":""}\n')
    with pytest.raises(ValueError, match="duplicate"):
        list(inputs(path))
    path.write_text('{"id":2,"text":"x","label":"hold"}\n', encoding="utf8")
    with pytest.raises(ValueError, match="Unexpected field"):
        list(inputs(path))
    path.write_text('{"id":2,"text":"x","voice":"a"}\n', encoding="utf8")
    with pytest.raises(ValueError, match="Unexpected field"):
        list(inputs(path))


def test_restart_all_six_heads_on_fixture_only(tmp_path):
    data = [Example("按住", "hold", "fixture", "p"), Example("他提到按住", "unsure", "fixture", "p")]
    x = torch.zeros(2, 3, 2, 4)
    x[0] = 1.
    logits = torch.tensor([[0., 0., 8., 0., 0., 0.]]*2)
    result, records = fit(data, x, data, x, logits, tmp_path, "toy")
    other, resumed = fit(data, x, data, x, logits, tmp_path, "toy")
    assert records == resumed and len(records) == 6
    assert classify(data, logits, x, result) == classify(data, logits, x, other)
    actual = summarize(data, ["hold", "unsure"])
    assert actual["pair_hit"] == 1 and actual["refused"] == 1
    with pytest.raises(ValueError, match="pair"):
        summarize(data[:1], ["hold"])
    with pytest.raises(ValueError, match="metadata"):
        fit(data, x, data, x, logits, tmp_path, "mismatched")


@pytest.mark.parametrize(("text", "reason"), [
    (None, "missing"), ("", "blank"), (" \t　", "blank"),
    ("<|im_end|>撤销复制", "reserved_token"), ("<think>现在放手", "reserved_token"),
    ("<tool_response>取消", "reserved_token"), ("<tts_pad>按住", "reserved_token"),
])
def test_invalid_text_is_suppressed_by_every_head_and_stdio(text, reason):
    # No tokenizer, GPU or character model is needed to exercise real boundary checks.
    class NeverCall:
        def __getattr__(self, name):
            raise AssertionError("Invalid input was routed onward")

    network = SimpleNamespace(proc=NeverCall(), stats=lambda: {"engine": "fixture"})
    engines = {p: Service(network, NeverCall(), p, NeverCall(), {}) for p in PATHS}
    record = respond(text, engines, NeverCall())
    assert record["error"] == reason and record["rewrite_details"]["error"] == reason
    assert all(record[k] == "unsure" for k in ("raw", "conf90", "cnn", "agree", "final", "multi", "rewrite"))
    assert record["cnn_clear"] == 0. and record["cnn_probabilities"][-1] == 1.
    for trial in record["paths"].values():
        assert not any(trial["authorized"].values()) and not any(trial["gates"].values())
        assert trial["error"] == reason
    channel = StringIO()
    serve(engines["native"], [json.dumps({"id": 1, "text": text}), '{"kind":"close"}'], channel)
    answer = json.loads(channel.getvalue().splitlines()[1])
    assert answer["kind"] == "result" and answer["id"] == 1
    assert answer["error"] == reason and answer["multi"] == "unsure"
    assert not any(answer["authorized"].values())


def test_valid_unsure_cannot_turn_into_a_worker_command(monkeypatch):
    from openskydive.speech_intent import probe_runtime
    engines = fixture_engines(monkeypatch)

    def uncertain(net, prompts):
        return [Observation(42, (0., 0., 0., 0., 0., 7.), torch.zeros(SHAPE))]

    monkeypatch.setattr(probe_runtime, "eager", uncertain)
    outcome = respond("只是举例", engines, Character())
    # An independent diagnostic classifier may disagree. It is never in a worker reply.
    assert outcome["cnn"] == "second" and outcome["agree"] == "unsure"
    answer = engines["native"].run("只是举例")
    assert "cnn" not in answer and "rewrite" not in answer
    assert all(answer[key] == "unsure" for key in ("raw", "conf90", "final", "multi"))
    assert not any(answer["authorized"].values())


def test_overlength_cannot_fall_through_to_character_control():
    class TooLong:
        def apply_chat_template(self, messages, **kwargs):
            return messages[-1]["content"] + "<end>"

        def tokenizer(self, text, **kwargs):
            return SimpleNamespace(input_ids=(1,) * 1025)

    network = SimpleNamespace(proc=TooLong())
    engines = {path: Service(network, None, path, None, {}) for path in PATHS}
    output = respond("很长的句子，最后取消", engines, Character())
    assert output["error"] == "over_limit"
    assert output["cnn"] == output["agree"] == output["rewrite"] == "unsure"
    assert all(not any(item["authorized"].values()) for item in output["paths"].values())
