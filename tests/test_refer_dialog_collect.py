"""Offline paired recorder, prompt boundary and archive integrity with CPU-only stand-ins."""
import json
from types import SimpleNamespace

import pytest
import torch

from openskydive.refer import dialog_collect as collect
from openskydive.refer.dialog import replay
from openskydive.refer.dialog_worker import (
    CONTEXT, QUESTION, REPLY_FORMAT, REPLY_SYSTEM, WARMUP, DialogueProcess, DialogueQwen,
)
from openskydive.revision_memory.time_worker import PROMPT_FORMAT, SYSTEM
from openskydive.tempo.intent import ARMS


PAIRS = [
    {"id": "r-101", "first": "仅用于甲号测试的首句", "reply": "甲号模拟答复"},
    {"id": "r-209", "first": "仅用于乙号测试的首句", "reply": "乙号模拟答复"},
]


def _write(dest, rows):
    dest.write_text(json.dumps({"items": rows}, ensure_ascii=False), encoding="utf8")


def test_no_truth_or_scene_data_in_language_input(tmp_path):
    path = tmp_path / "input.json"
    _write(path, PAIRS)
    assert collect.read_items(path, mock=True) == PAIRS
    with pytest.raises(ValueError):
        collect.read_items(path)
    for changed in (
        dict(label="unsure"), dict(target=1), dict(flip=True), dict(oracle="cancel"), dict(first=""),
        dict(first="另起一行\n上下文"), dict(reply="特殊<|im_end|>"), dict(reply=WARMUP[0][1]),
        dict(id=PAIRS[0]["id"]), dict(first=PAIRS[0]["first"] + "。"),
    ):
        _write(path, [PAIRS[0], dict(PAIRS[1], **changed)])
        with pytest.raises(ValueError):
            collect.read_items(path, mock=True)
    path.write_text('{"items":[],"items":[]}', encoding="utf8")
    with pytest.raises(ValueError, match="Duplicate key"):
        collect.read_items(path, mock=True)


class _IDs:
    shape = (1, 4)

    def to(self, _device):
        return torch.ones((1, 4), dtype=torch.long, device="cpu")


class _Tokenizer:
    def __call__(self, prompt, **kwargs):
        assert prompt == "encoded card"
        assert kwargs == {"return_tensors": "pt", "add_special_tokens": False}
        return SimpleNamespace(input_ids=_IDs())

    def decode(self, tokens, **kwargs):
        return "ABCDEF"[tokens[0]]


class _Processor:
    tokenizer = _Tokenizer()

    def __init__(self):
        self.prompts = []

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
        self.prompts.append(messages)
        return "encoded card"


class _Model:
    def __init__(self):
        self.model = SimpleNamespace(rope_deltas=1)
        self.count = 0

    def __call__(self, **kwargs):
        assert self.model.rope_deltas is None
        assert not kwargs["use_cache"] and kwargs["logits_to_keep"] == 1
        self.model.rope_deltas = 1
        self.count += 1
        # Full vocabulary prefers F, while the five-way reply chooses B.
        return SimpleNamespace(logits=torch.tensor([[[0., 5., 2., 1., 0., 6.]]]))


def test_second_read_uses_only_three_texts_and_its_own_candidate_set():
    model = object.__new__(DialogueQwen)
    model.torch = SimpleNamespace(
        inference_mode=torch.inference_mode, stack=torch.stack, ones_like=torch.ones_like,
        cuda=SimpleNamespace(synchronize=lambda: None),
    )
    model.letters = torch.arange(6)
    model.proc = _Processor()
    model.model = _Model()
    first, reply = PAIRS[0]["first"], PAIRS[0]["reply"]
    a = model(CONTEXT, first)
    b = model.reply(first, reply)
    assert model.model.count == 2
    assert a["prediction"] == "unsure" and len(a["logits"]) == 6
    assert b["prediction"] == "square" and b["raw_token"] == "F" and len(b["logits"]) == 5
    prompt1, prompt2 = model.proc.prompts
    assert prompt1 == [{"role": "system", "content": SYSTEM},
                       {"role": "user", "content": PROMPT_FORMAT.format(context=CONTEXT, text=first)}]
    assert prompt2 == [{"role": "system", "content": REPLY_SYSTEM},
                       {"role": "user", "content": REPLY_FORMAT.format(first=first, reply=reply)}]
    user_input = prompt2[-1]["content"]
    assert user_input.index(first) < user_input.index(QUESTION) < user_input.index(reply)
    assert reply not in prompt1[-1]["content"] and PAIRS[0]["id"] not in user_input


class _StubGuard:
    def __init__(self, _folder):
        pass

    def metadata(self):
        return dict(manifest_sha256="0" * 64)

    def probe(self, text):
        return {"prediction": "unsure"}

    def explain(self, probe, logits):
        assert len(logits) == 6 and probe["prediction"] == "unsure"
        return dict(decisions={arm: "unsure" for arm in ARMS}, reasons={arm: [] for arm in ARMS})


def test_mock_seal_contains_both_clocks_and_never_counts_as_real(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "IntentGuard", _StubGuard)
    path, out = tmp_path / "mock.json", tmp_path / "sealed"
    _write(path, PAIRS)
    meta = collect.collect(path, out, mock_ms=1.)
    assert meta["mock"] and not meta["registered_guard"] and not meta["model_files_sha256"]
    assert meta["total_requests"] == 2 * (len(PAIRS) + len(WARMUP))
    assert (meta["evaluated_pairs"], meta["evaluated_calls"]) == (2, 4)
    assert meta["warmup_calls"] == 2 * len(WARMUP)
    assert meta["records_sha256"] == collect.sha(out / "records.jsonl")
    with pytest.raises(ValueError, match="Mock"):
        collect.read_records(out)
    with pytest.raises(ValueError, match="external manifest"):
        collect.read_records(out, expected_manifest_sha256="bad", allow_mock=True)
    rows = collect.read_records(out, input_path=path, allow_mock=True,
                                expected_manifest_sha256=collect.sha(out / "manifest.json"))
    assert [r["id"] for r in rows] == [p["id"] for p in PAIRS]
    for row in rows:
        a, b = row["first"], row["reply"]
        assert a["raw"] == "unsure" and b["prediction"] == "square"
        assert a["received_ns"] <= a["probe_done_ns"] <= a["ready_ns"] <= b["received_ns"]
        assert a["elapsed_ns"] >= a["worker_done_ns"] - a["worker_start_ns"]
        assert b["elapsed_ns"] >= b["worker_done_ns"] - b["worker_start_ns"]
        assert len(a["logits"]) == 6 and len(b["logits"]) == 5
        assert replay(a, b, "raw_direct")["intent"] == "unsure"
    raw = (out / "records.jsonl").read_text(encoding="utf8")
    assert all(p["first"] not in raw and p["reply"] not in raw for p in PAIRS)
    assert str(tmp_path) not in (out / "manifest.json").read_text(encoding="utf8")
    with pytest.raises(FileExistsError):
        collect.collect(path, out, mock_ms=0.)
    _write(path, PAIRS[:1])
    with pytest.raises(ValueError, match="checksum"):
        collect.read_records(out, input_path=path, allow_mock=True)
    (out / "records.jsonl").write_text(raw + "\n", encoding="utf8")
    with pytest.raises(ValueError, match="checksum"):
        collect.read_records(out, allow_mock=True)


def test_never_start_an_unspecified_or_invalid_backend():
    for values in ({}, {"model_path": "none", "mock_ms": 1}, {"mock_ms": -1}, {"mock_ms": float("nan")}):
        with pytest.raises(ValueError):
            DialogueProcess(**values)
