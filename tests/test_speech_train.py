from types import SimpleNamespace

import pytest
import torch

from openskydive.speech_intent.backbone import SHAPE, Observation, UnsupportedText, encode
from openskydive.speech_intent.probe import (HEADS, choose, scores, threshold, train_head, veto)
from openskydive.speech_intent.train_data import (Example, SPLITS, corpus, identity, load_corpus,
                                                  write_corpus)
from openskydive.speech_intent.train_store import (lock, pack, save, shard, tensors, verify,
                                                   write_json)


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return messages[0]["content"] + "\n" + messages[1]["content"].rstrip() + "<END><ASSISTANT>"

    def tokenizer(self, s, **kwargs):
        assert kwargs == dict(add_special_tokens=False, return_offsets_mapping=True)
        return SimpleNamespace(input_ids=list(map(ord, s)), offset_mapping=[(i, i+1) for i in range(len(s))])


def test_user_end_is_not_generation_prompt_or_first_occurrence():
    for rewrite in (True, False):
        p = encode(Tokenizer(), "第一，还是第二？  ", rewrite=rewrite)
        assert p.ids[p.user_end] == ord("？")
        assert p.ids[p.positions[-1]] == ord(">")
    for text in (None, "", "  ", "<|im_start|>", "取消<think>", "</tool_call>拖动", "<tts_pad>", "停"*2000):
        with pytest.raises(UnsupportedText):
            encode(Tokenizer(), text)


def test_corpus_provenance_pairing_and_overlap(tmp_path):
    out = tmp_path / "corpus"
    write_corpus(out)
    base = corpus()
    seen = set()
    for split, size in zip(SPLITS, (29000, 3600, 3600), strict=True):
        rows = load_corpus(out, split)
        assert rows == base[split] and len(rows) == size
        pairs = {}
        for row in rows:
            norm = identity(row.text)
            assert norm and norm not in seen
            seen.add(norm)
            if row.pair:
                pairs.setdefault(row.pair, []).append(row.label)
        assert all(len(labels) == 2 and labels.count("unsure") == 1 for labels in pairs.values())
    with pytest.raises(FileExistsError):
        write_corpus(out)
    with pytest.raises(ValueError):
        load_corpus(out, "blind")


def test_grid_boundary_and_veto_only():
    s = torch.tensor([0., .1, .0] + [.5]*98)
    selected = torch.tensor([True, True, False] + [True]*98)
    assert threshold(s, selected) == .1
    assert threshold(s[:99], selected[:99]) == 0.
    assert threshold(torch.tensor([.5]), torch.tensor([True])) == .5
    with pytest.raises(ValueError):
        threshold(s, torch.zeros_like(selected))
    cutoffs = {"multi": .5, "final": .7}
    decisions, confidence = choose([0., 0., 0., 1., 0., 0.], {"multi": .5, "final": .6}, cutoffs)
    assert confidence < .9
    assert decisions == dict(raw="cancel", conf90="unsure", multi="cancel", final="unsure")
    assert veto("unsure", 1., 0.) == "unsure"
    with pytest.raises(ValueError):
        veto("hold", float("nan"), .2)


def test_layer_ablation_and_reproducible_training():
    gen = torch.Generator().manual_seed(986)
    x = torch.randn(256, 3, 2, 5, generator=gen)
    y = (x[:, 0, 0, 0] > 0).long()
    altered = x.clone()
    altered[:, :2] *= -1
    for head in HEADS:
        a = train_head(x, y, head, 740511)
        b = train_head(x, y, head, 740511)
        assert torch.equal(a["weight"], b["weight"])
        assert torch.equal(scores(a, x), scores(a, altered)) == (head == "final")
        assert a["weight"].numel() == (10 if head == "final" else 30)


def test_atomic_shards_and_restart_validate_inputs_and_payload(tmp_path):
    folder = tmp_path / "features"
    code = lock(folder, {"mode": "fixture"})
    assert lock(folder, {"mode": "fixture"}) == code
    with pytest.raises(ValueError, match="mix"):
        lock(folder, {"mode": "another"})
    rows = [Example(str(i), "unsure", "fixture") for i in range(2)]
    readings = [(Observation(27, (1.,) * 6, torch.ones(SHAPE, dtype=torch.bfloat16)), 260, "prefix")] * 2
    block = pack(readings, rows, 0, 2, code)
    block["elapsed_ns"] = 10
    path = shard(folder, "train", 0)
    first = save(path, block, rows, 0, 2, code)
    with pytest.raises(FileExistsError):
        save(path, block, rows, 0, 2, code)
    with pytest.raises(ValueError, match="rows"):
        verify(path, rows[::-1], 0, 2, code)
    # Simulate a crash immediately after publishing the .pt, before the sidecar.
    elsewhere = shard(folder, "dev", 0)
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(path.read_bytes())
    assert verify(elsewhere, rows, 0, 2, code, recovering=True)[1] == first
    write_json(folder / "complete.json", dict(run=code, splits={"train": [first]}))
    states, logits = tensors(folder, "train", rows)
    assert torch.equal(states, block["features"]) and torch.equal(logits, block["logits"])
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        verify(path, rows, 0, 2, code)


def test_features_must_be_finite_and_complete():
    rows = [Example("按住", "hold", "fixture")]
    r = Observation(1, (1.,) * 6, torch.full(SHAPE, float("nan"), dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        pack([(r, 251, "prefix")], rows, 0, 1, "temporary")
    with pytest.raises(ValueError):
        pack([], rows, 0, 1, "temporary")
