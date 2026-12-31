"""Text branch contract. No private weights, blind inputs, GPU, or real actions required."""
from collections import Counter, defaultdict
import itertools
import json

import pytest
import torch

from openskydive.revision_memory.time_worker import LABELS, PROMPT_SHA, TemporalProcess
from openskydive.tempo.intent import (
    ARMS, MAX_LENGTH, SEEDS, TAG_COUNT, TAG_SHA, VERSION, IntentGuard, IntentNet, file_sha,
    normalize, probabilities, tags,
)
from openskydive.tempo.intent_data import SPLITS, digest, examples, identity
from openskydive.tempo.intent_train import calibrate, loss_fn


def _fake_weights(tmp_path):
    weights = {}
    with torch.random.fork_rng(devices=[]):
        for seed in SEEDS:
            torch.manual_seed(seed)
            path = tmp_path / f"{seed}.pt"
            model = IntentNet(1, True)
            torch.save(dict(
                version=VERSION, use_tags=True, seed=seed, state_dict=model.state_dict(),
            ), path)
            weights[str(seed)] = file_sha(path)
    manifest = dict(
        labels=LABELS, version=VERSION, tag_sha256=TAG_SHA, prompt_sha256=PROMPT_SHA, seeds=SEEDS,
        use_tags=True, vocab={"一": 2}, cutoff=.7, weights=weights,
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")


def _probe(label, p=.95):
    return dict(prediction=label, clear_probability=p, lexical_targets=[label], lexical_reasons=[])


def _logits(label):
    return [20. if k == label else -40. for k in LABELS]


def test_all_arms_can_only_veto_and_preserve_explicit_hold(tmp_path):
    _fake_weights(tmp_path)
    guard = IntentGuard(tmp_path)
    assert LABELS == ("first", "second", "hold", "cancel", "time", "unsure")
    assert ARMS == ("raw", "confidence", "lexical", "learned", "agree", "reject")
    for raw, local in itertools.product(LABELS, repeat=2):
        decisions = guard.decide(_probe(local), _logits(raw))
        assert set(decisions.values()) <= {raw, "unsure"}
        assert decisions["raw"] == decisions["confidence"] == decisions["learned"] == raw
        assert decisions["agree"] == (raw if raw == local else "unsure")
        assert decisions["reject"] == "unsure"
    assert guard.decide(_probe("hold"), _logits("hold"))["agree"] == "hold"
    assert guard.decide(_probe("hold"), _logits("cancel"))["agree"] == "unsure"
    # An independent vote to cancel cannot turn uncertainty into permission.
    assert set(guard.decide(_probe("cancel"), _logits("unsure")).values()) == {"unsure"}


def test_gates_have_independent_thresholds_and_auditable_reasons(tmp_path):
    _fake_weights(tmp_path)
    guard = IntentGuard(tmp_path)
    weak = guard.explain(_probe("second", .69999), _logits("second"))
    assert weak["decisions"]["lexical"] == weak["decisions"]["confidence"] == "second"
    assert weak["decisions"]["agree"] == weak["decisions"]["learned"] == "unsure"
    assert "below_clear_cutoff" in weak["reasons"]["agree"]
    local = dict(_probe("first", .7), lexical_reasons=["question"])
    tie = guard.explain(local, [10000.] * len(LABELS))
    assert tie["decisions"]["agree"] == tie["decisions"]["raw"] == "first"
    assert tie["decisions"]["confidence"] == tie["decisions"]["lexical"] == "unsure"
    assert tie["qwen_confidence"] == pytest.approx(1 / len(LABELS))
    for bad in ([], [0.] * 5, [0.] * 7, [float("nan")] * 6, [float("inf")] * 6):
        with pytest.raises(ValueError):
            guard.decide(local, bad)


def test_loaded_models_read_text_only_and_refuse_overlong_corrections(tmp_path):
    _fake_weights(tmp_path)
    guard = IntentGuard(tmp_path)
    text = "先 等１秒"
    local = guard.probe(text)
    assert local == guard.probe("先等1秒")
    assert len(local["seed_predictions"]) == len(local["seed_probabilities"]) == 3
    assert sum(local["probabilities"]) == pytest.approx(1.)
    assert guard.metadata()["manifest_sha256"] == file_sha(tmp_path / "manifest.json")
    assert "vocab" not in guard.metadata()
    for text in ("  ", "第一张" * MAX_LENGTH + "其实请撤销"):
        local = guard.probe(text)
        assert local["prediction"] == "unsure"
        decisions = guard.decide(local, _logits("first"))
        assert all(decisions[k] == "unsure" for k in ("learned", "lexical", "agree"))
    with pytest.raises(TypeError):
        guard.probe("放到第一张", label="first")
    (tmp_path / f"{SEEDS[0]}.pt").write_bytes(b"bad model")
    with pytest.raises(ValueError, match="hash"):
        IntentGuard(tmp_path)


@pytest.mark.parametrize(("sentence", "targets", "ambiguous"), [
    ("放到第１次闪的", ["first"], False),
    ("放到一秒前亮的那张", ["time"], False),
    ("先等一秒别松手", ["hold"], False),
    ("取消这次拖动", ["cancel"], False),
    ("不是第一张，而是第二张", ["first", "second"], False),
    ("第二张还是第一张？", ["first", "second"], True),
    ("把它放到那里", [], True),
    ("有人说要放到第二张", ["second"], True),
    ("选亮了一秒的卡", [], True),
])
def test_lexical_features(sentence, targets, ambiguous):
    chars, evidence, reasons = tags(normalize(sentence))
    assert len(chars) == len(normalize(sentence))
    assert evidence == targets
    assert bool(reasons) == ambiguous


def test_factorization_and_padding_and_lexical_ablation():
    all_unsure = torch.full((4,), LABELS.index("unsure"))
    logits = torch.zeros((4, len(LABELS)))
    assert torch.isfinite(loss_fn(logits, all_unsure))
    assert probabilities(logits)[0].tolist() == pytest.approx([.1] * 5 + [.5])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        ids = torch.tensor([[1, 2, 3, 2]])
        spans = torch.ones((1, 4, TAG_COUNT))
        for tagged in (True, False):
            model = IntentNet(2, tagged).eval()
            output = model(ids, spans)
            longer = model(torch.nn.functional.pad(ids, (0, 4)), torch.nn.functional.pad(spans, (0, 0, 0, 4)))
            torch.testing.assert_close(output, longer, atol=1e-5, rtol=1e-5)
            if not tagged:
                torch.testing.assert_close(output, model(ids, torch.zeros_like(spans)))


def test_threshold_is_largest_meeting_per_class_and_total_or_reports_failure():
    y = torch.arange(6).repeat_interleave(100)
    scores = torch.zeros((len(y), 6))
    scores[:, -1] = .0625
    scores[:4, -1] = .25  # Overall success 99.2%, first-class success only 96%.
    record = calibrate(scores, y)
    assert record["feasible"] and record["cutoff"] == .7
    scores[:4, -1] = .75
    record = calibrate(scores, y)
    assert not record["feasible"] and record["cutoff"] == .5


def test_original_corpus_disjoint_and_paired():
    seen = set()
    for split, size, sha in zip(SPLITS, (3200, 400, 400),
                                ("a86542523544", "e55201dbd674", "6b5118adbad8"), strict=True):
        rows = examples(split)
        assert digest(rows).startswith(sha)
        counts = Counter(e.label for e in rows)
        assert all(counts[label] == size for label in LABELS[:-1])
        assert counts["unsure"] == size * 5 // 2
        pairs = defaultdict(list)
        for row in rows:
            key = identity(row.text)
            assert key and key not in seen
            seen.add(key)
            if row.pair:
                pairs[row.pair].append(row.label)
        assert len(pairs) == counts["unsure"]
        assert all(len(labels) == 2 and labels.count("unsure") == 1 for labels in pairs.values())


def test_one_mock_request_is_shared_by_all_strategies(tmp_path):
    _fake_weights(tmp_path)
    guard = IntentGuard(tmp_path)
    text = "选刚才一秒前亮的"
    with TemporalProcess(mock_ms=2) as worker:
        future = worker.request("正在按住素材的副本向第一次亮过的卡片拖动，尚未松开鼠标。", text)
        probe = guard.probe(text)
        answer = future.result(timeout=20)
        result = guard.decide(probe, answer["logits"])
        assert worker.serial == answer["serial"] == 1
        assert answer["prediction"] == result["raw"] == "time"
        assert tuple(result) == ARMS
