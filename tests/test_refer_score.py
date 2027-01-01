"""CPU development material and fictitious decisions only, no formal examples."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import gzip
import json

import numpy as np
import pytest

from openskydive.refer import audit, audit_deck, bench, score, score_metrics
from openskydive.refer.judge import ORDER, SHAPES


def toy_labels():
    out = []
    for flip in (False, True):
        for first in audit.CLEAR:
            reply = SHAPES[ORDER.index(first) ^ int(flip)] if first in ORDER else first
            for _ in range(6):
                out.append(dict(id=str(len(out)), first=first, reply=reply, flip=flip))
        for reply, count in audit.UNRESOLVED.items():
            for _ in range(count//2):
                out.append(dict(id=str(len(out)), first="unsure", reply=reply, flip=flip))
    return out


def test_label_balance_and_compatible_marking():
    rows = toy_labels()
    audit.check_labels(rows)
    for replacement in (dict(reply="square"), dict(flip=True), dict(id="15"),
                        dict(first="unsure", reply="hold"), dict(flip=0)):
        with pytest.raises(ValueError):
            audit.check_labels([rows[0] | replacement, *rows[1:]])


def test_foreground_cannot_even_hash_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "check_lock", lambda *_: None)
    files = {}
    for name in ("deck.json", "inputs.json", "pixels.json"):
        audit.save(tmp_path/name, {"challenge": "1", "default": "2"} if name == "deck.json" else {})
        files[name] = audit.sha(tmp_path/name)
    audit.save(tmp_path/"seal.json", {"lock_sha256": "stub", "files": dict(files, **{"labels.json": "bad"})})
    expected = audit.sha(tmp_path/"seal.json")
    assert audit.verified(tmp_path, expected)["default"] == 2
    with pytest.raises(FileNotFoundError):
        audit.verified(tmp_path, expected, labels=True)
    with pytest.raises(ValueError):
        audit.verified(tmp_path, "bad")
    (tmp_path/"inputs.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        audit.verified(tmp_path, expected)


def test_gradient_art_is_deterministic_distinct_and_separate_from_default():
    a = audit_deck.material("challenge", 2, None)
    assert a.dtype == np.uint8 and a.shape == (7, 32, 32, 3)
    assert np.array_equal(a, audit_deck.material("challenge", 2, None))
    assert len({audit_deck.fingerprint(v) for v in a}) == 7
    first, other = (audit_deck.pixel_sets(s, 1) for s in audit_deck.STYLES)
    assert all(not (vals & other[k]) for k, vals in first.items())
    assert len(first["frames"]) == 7 and len(first["thumbnails"]) == 14


@dataclass
class FakeMemory:
    circle: int
    payload_bytes: int


@dataclass
class FakePrediction:
    xy: tuple[int, int]
    confidence: float
    margin: float


class Observer:
    def bind(self, before, ink, proposals, method, *, asked):
        assert (ink is None) == (not asked)
        assert before.shape == (224, 384, 3) and proposals.shape == (2, 4)
        return FakeMemory(int(asked)-1, 2)

    def locate(self, memory, now, q, by_order):
        assert (memory.circle == -1) == by_order
        assert now.shape == (224, 384, 3)
        return FakePrediction((93+q*100, 72), .71, .4)


def mock_group(style, index):
    return bench.measure(dict.fromkeys(audit.SEEDS, Observer()), style, index, None)


def test_reused_direct_lookup_invariant_and_corrupt_predictions_rejected():
    raw = mock_group("default", 1)
    table = bench.decode(raw)
    assert len(table) == 288
    a, b = (bench.lookup(table, "move", flip, 40211, "learned", 0, True) for flip in (False, True))
    assert a is b
    for modification in (dict(xy=(590, 20)), dict(locate_ns=0), dict(confidence=float("nan"))):
        bad = copy.deepcopy(raw)
        bad["lookups"][0][-1].update(modification)
        with pytest.raises(ValueError):
            bench.decode(bad)
    for size in (0, 1):
        bad = copy.deepcopy(raw)
        bad["lookups"] = bad["lookups"][1:] + bad["lookups"][-size:] if size else bad["lookups"][1:]
        with pytest.raises(ValueError):
            bench.decode(bad)


def test_ineligible_query_blocked():
    with pytest.raises(AssertionError):
        score.resolve({}, "swap", 0, dict(intent="square", asked=False, reply_adopted=False))


def test_end_to_end_dev_interventions(tmp_path):
    visual = tmp_path/"dev"
    visual.mkdir()
    labels = [dict(id="0", first="unsure", reply="circle", flip=True),
              dict(id="1", first="first", reply="circle", flip=False),
              dict(id="2", first="unsure", reply="unsure", flip=False)]
    records = [dict(id=v["id"], first=dict(raw=v["first"], agree="unsure", elapsed_ns=200),
                    reply=dict(prediction=v["reply"], elapsed_ns=99)) for v in labels]
    for style, i, name in bench.paths(len(labels)):
        payload = json.dumps(mock_group(style, i)).encode()
        (visual/name).write_bytes(gzip.compress(payload, mtime=0))
    out = tmp_path/"out"
    counts = score.reconstruct(visual, dict.fromkeys(audit_deck.STYLES), records, labels, out)
    assert counts == {"visual": 4608, "dialog": 1944}
    timings = score_metrics.compact(out)
    assert sum(v["n"] for k, v in timings.items() if k.endswith("/locate")) == 1728
    result = score_metrics.totals(out/"cards.csv.gz")
    assert result["primary_visual"]["units"] == 3
    assert result["primary_dialogue"]["resolved"]["units"] == 1
    table = result["dialogue"]
    assert table["main"]["raw_direct"]["all"]["n"] == 36
    assert table["main"]["raw_direct"]["resolved"]["strict"] == 0
    assert table["ncc_main"]["raw_direct"]["resolved"]["strict"] == 0
    assert table["ncc_main"]["raw_direct"]["resolved_shape"]["n"] == 12
    assert result["ncc_dialogue"]["oracle"]["all"]["units"] == 3
    assert result["ncc_dialogue"]["raw_ask"]["resolved"]["delta"] == 0.
    sample = list(score_metrics.rows(out/"dialog.csv.gz"))
    ncc = [r for r in sample if r["method"] == "ncc"]
    learned = [r for r in sample if r["arm"] in ("main", "oracle")]
    assert len(ncc) == len(learned) == 3*84
    for a, b in zip(ncc, learned, strict=True):
        assert a["arm"] == "ncc_"+b["arm"]
        assert a["ms"] == "600" and b["method"] == "learned"
        assert all(a[k] == b[k] for k in (*score.CLOCKS, "status", "policy", "intent", "asked",
                                              "id", "lag", "flip", "case", "first", "reply", "ready"))
        if a["policy"] == "oracle":
            assert a["intent"] == a["required"]
        if a["asked"] == "0":
            assert a["marker"] == "-1" and a["intent"] not in ("circle", "square")
    assert table["flipped"]["always_ask"]["all"]["flippable"] == 6
    for arm in score_metrics.INVALID:
        row = table[arm]["always_ask"]["all"]
        assert row["invalid"] == 36 and row["expired_violations"] == 0 and row["quiet"] == 36
    # A change to material in the rendered environment invalidates reconstruction.
    path = visual/"challenge_000.json.gz"
    raw = json.loads(gzip.decompress(path.read_bytes()))
    raw["frames"]["stay"][0][0] = "corrupt"
    path.write_bytes(gzip.compress(json.dumps(raw).encode()))
    with pytest.raises(ValueError, match="pixels"):
        score.reconstruct(visual, dict.fromkeys(audit_deck.STYLES), records, labels, tmp_path/"altered")


def test_pairs_use_whole_units_and_detect_missing_or_unequal_groups():
    first = {0: dict(strict=8, n=8), 1: dict(strict=0, n=8)}
    other = {0: dict(strict=0, n=8), 1: dict(strict=8, n=8)}
    p = score_metrics.pair(first, other)
    assert p == dict(units=2, per_unit=8, delta=0, ci95=[-1., 1.])
    with pytest.raises(ValueError):
        score_metrics.pair(first, {0: other[0]})
    with pytest.raises(ValueError):
        score_metrics.pair(first, {0: other[0], 1: dict(strict=8, n=9)})


def test_ncc_substitution_reads_only_the_prespecified_relation():
    turn = dict(intent="circle", asked=True, reply_adopted=True)
    index = ("swap", "ink1", 40211, "ncc", 0)
    table = {index: "observed-ncc", ("swap", "ink1", 40211, "learned", 0): "observed-primary"}
    assert score.resolve(table, "swap", True, turn, "ncc") == "observed-ncc"
    assert score.resolve(table, "swap", True, turn) == "observed-primary"
    for intent in ("hold", "cancel", "unsure"):
        assert score.resolve({}, "swap", True, dict(turn, intent=intent), "ncc") is None
    with pytest.raises(AssertionError):
        score.resolve(table, "swap", True, dict(turn, reply_adopted=False), "ncc")


def test_unknown_and_real_case_denominators_remain_separate():
    for label, expected in ((dict(first="unsure", reply="unsure", flip=False), 672),
                            (dict(first="hold", reply="hold", flip=True), 600)):
        # 600 registered branches per item plus 72 additional ambiguous-only flips.
        actual = sum(2 if split in ("main", "oracle") else 1 for state in (False, True)
                     for split, _ in score.scripts(dict(raw="unsure", agree="unsure", elapsed_ns=7),
                                                    dict(prediction="unsure", elapsed_ns=3), label, state))
        assert actual * 12 == expected
