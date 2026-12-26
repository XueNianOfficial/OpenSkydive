"""No checkpoint, GPU or browser required. Validate aliases against input evidence."""

import gzip
import json
from collections import Counter
from pathlib import Path

import pytest
import torch

from openskydive.recall import WAIT
from openskydive.recall.alias_bench import SOURCE, design, load_pool, predict
from openskydive.recall.aliases import (
    FIRST,
    LAST,
    AliasMemory,
    AliasSession,
    PackedAliasMemory,
    encode_name,
)
from openskydive.recall.train import digest
from openskydive.recall.train_aliases import SEEDS, names
from openskydive.relay import APPS

DATA = Path(__file__).resolve().parents[1] / "research" / "recall"


@pytest.fixture(scope="module", autouse=True)
def small_cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize("style", ["random", "prefix", "suffix"])
def test_disjoint_combinations_and_shared_symbols(style):
    g = torch.Generator().manual_seed(31761)

    def vocabulary(test):
        pairs = names(512, 16, generator=g, test=test, style=style)
        assert all(len(set(map(tuple, row))) == 16 for row in pairs.tolist())
        assert style != "prefix" or (pairs[:, :, 0] == pairs[:, :1, 0]).all()
        assert style != "suffix" or (pairs[:, :, 1] == pairs[:, :1, 1]).all()
        return set(map(tuple, pairs.flatten(0, 1).tolist()))

    train, heldout = vocabulary(False), vocabulary(True)
    assert len(train) == len(heldout) == 512
    assert not train.intersection(heldout)
    assert len(set(FIRST)) == len(set(LAST)) == 32


@torch.inference_mode()
def test_memory_session_overwrite_unknown_rejection_reset():
    m = AliasMemory(width=32)
    for embedding in (m.first, m.last):
        embedding.weight.copy_(torch.eye(32))
    session = AliasSession(m)
    values = torch.eye(WAIT)
    first, second, unknown = "春光", "春影", "夏光"
    session.bind(first, values[0], eligible=True)
    session.bind(second, values[1], eligible=True)
    for _ in range(300):
        session.bind(second, values[2], eligible=False)
        session.bind(first, values[3], eligible=True)
    before = session.state.clone()
    for s, answer in [(first, 3), (second, 1), (unknown, WAIT)]:
        assert session.read(s).argmax() == answer
        assert torch.equal(session.state, before)
    assert session.state.numel() == 32 * 32 * WAIT
    for illegal in ["", "春", "春光影", "甲乙"]:
        with pytest.raises(ValueError):
            session.read(illegal)
    with pytest.raises(TypeError):
        session.bind(first, values[4], eligible=1)
    with pytest.raises(ValueError):
        session.bind(first, values[4] * float("nan"), eligible=True)
    assert torch.equal(session.state, before)
    session.reset()
    assert session.read(first).argmax() == WAIT


@pytest.mark.parametrize("variant", ["concat", "additive", "product"])
@torch.inference_mode()
def test_future_or_label_change_cannot_affect_prior_proposals(variant):
    pool = load_pool(SOURCE)
    t = design(pool, 4, "prefix", n=4, rounds=6)
    net = AliasMemory(variant)
    inputs = t.inputs(pool)
    expected, _ = t.labels(pool)
    pred, _ = predict(net, inputs, 4)
    pool.targets.fill_(WAIT)
    pool.expected.zero_()
    assert not torch.equal(expected, t.labels(pool)[0])
    for x, y in zip(inputs, t.inputs(pool), strict=True):
        torch.testing.assert_close(x, y)
    assert torch.equal(pred, predict(net, t.inputs(pool), 4)[0])
    inputs[1][:, -2:] = 0
    assert torch.equal(pred[:, :-2], predict(net, inputs, 4)[0][:, :-2])
    s = AliasSession(net)
    k, v, e, q = inputs
    for i in range(k.shape[1]):
        a, b = k[0, i].tolist()
        s.bind(FIRST[a] + LAST[b], v[0, i], eligible=bool(e[0, i]))
    for i, (a, b) in enumerate(q[0, -1].tolist()):
        single = s.read(FIRST[a] + LAST[b])
        batch = net(k, v, e, q[:, -1])[0, i]
        torch.testing.assert_close(single, batch, atol=1e-5, rtol=1e-5)


def recount(rows, count, rounds, key):
    counters = Counter()
    twins = []
    for i, (p, y, final, expected) in enumerate(
        zip(
            rows["answers"][key],
            rows["expected"],
            rows["final_answers"][key],
            rows["final_expected"],
            strict=True,
        )
    ):
        assert (
            len(p) == len(y) == rounds * 3 and len(expected) == len(final) == count + 1
        )
        assert set(p + final) <= set(APPS + "-")
        for j in range(0, len(y), 3):
            counters["updated" if j % 6 == 0 else "blocked"] += p[j] == y[j]
            counters["protected"] += p[j + 1] == y[j + 1]
            counters["unknown"] += p[j + 2] == "-"
            counters["wrong_unknown"] += p[j + 2] != "-"
            counters["known_abstained"] += p[j : j + 2].count("-")
        twins.append(y[-2] == p[-2])
        if i % 2:
            counters["paired_final"] += all(twins[-2:])
        counters["full"] += p == y
        counters["final_correct"] += sum(
            a == b for a, b in zip(final, expected, strict=True)
        )
        counters["all_final"] += final == expected
        counters["strict"] += p == y and final == expected
    return counters


@pytest.mark.parametrize("width", [16, 32])
@pytest.mark.parametrize("long", [False, True])
def test_published_trajectories(width, long):
    root = DATA / f"aliases-{width}"
    if long:
        root = root / "long"
    d = json.loads((root / "report.json").read_text("utf8"))
    assert digest(root / "rows.json.gz") == d["rows_sha256"]
    assert digest(SOURCE) == d["source_sha256"]
    with gzip.open(root / "rows.json.gz", "rt", encoding="utf8") as stream:
        groups = json.load(stream)
    with gzip.open(SOURCE, "rt", encoding="utf8") as stream:
        receipts = [r for t in json.load(stream)["runs"] for r in t["rounds"]]
    assert d["episodes"] == 64 and d["rounds"] == (128 if long else 32)
    assert d["train"]["width"] == width and d["train"]["steps"] == 600
    assert (
        set(groups)
        == set(d["groups"])
        == {
            f"{n}-{s}"
            for n in ([15] if long else [2, 4, 8, 12])
            for s in ["random", "prefix", "suffix"]
        }
    )
    for group, rows in groups.items():
        size, style = group.split("-")
        count = int(size)
        assert len(rows["names"]) == 64
        for i, (symbols, indices, sources) in enumerate(
            zip(rows["names"], rows["slots"], rows["sources"], strict=True)
        ):
            assert len(symbols) == len(set(symbols)) == count + 1
            assert all(sum(encode_name(name)) % 2 == 1 for name in symbols)
            if style != "random":
                at = int(style == "suffix")
                assert len({name[at] for name in symbols}) == 1
            assert indices[:count] == list(range(count)) and 0 not in indices[count:]
            assert len(sources) == count + d["rounds"]
            if i % 2:
                assert (
                    symbols == rows["names"][i - 1] and indices == rows["slots"][i - 1]
                )
                assert sources[1:] == rows["sources"][i - 1][1:]
                assert (
                    receipts[sources[0]]["goal"]
                    != receipts[rows["sources"][i - 1][0]]["goal"]
                )
            table = {}
            answers = ""
            for j, (k, h) in enumerate(zip(indices, sources, strict=True)):
                r = receipts[h]
                assert 0 <= k < count and 0 <= h < len(receipts)
                valid = r["intact"] and r["condition"] != "supersede"
                assert valid == (j < count or (j - count) % 2 == 0)
                if valid:
                    table[symbols[k]] = r["goal"]
                if j >= count:
                    answers += table[symbols[k]] + table[symbols[0]] + "-"
            assert answers == rows["expected"][i]
            assert (
                "".join(table.get(s, "-") for s in symbols) == rows["final_expected"][i]
            )
        models = d["groups"][group]
        assert set(models) == {"table"} | {
            f"{s}-{kind}"
            for s in SEEDS
            for kind in ("untrained", "concat", "product", "packed", "additive")
        }
        for key, result in models.items():
            if key != "table":
                expected_bytes = 12 * width * width * 4
                if key.endswith("-packed"):
                    expected_bytes = 12 * width * width + 4
                if key.endswith("-concat"):
                    expected_bytes = 12 * width * 2 * 4
                assert result["state_bytes"] == expected_bytes
                for stage in ("read_ms", "write_ms"):
                    p50, p95 = result[stage]
                    assert 0 < p50 <= p95
            assert dict(recount(rows, count, d["rounds"], key)) == {
                k: v
                for k, v in result.items()
                if k not in ("read_ms", "write_ms", "state_bytes")
            }


@torch.inference_mode()
def test_packed_session_scale_is_local_and_rejected_state_is_immutable():
    torch.manual_seed(5)
    net = PackedAliasMemory(16)
    keys = net.keys(torch.tensor([[0, 0], [1, 1]]))
    values = torch.eye(WAIT)[:2]
    values[0] *= 0.001
    state = net.update(net.empty(2), keys, values, torch.tensor([True, True]))
    alone = net.update(net.empty(1), keys[:1], values[:1], torch.tensor([True]))
    assert state.data.dtype == torch.int8 and state.scale.dtype == torch.float32
    assert state.nbytes == 2 * (3072 + 4)
    assert torch.equal(state.data[:1], alone.data)
    assert torch.equal(state.scale[:1], alone.scale)
    updated = net.update(state, keys, values.flip(0), torch.tensor([False, True]))
    assert torch.equal(state.data[:1], updated.data[:1])
    assert torch.equal(state.scale[:1], updated.scale[:1])
    assert not torch.equal(state.data[1:], updated.data[1:])
    assert net.update(state, keys, values, torch.tensor([False, False])) is state
    empty = net.update(
        net.empty(2), keys, torch.zeros_like(values), torch.tensor([True, True])
    )
    assert torch.isfinite(empty.scale).all() and (empty.scale > 0).all()
    assert not empty.data.any()


@pytest.mark.parametrize("packed", [False, True])
@torch.inference_mode()
def test_single_query_does_not_broadcast_between_sessions(packed):
    net = PackedAliasMemory(32) if packed else AliasMemory(width=32)
    net.first.weight.copy_(torch.eye(32))
    net.last.weight.copy_(torch.eye(32))
    ids = torch.tensor([[[0, 0]], [[0, 1]]])
    values = torch.eye(WAIT, dtype=torch.float64)[:2, None]
    ok = torch.ones((2, 1), dtype=torch.bool)
    single = net(ids, values, ok, ids[:, 0])
    assert single.shape == (2, WAIT + 1)
    assert single.argmax(-1).tolist() == [0, 1]
    torch.testing.assert_close(single, net(ids, values, ok, ids)[:, 0])
    assert net(ids, values, ok, ids.flip(0)).argmax(-1).tolist() == [[WAIT], [WAIT]]
    with pytest.raises(ValueError):
        net(ids, values, ok, ids[:1])
    with pytest.raises(ValueError):
        net(ids, values[:1], ok, ids)
    with pytest.raises(ValueError):
        net.query(net.empty(2), net.keys(ids[:1]))
    session = AliasSession(net)
    session.bind("春光", values[0, 0], eligible=True)
    assert session.read("春光").dtype == torch.float32
    assert session.read("春光").argmax() == 0
    with pytest.raises(ValueError):
        session.bind("春光", values[1, 0].to(torch.complex64), eligible=True)
    assert session.read("春光").argmax() == 0
