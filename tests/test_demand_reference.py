"""Independent calculations on synthetic clocks, including exact ties."""

import random
from decimal import Decimal

import pytest

from openskydive.demand import archive, evidence, reference, summary, timeline


def example(seed):
    rng = random.Random(seed)
    calls, rejects, actions, frames = [], [], [], []
    for j in range(10):
        start = 9 * j
        end = start + rng.randint(2, 9)
        minimum = rng.randrange(1, j + 2) if j % 3 else 0
        c = {
            "start": start,
            "end": end,
            "after": rng.randrange(start + 1),
            "min_seq": minimum,
            "seq": j + 2,
        }
        calls.append(c)
        if minimum and rng.choice([True, False]):
            rejects.append({**c, "source": minimum, "end": rng.randrange(start, end)})
        if j % 2 == 0:
            actions.append({"issue": end, "sent": end + rng.randrange(3)})
    at = 0
    for seq in range(1, 35):
        a = at + rng.randrange(3)
        at = a + rng.randrange(5)
        frames.append({"seq": seq, "start": a, "end": at, "rgb": "constant"})
    row = {
        "captures": frames,
        "actions": actions,
        "reads": calls,
        "rejects": rejects,
        "producer_end": {"closing_at": 91},
    }
    sites = {c["seq"]: "check" if c["min_seq"] else "query" for c in calls}
    flags = evidence.flags({"captures": frames, "reads": [], "rejects": []}, {}, {}, {})
    data = timeline.windows(row)
    coverage = {
        name: summary.by_session(w, flags, sites) for name, w in data["windows"].items()
    }
    result = {
        **data,
        "closing": timeline.ns(91),
        "sites": sites,
        "frames": [
            {
                "seq": f["seq"],
                "start": timeline.ns(f["start"]),
                "end": timeline.ns(f["end"]),
                "flags": ["no_observation"],
            }
            for f in frames
        ],
        "calls": [
            {
                **c,
                **{k: timeline.ns(c[k]) for k in ("start", "end", "after")},
            }
            for c in calls
        ],
        "actions": [{k: timeline.ns(t) for k, t in a.items()} for a in actions],
        "coverage": coverage,
    }
    return reference.parse(archive.encoded(result))


@pytest.mark.parametrize("seed", [0, 3, 9, 66])
def test_direct_join_vs_pending_sweep(seed):
    for number in range(16):
        reference.joined(example(1000 * seed + number))


@pytest.mark.parametrize("table", ["windows", "coverage"])
def test_six_rules_in_any_key_order_but_no_missing_or_unexpected_rules(table):
    s = example(0)
    labels = sorted(s[table], reverse=True)
    s[table] = {k: s[table][k] for k in labels}
    reference.joined(s)
    saved = s[table].pop("V12")
    with pytest.raises(ValueError, match="conditions"):
        reference.joined(s)
    s[table]["V12"] = saved
    s[table]["V120"] = saved
    with pytest.raises(ValueError, match="conditions"):
        reference.joined(s)


@pytest.mark.parametrize("v", ["NaN", "Infinity", "-Infinity"])
def test_reject_nonfinite_json(v):
    with pytest.raises(ValueError, match="nonfinite"):
        reference.parse(f'{{"v":{v}}}')


@pytest.mark.parametrize("data", [{"a": 1, "b": 2}, {}, ["a"], None])
def test_exact_top_level_shape(data):
    with pytest.raises(ValueError, match="header"):
        reference.fields(data, ("a",), "header")


@pytest.mark.parametrize("key", ["marks", "covered_by", "interval_union", "union_ns"])
def test_a_change_in_any_relation_is_rejected(key):
    s = example(0)
    s["windows"]["G12"][key] = None
    with pytest.raises(ValueError, match="G12"):
        reference.joined(s)


def test_decimals_and_comparison_are_strict():
    assert reference.nanos(Decimal("1.000001")) == 1_000_001
    with pytest.raises(ValueError):
        reference.nanos(Decimal("1.0000001"))
    with pytest.raises(ValueError):
        reference.parse(b'{"a":1,"a":1}')
    with pytest.raises(ValueError, match="types"):
        reference.same({"a": [1]}, {"a": [True]}, "row")
    assert reference.sweep([(1, 3), (2, 4), (4, 6), (5, 5), (8, 8), (9, 10)]) == [
        [1, 6],
        [9, 10],
    ]


def test_decimal_statistics_match_ns_interpolation():
    rng = random.Random(241)
    for n in range(110):
        xs = [rng.randrange(300_000_000) for _ in range(n)] + [None] * 3
        observed = reference.parse(archive.encoded(summary.distribution(xs)))
        reference.same(observed, reference.times(xs), "P50/P95")
