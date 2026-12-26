"""Control comparisons and paired rescue accounting for a single frozen policy."""

from collections import Counter

import pytest

from openskydive.flow import probe_replay as replay
from openskydive.flow.target_probe import Decision


def test_gate_requires_retention_and_utility_separately():
    reference = {"correct": 100, "empty": 5, "timely": 50}
    data = {arm: reference.copy() for arm in replay.ARMS}
    data["ask"].update(correct=99, empty=4)
    groups = {"a": {"totals": data}, "b": {"totals": data}}
    totals = replay.combined(groups)
    assert totals["direct"]["correct"] == 200
    assert replay.gate(totals) == {"primary": True, "beats_controls": True}
    totals["early"] = totals["ask"].copy()
    assert replay.gate(totals) == {"primary": True, "beats_controls": False}
    totals["ask"]["correct"] -= 1
    assert not replay.gate(totals)["primary"]
    totals["ask"]["correct"] = 200
    totals["ask"]["timely"] = 99
    assert not replay.gate(totals)["primary"]
    del data["native"]
    with pytest.raises(ValueError, match="mismatched arms"):
        replay.combined(groups)


def test_avoiding_empty_is_not_automatically_a_rescue():
    # One rescued empty, one timeout, one preempted retry, one spoiled hit.
    total = Counter()
    for old, kind, final in [
        ("empty", "retry", "correct"),
        ("empty", "timeout", "timeout"),
        ("empty", "cancel", "cancel"),
        ("timely", "retry", "empty"),
    ]:
        at = 25000 if kind == "retry" else None
        decision = Decision(kind, at, (3000, 9000), (3000, 7000, False), None, None)
        replay.count(total, decision, old, final, 9000)
    assert total["held"] == 4 and total["held_empty"] == 3
    assert total["saved"] == total["lost"] == total["spoiled"] == 1
    assert total["requests"] == 8 and total["extra_us"] == 32000
    assert total["timely"] == 0 and total["correct"] == 1 and total["empty"] == 1
    assert sum(total[t] for t in replay.TERMS) == total["windows"] == 4


def test_original_cancellation_still_costs_an_inflight_request():
    row = Counter()
    d = Decision("cancel", None, (3000,), None, None, None)
    replay.count(row, d, "cancel", "cancel", 9000)
    assert (row["cancel"], row["held"], row["requests"]) == (1, 0, 1)
    with pytest.raises(ValueError, match="revived"):
        replay.count(Counter(), d, "cancel", "correct", 9000)


def test_paired_on_demand_results_and_lone_timing_regression():
    from openskydive.flow import continuous_scene as scene

    report = replay.act.load(replay.ARCHIVE.with_name("probe_replay.json.gz"))
    groups = report["runs"][0]["groups"]
    assert len(report["runs"]) == 3
    assert all(trial["groups"] == groups for trial in report["runs"])
    assert report["arms"] == list(replay.ARMS)
    pos = report["arms"].index("ask") + 2
    events = Counter()
    regressions = []
    commands = list(scene.commands(seed=report["seed"]))
    for key, group in groups.items():
        items = {(i, t): (now, a) for i, t, now, _, a in group["items"]}
        for record in group["records"]:
            i, start, old = record[:3]
            decision, final = record[pos]
            now, a = items.pop((i, start))
            program, goals, hidden = commands[i]
            assert goals[start] == a
            stop = min((t for t in program if t > start), default=scene.HORIZON_US)
            kind, at, requests, check, *_ = decision
            assert all(r < stop for r in requests)
            events["requests"] += len(requests)
            events[old, final] += 1
            if old == "cancel":
                assert stop <= now + 8000 and final == "cancel"
                continue
            assert check[:2] == [now + 2000, now + 6000]
            if kind == "retry":
                assert now + 8000 < at < stop
                events["extra"] += at - now - 8000
            if (old == "timely") != (final == "timely"):
                world = scene.generate(
                    i // 2, int(key.split("/")[0]), hidden, seed=report["seed"]
                )
                first = world.first(start, stop, a)
                assert not world.mask(check[0]) & (1 << (a - 1))
                assert world.mask(check[1]) & (1 << (a - 1))
                regressions.append((key, i, start, now + 8000 - first, at - first))
        assert not items
    assert regressions == [("12000/four", 54, 961362, 28956, 40956)]
    assert events["requests"] == 1311 and events["extra"] == 1168000
    assert events["empty", "correct"] == 33
    assert events["empty", "timeout"] == 62 and events["empty", "cancel"] == 9
    assert events["correct", "empty"] == 3 and events["correct", "cancel"] == 2
    assert replay.gate(replay.combined(groups)) == {
        "primary": False,
        "beats_controls": True,
    }
