"""Boundary tests for the bounded recovery experiment."""

from collections import Counter
from math import exp, fsum

import pytest

from openskydive.flow import absence_memory as mem
from openskydive.flow import absence_replay as study
from openskydive.flow.renewal import Frame

ON = (1, 0, 0, 0)
OFF = (0, 1, 1, 1)
ITEM = [0, 0, 12000, 2000, 1]


def test_persistence_uses_invisible_initial_state():
    memory = mem.Memory()
    assert memory.persistent(0) == 1
    p = fsum(0.28 + 0.72 * exp(-r * 14000) for r in mem.RATES) / len(mem.RATES)
    assert memory.persistent(14000) == pytest.approx(p)
    assert memory.persistent(100000000) == pytest.approx(0.28)


def test_interrupted_pair_decays_without_a_spurious_transition():
    m = mem.Memory()
    m.update(Frame(0, 20, ON))
    m.update(Frame(15000, 15050, OFF))
    before = m.logs.copy()
    assert not m.update(Frame(0, 17000, OFF))
    assert before == m.logs
    m.update(Frame(515000, 520000, ON), interrupted=True)
    assert m.logs == pytest.approx([v / 2 for v in before])


def test_gaps_control_only_transition_likelihood():
    def predict(gap, fixed):
        m = mem.Memory(fixed)
        m.update(Frame(0, 0, ON))
        m.update(Frame(gap, gap, OFF))
        return m.persistent(20000)

    assert predict(5000, False) < predict(35000, False)
    assert predict(5000, True) == predict(35000, True)


def test_stream_merge_handles_late_duplicate_and_simultaneous_delivery():
    frames = [
        Frame(90, 130, ON),
        Frame(60, 130, OFF),
        Frame(80, 150, OFF),
        Frame(90, 151, ON),
    ]
    assert list(mem.merged(frames)) == [frames[0]]
    with pytest.raises(ValueError):
        list(mem.merged([Frame(99, 3, ON)]))


def test_inspection_obeys_two_ms_tail_and_tie():
    prefix = (Frame(2000, 12000, ON), Frame(12001, 18000, OFF))
    check = mem.inspect(prefix, [0], ITEM, 90000)
    assert check and check.frame == prefix[-1]
    assert (
        mem.inspect(prefix + (Frame(13000, 18001, ON),), [0, 40000], ITEM, 40000)
        == check
    )
    assert mem.inspect(prefix, [0, 20000], ITEM, 20000) is None
    assert mem.inspect(prefix[:1], [0], ITEM, 40000) is None
    shift = 781233
    moved = [Frame(r.drawn + shift, r.delivered + shift, r.visible) for r in prefix]
    alt = mem.inspect(
        moved, [shift], [0, shift, 12000 + shift, 2000 + shift, 1], 90000 + shift
    )
    assert alt[1:] == check[1:]


def test_threshold_and_identity():
    check = mem.Check(Frame(12001, 18000, OFF), 0.799, 0.80, 0.80)
    assert mem.hold(check, 1, "actual") and mem.hold(check, 1, "always")
    assert mem.hold(check, 1, "fixed") and not mem.hold(check, 1, "prior")
    assert not mem.hold(check, 2, "actual")
    assert not mem.hold(None, 1, "always")


@pytest.mark.parametrize(
    "stop,kind",
    [
        (20000, "cancel"),
        (31000, "cancel"),
        (38999, "cancel"),
        (39000, "cancel"),
        (39001, "retry"),
    ],
)
def test_same_goal_does_not_survive_command(stop, kind):
    result, at = mem.retry((Frame(21000, 31000, ON),), ITEM, stop)
    assert result == kind
    assert at == (39000 if kind == "retry" else None)


def test_retry_deadline_source_and_last_look():
    stale = Frame(19999, 20100, ON)
    changed = Frame(20000, 20101, OFF)
    last = Frame(20001, 42000, ON)
    assert mem.retry((stale, changed, last), ITEM, 50001) == ("retry", 50000)
    assert mem.retry((stale, changed, Frame(20001, 42001, ON)), ITEM, 80000) == (
        "timeout",
        None,
    )
    assert mem.retry(
        (last, Frame(23000, 48000, OFF), Frame(24000, 49000, ON)), ITEM, 90000
    ) == ("second_veto", None)
    assert mem.retry((last, Frame(23000, 48001, OFF)), ITEM, 90000) == ("retry", 50000)


def test_arm_specific_totals_and_independent_gate():
    data = {arm: {"correct": 100, "empty": 5, "timely": 50} for arm in study.ARMS}
    data["actual_retry"] = {"correct": 99, "empty": 4, "timely": 50}
    totals = study.combined({"a": {"totals": data}, "b": {"totals": data}})
    assert totals["always_retry"] == Counter(correct=200, empty=10, timely=100)
    assert study.gate(totals) == {"primary": True, "beats_controls": True}
    totals["fixed_retry"] = totals["actual_retry"].copy()
    assert study.gate(totals) == {"primary": True, "beats_controls": False}
    del data["fixed_retry"]
    with pytest.raises(ValueError):
        study.combined({"a": {"totals": data}})


def test_previous_side_errors_are_reappearances():
    from openskydive.flow import continuous_scene as scene

    prev = study.act.load(study.ARCHIVE)
    index = prev["arms"].index("side") + 2
    _, targets, hidden = zip(*scene.commands(), strict=True)
    counts = Counter()
    for key, group in prev["runs"][0]["groups"].items():
        mean = int(key.split("/")[0])
        worlds = [scene.generate(i, mean, hidden[2 * i]) for i in range(32)]
        items = {(i, s): (t, source, a) for i, s, t, source, a in group["items"]}
        for check in group["checks"]:
            i, start = check[:2]
            obs = check[index]
            if obs is None:
                continue
            t, source, a = items[i, start]
            bit = 1 << (a - 1)
            w = worlds[i // 2]
            draw, ready, predicted = obs
            assert targets[i][start] == a and w.mask(source) & bit
            assert bool(w.mask(draw) & bit) == predicted
            counts["covered"] += 1
            if not predicted:
                counts["blocked"] += 1
                if w.mask(t + 8000) & bit:
                    counts["reappeared"] += 1
                    counts["visible_on_delivery"] += int(bool(w.mask(ready) & bit))
    assert counts == Counter(
        covered=786, blocked=69, reappeared=29, visible_on_delivery=25
    )


def test_primary_interventions_and_origins():
    from openskydive.flow import continuous_scene as scene

    result = study.act.load(study.ARCHIVE.with_name("absence_replay.json.gz"))
    groups = result["runs"][0]["groups"]
    assert all(r["groups"] == groups for r in result["runs"])
    _, targets, hidden = zip(*scene.commands(seed=study.SEED), strict=True)
    changes = Counter()
    for key, group in groups.items():
        items = {(i, s): (t, a) for i, s, t, _, a in group["items"]}
        for i, start, _, arms, retry in group["checks"]:
            if "actual" not in arms:
                continue
            t, a = items[i, start]
            assert targets[i][start] == a
            w = scene.generate(
                i // 2, int(key.split("/")[0]), hidden[i], seed=study.SEED
            )
            correct = bool(w.mask(t + 8000) & (1 << (a - 1)))
            changes[correct, retry[0]] += 1
    assert changes == {(True, "retry"): 1, (False, "cancel"): 1, (False, "timeout"): 1}
    assert study.gate(study.combined(groups)) == {
        "primary": True,
        "beats_controls": False,
    }
