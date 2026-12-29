"""Source-independent checks of a small synthetic geometry panel."""

from copy import deepcopy

import pytest

from openskydive.flow import dispatch_audit as audit


def test_independent_boundaries_and_paired_twin():
    case = audit.draw("old", "dense", 0)
    assert case.effects[0] == (4, 11)
    assert case.targets[0] == "D"

    def at(scene, ms, visible):
        return audit.position(case, scene, 0, ms, visible=visible)

    for scene in ("move", "bounce"):
        assert at(scene, 3, True) == (160, 17)
        assert at(scene, 4, True) == case.extra
        assert at(scene, 14, True) == case.extra
    assert at("move", 15, False) == case.extra
    assert at("bounce", 15, False) == (160, 17)
    assert at("twin", 4, True) == (160, 17)
    assert at("twin", 4, False) is None


def test_auditor_rejects_paired_timing_mutation():
    d = audit.draw("old", "dense", 0)
    events, removed = audit.callbacks(d, 0)
    row = audit.score_window("old", "dense", 0, d, "bounce", 0, events, removed, 0)
    observed = deepcopy(row)
    for name in ("seed", "dropped", "accepted_fast"):
        observed.pop(name)
    for act in observed["arms"].values():
        act.pop("row")
    audit.compare_windows([row], [observed])
    with pytest.raises(ValueError, match="count"):
        audit.compare_windows([row], [])
    with pytest.raises(ValueError, match="duplicate"):
        audit.compare_windows([row, row], [observed, observed])
    for field, value in (
        ("scheduled_ms", 18),
        ("timely", 1),
        ("hit", None),
        ("outcome", "wrong"),
    ):
        changed = deepcopy(observed)
        changed["arms"]["lock8"][field] = value
        with pytest.raises(ValueError, match="mismatch"):
            audit.compare_windows([row], [changed])


def test_independent_latest_at_due_and_preempt():
    old = {"source": 2, "arrival_ms": 10, "hit": ["A", 31, 12]}
    new = {"source": 4, "arrival_ms": 18, "hit": None}
    later = {"source": 5, "arrival_ms": 19, "hit": ["A", 60, 54]}
    reads = [old, new, later]
    assert audit.pick(reads, "lock8", 18) == (old, 18, None, "preempt")
    assert audit.pick(reads, "refresh8", 19) == (old, 18, new, "abstain")
    assert audit.pick(reads, "refresh2", 19) == (old, 12, old, "send")
    assert audit.pick([new], "refresh8", 19) == (None, None, None, "none")
