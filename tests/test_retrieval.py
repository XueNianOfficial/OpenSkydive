"""Target identity, lost evidence and transfer of a choice to the next frame."""

import gzip
import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from openskydive.flow import evidence
from openskydive.flow import retrieval as r
from openskydive.flow import retrieval_scene as sim


@pytest.mark.parametrize("n", sim.COUNTS)
def test_same_cues_and_exact_survivors(n):
    full = sim.scene(n, "static")
    gap = sim.scene(n, "drops")
    near = sim.scene(n, "near")
    move = sim.scene(n, "shuffle")
    assert (np.diff(gap.sources, axis=1) > 0).all()
    assert gap.images.shape == (64, 5, n, 8, 8)
    assert np.array_equal(gap.images, full.images[np.arange(64)[:, None], gap.sources])
    assert np.array_equal(full.objects, gap.objects)
    assert np.array_equal(full.objects, near.objects)
    for s in (gap, near, move):
        assert np.array_equal(s.cues, full.cues)
        assert ((s.objects[:, 7:9] == 0).sum(axis=2) == 1).all()
        assert np.all(np.sort(s.objects % n, axis=2) == np.arange(n))
        assert s.sources.max() < sim.LENGTH - 1
    changed = (full.images != near.images).any((-2, -1))
    assert changed.any() and not changed[full.objects[:, :-1] != 1].any()
    assert not np.shares_memory(full.cues, full.images)
    assert np.all(full.objects % n == full.objects[:, :1] % n)
    assert np.any(move.objects % n != move.objects[:, :1] % n)


def test_resume_does_not_use_revision_as_identity():
    demo = sim.scene(4, "static")
    assert np.array_equal(sim.query(demo.cues, "stack"), demo.cues[:, 0])
    assert np.array_equal(sim.query(demo.cues, "flat"), demo.cues[:, 2])
    controls = demo.cues.copy()
    controls[:, 1:] = 0
    assert np.array_equal(sim.query(controls, "stack"), demo.cues[:, 0])
    with pytest.raises(ValueError):
        sim.query(demo.cues, "oracle")


def test_twin_fork_is_visual_and_label_independent():
    twins = sim.scene(16, "twins")
    for x in (twins.cues, twins.images, twins.objects, twins.sources):
        assert np.array_equal(x[::2], x[1::2])
    assert np.all(twins.target[::2] != twins.target[1::2])
    decisions = np.zeros((64, 2), np.int64)
    decisions[:, 0] = 7
    decisions[:, 1] = (twins.objects[:, 7] == 0).argmax(1)
    metrics = r.score(twins, decisions)
    assert metrics["source_correct"] == metrics["correct"] == 32
    assert metrics["wrong_target"] == 32


def test_issue_uses_next_source_tick_not_next_delivery():
    # Two delivered frames at source ticks 0 and 4. Between them one target
    # moves, one disappears and a third moves into a previously wrong slot.
    scene = sim.Scene(
        None,
        np.zeros((3, 2, 2, 8, 8)),
        np.array([[0, 4]] * 3),
        np.array([[[0, 1], [1, 0]], [[0, 1], [2, 1]], [[1, 0], [0, 1]]]),
        np.zeros(3, np.int64),
    )
    result = r.score(scene, np.zeros((3, 2), np.int64))
    assert result == {
        "proposals": 3,
        "abstain": 0,
        "source_correct": 2,
        "correct": 1,
        "wrong_target": 1,
        "hidden": 1,
        "lost_after_source": 2,
        "accidental": 1,
        "within_30ms": 1,
    }
    assert r.score(scene, np.full((3, 2), -1, np.int64))["abstain"] == 3
    with pytest.raises(ValueError):
        r.score(scene, np.array([[-1, 1]] * 3))


def test_distance_is_independent_of_future_frames_and_labels():
    s = sim.scene(4, "static")
    original = r.match(None, s.cues, s.images, "distance")
    mutated = replace(s, images=s.images.copy(), target=1 - s.target)
    mutated.images[:, 3:] = 0
    changed = r.match(None, mutated.cues, mutated.images, "distance")
    assert np.array_equal(original[:, :3], changed[:, :3])


def test_archive_primary_and_independent_reference():
    with gzip.open(evidence.DATA / "retrieval.json.gz", "rt") as f:
        trials = json.load(f)
    assert tuple(t["seed"] for t in trials) == r.SEEDS
    for condition, first, pair in [
        ("static", (192, 192, 160), (190, 190, 153)),
        ("shuffle", (192, 192, 15), (189, 189, 16)),
        ("drops", (192, 192, 155), (162, 162, 141)),
        ("near", (192, 185, 153), (190, 186, 152)),
        ("twins", (192, 96, 81), (0, 0, 0)),
    ]:
        for rule, expected in (("first", first), ("identity", pair)):
            total = Counter()
            for n in sim.COUNTS:
                record = trials[0]["scenes"][f"{condition}/{n}"]
                row = record["runs"]["stack/" + rule]
                scene = sim.scene(n, condition)
                assert r.fingerprint(scene) == record["sha256"]
                metrics = r.score(scene, np.asarray(row["decisions"], np.int64))
                assert row["metrics"] == metrics
                total.update(metrics)
            assert (
                tuple(total[k] for k in ("proposals", "source_correct", "correct"))
                == expected
            )
