"""Self-contained transfer checks. Uses generated test arrays, never the corpora."""

from collections import Counter
import json
from types import SimpleNamespace

import numpy as np
import pytest

from openskydive.refer_transfer.data import Pair, collect, exact, select, tiles, verify
from openskydive.refer_transfer.stimuli import MODES, Truth, stimuli


def mock_row(i, g, *, prev=None):
    return dict(index=i, group=g, trajectory=g, video=g, step=int(prev is not None),
                previous_index=prev, split="train", box=[0, 0, 384, 224])


def image():
    return np.random.default_rng(31415).integers(0, 256, (224, 384, 3), np.uint8)


def test_strict_group_pair_and_overlap_exclusion():
    meta = {}
    for source, own in (("agentnet", 2), ("video", 3)):
        rows = [mock_row(0, 1), mock_row(1, 1, prev=0),
                mock_row(2, own), mock_row(3, own, prev=2),
                mock_row(4, own, prev=3), mock_row(5, 5, prev=3)]
        meta[source] = collect(source, rows)
    for pairs, support in select(meta).values():
        assert len(pairs) == 1 and pairs[0].before == 2 and pairs[0].after == 3
        assert support["consecutive_pairs"] == 2 and support["shared_groups"] == 2
    with pytest.raises(ValueError):
        collect("video", [dict(rows[0], split="other")])
    with pytest.raises(ValueError):
        collect("agentnet", [rows[1], rows[0]])


def test_hash_checked_before_access(tmp_path):
    d = tmp_path/"agentnet"
    d.mkdir()
    (d/"train.jsonl").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="digest"):
        verify(tmp_path)


def test_exact_scan_distinguishes_stationary_moved_duplicates_and_near_matches():
    f = image()
    cropped = f[13:45, 7:39].copy()
    assert exact(f, cropped) == [(23, 29)]
    f[-32:, -32:] = cropped
    assert exact(f, cropped) == [(23, 29), (368, 208)]
    f[13, 7, 2] ^= 1
    assert exact(f, cropped) == [(368, 208)]
    f[-32, -32, 1] ^= 1
    assert exact(f, cropped) == []
    with pytest.raises(ValueError):
        exact(f, f[:16, :16])


def test_tile_rules_and_geometry():
    f, box = image(), (0, 0, 384, 224)
    assert tiles(f, (0, 0, 40, 40), "video", 0)[0] == "extent"
    assert tiles(f*0, box, "video", 0)[0] == "low_texture"
    tile = f[:48, :48]
    repeated = np.tile(tile, (5, 8, 1))[:224]
    assert tiles(repeated, box, "video", 0)[0] == "repeated"
    state, selected = tiles(f, box, "video", 0)
    assert state == "eligible"
    centers, data = selected
    assert data.shape == (7, 32, 32, 3)
    for j, (x, y) in enumerate(centers):
        np.testing.assert_array_equal(data[j], f[y-16:y+16, x-16:x+16])
        for ax, ay in centers[:j]:
            assert max(abs(x-ax), abs(y-ay)) >= 48
    _, other = tiles(f, box, "video", 0)
    assert centers == other[0]


def test_stimuli_hold_everything_except_the_registered_effects_fixed():
    f, box = image(), (0, 0, 384, 224)
    _, selected = tiles(f, box, "agentnet", 0)
    points, patches = selected
    a, b = points[:2]
    now = f.copy()
    for j, (x, y) in enumerate(points[:2]):
        now[y-16:y+16, x-16:x+16] = patches[1-j]
    trials = list(stimuli("agentnet", 0, f, now, selected))
    assert len(trials) == (3*6+1)*2
    outside = np.ones(f.shape[:2], bool)
    for x, y in points:
        outside[y-16:y+16, x-16:x+16] = False
    for left, right in zip(trials[::2], trials[1::2], strict=True):
        assert left.goals == right.goals
        assert left.for_shape(0) == right.for_shape(1)
        assert not np.array_equal(left.frame.overlay, right.frame.overlay)
        for key in ("before", "now", "proposals"):
            np.testing.assert_array_equal(getattr(left.frame, key), getattr(right.frame, key))
        if left.mode != "thumbnail":
            np.testing.assert_array_equal(left.frame.before, f)
            np.testing.assert_array_equal(left.frame.now[outside], f[outside])
        if left.case == "alias":
            assert sum(t.status == "ambiguous" for t in left.goals) == 1
        if left.case in ("remove", "replace"):
            assert sum(t.status == "absent" for t in left.goals) == 1
        if left.case in ("swap", "move", "pair"):
            assert all(t.status == "moved" for t in left.goals)
        if left.mode == "natural":
            assert left.goals == (Truth("moved", b), Truth("moved", a))
            np.testing.assert_array_equal(left.frame.now, now)
        if left.mode == "screen_exact" and left.case == "stay":
            np.testing.assert_array_equal(left.frame.now, f)


def test_summary_uses_groups_and_never_counts_lost_natural_pixels_as_absence():
    pytest.importorskip("cv2")
    from openskydive.refer_transfer.probe import assess, paired, source_report

    assert assess(Truth("unknown", None), None) == "unscored"
    assert assess(Truth("absent", None), None) == "reject"
    assert assess(Truth("ambiguous", None), (1, 2)) == "false_selection"
    assert assess(Truth("still", (30, 40)), (45, 55)) == "hit"
    assert assess(Truth("still", (30, 40)), (46, 55)) == "wrong"

    class Reject:
        def bind(self, before, overlay, boxes, method, *, asked):
            assert asked and overlay.shape == (224, 384, 4)
            assert boxes.shape == (2, 4)

        def locate(self, memory, now, query, by_order):
            assert not by_order and query in (0, 1)
            return SimpleNamespace(xy=None)

    blank, f = image()*0, image()
    report = source_report(Reject(), "video", np.stack([f, blank, blank]),
                           [Pair(n, n+1, (0, 0, 384, 224)) for n in range(2)],
                           dict(selected_groups=2))
    assert report["coverage"] == .5 and report["selection"]["low_texture"] == 1
    results = report["scores"]
    assert all(m in results for m in MODES)
    assert results["natural"]["support"]["unknown"] == dict(objects=2, groups=1)
    assert results["screen"]["displaced"]["n"] == 1
    assert results["screen"]["displaced"]["low"] is None
    assert results["screen"]["methods"]["learned"]["all"]["total"] == 24
    assert results["screen"]["methods"]["learned"]["all"]["reject"] == 6
    assert "trajectory" not in json.dumps(report)
    groups = [{("m", "learned", "k"): Counter(hit=1, visible=1),
               ("m", "ncc", "k"): Counter(hit=0, visible=1)},
              {("m", "learned", "k"): Counter(hit=0, visible=4),
               ("m", "ncc", "k"): Counter(hit=4, visible=4)}]
    ci = paired(groups, "m", "k", "hit", "visible")
    assert ci["n"] == 2 and ci["effect"] == 0 and ci["low"] < 0 < ci["high"]
