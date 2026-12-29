"""Only synthetic checks for component splits, causal storage, weak targets and retrieval."""
import numpy as np
import pytest

from openskydive.revision_memory.memory_video import (
    BINS, H, W, RADIUS, POLICIES, VideoMemory, blocks, certify_cache, descriptors,
    fit_component_ridge, training_moments, weak_targets,
)
from openskydive.revision_memory.memory_video_index import (
    APPS, Clip, CheckedFrames, fold_map, gaps, permitted_rows,
)


def history(n, seed):
    return np.random.default_rng(seed).integers(0, 256, (n, H, W), np.uint8)


def test_fold_balance_is_by_component_and_lazy_access_is_guarded():
    synthetic = []
    for app, many in zip(APPS, (8, 12, 17)):
        for i in range(38):
            key = "linked" if i < many else app+str(i)
            synthetic.append(Clip(app, key, (len(synthetic),)))
    first, second = fold_map(synthetic)
    assert len(first) == len(second) == 57
    assert len({synthetic[i].group for i in first}) == 21
    assert len({synthetic[i].group for i in second}) == 57
    allowed = permitted_rows(synthetic, first)
    assert not allowed.intersection(permitted_rows(synthetic, second))
    # The membership guard fires before any archive is opened or sought.
    from pathlib import Path
    reader = CheckedFrames(Path("nonexistent-synthetic-video-root"), allowed)
    with pytest.raises(ValueError):
        reader.read(second[0])
    assert sum(map(len, gaps(161))) == 161-72


@pytest.mark.parametrize("policy", POLICIES)
def test_equal_budget_future_mutations_and_copy_semantics(policy):
    tape = history(31, 340)
    writer = VideoMemory(policy, np.linspace(-.1, .1, 45))
    for frame in tape[:24]:
        pixels = frame.copy()
        writer.push(pixels)
        pixels.fill(0)
    expected = 2065920 if policy == "full" else 344320
    assert writer.slots.nbytes == expected
    mask, dup = certify_cache(writer, tape[:24])
    assert not dup and mask[-1].all()
    earlier = mask.copy()
    tape[24:] = 0
    for frame in tape[24:]:
        writer.push(frame)
    assert np.array_equal(earlier, mask)
    certify_cache(writer, tape[-24:])
    fresh = VideoMemory(policy, np.linspace(-.1, .1, 45))
    for frame in tape[:24]:
        fresh.push(frame)
    assert np.array_equal(fresh.selection(), earlier)


def test_expiration_wrap_and_repeated_images_use_real_slots():
    writer = VideoMemory("count")
    repeated = np.zeros((H, W), np.uint8)
    for t in range(513):
        writer.push(repeated)
        if t < 23:
            continue
        mask, duplicate = certify_cache(writer, np.broadcast_to(repeated, (24, H, W)))
        selected = np.flatnonzero(mask[:, 0])+t-23
        assert selected[-1] == t and selected.min() >= t-23 and len(selected) <= 4
        assert np.all(selected[:-1] % 8 == 0)
        assert duplicate == int(mask.sum())-BINS
        if t == 23:
            assert selected.tolist() == [0, 8, 16, 23]
        if t == 24:
            assert selected.tolist() == [8, 16, 24]


def test_weak_labels_may_see_the_future_but_the_score_may_not():
    frames = history(17, 610)
    frames[:8] = frames[0]
    tiles = blocks(frames)
    target = weak_targets(tiles)
    assert np.all(target == 1)
    feature = descriptors(0, tiles[0], tiles[1], np.zeros(BINS))
    frames[8:] = frames[0]
    altered = blocks(frames)
    assert np.all(weak_targets(altered) == 0)
    assert np.array_equal(feature, descriptors(0, altered[0], altered[1], np.zeros(BINS)))
    assert feature.shape == (8, 45)


def test_component_weighting_does_not_multiply_repeated_members():
    a = training_moments(history(17, 44))
    b = training_moments(history(17, 110))
    w1 = fit_component_ridge([[a], [b]])
    w2 = fit_component_ridge([[a, a, a, a], [b]])
    assert w1.shape == (45,) and np.allclose(w1, w2)


def test_source_exclusion_coverage_and_ambiguity():
    cv2 = pytest.importorskip("cv2")
    from openskydive.revision_memory.memory_video_score import (
        adjudicate, draw_questions, distorted, independent_scores, measure,
    )
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    tape = history(RADIUS, 99)
    source = next(draw_questions(tape, np.random.default_rng(410)))[1]
    _, _, x, y, needle = source
    mask = np.ones((RADIUS, BINS), bool)
    vis, kind, possible = adjudicate(tape, source)
    assert (vis, kind) == ("absent", "unique") and possible.sum() == 1
    for q in (needle, distorted(needle)):
        values = measure(tape, source, possible, mask, independent_scores(tape, q))
        assert values.tolist() == [1, 1, 1, 1, 0, 0, 192, 184]
    tape[-1, y:y+32, x:x+32] = needle
    vis, kind, possible = adjudicate(tape, source)
    assert (vis, kind) == ("visible", "unique")
    values = measure(tape, source, possible, mask, independent_scores(tape, needle))
    assert values[4] == values[5] == 1
    tape[-1, y:y+32, x:x+32] = np.maximum(needle.astype(int)-10, 0)
    assert adjudicate(tape, source)[0] == "uncertain"
    tape[-1] = 0
    tape[-1, :32, (W-32 if x < W//2 else 0):(W if x < W//2 else 32)] = needle
    assert adjudicate(tape, source)[:2] == ("visible", "ambiguous")
    assert all(q is None for _, q in draw_questions(np.zeros_like(tape), np.random.default_rng(7)))


def test_end_to_end_crossfit_without_real_frames_or_identifiers():
    import json
    cv2 = pytest.importorskip("cv2")
    from openskydive.revision_memory.memory_video_run import arrivals, execute, training_buckets
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    assert arrivals(23, 0, 0) == []
    assert arrivals(24, 0, 0) == [23]
    assert training_buckets(16, 0, 0) == []
    assert training_buckets(17, 0, 0) == [0]
    clips = [Clip("excel", "hidden-left", tuple(range(120))),
             Clip("blender", "hidden-right", tuple(range(120, 240)))]
    opened = []

    class Simulated:
        def __init__(self, allowed):
            self.allowed = allowed
            pairs = {x//120 for x in allowed}
            assert len(pairs) == 1
            opened.append(pairs.pop())
            self.count = 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self, index):
            assert index in self.allowed and index % 120 in (*range(24, 48), *range(72, 96))
            self.count += 1
            return history(1, index)[0]

    result, _ = execute(clips, ((0,), (1,)), Simulated)
    assert opened == [0, 1, 1, 0]
    assert "hidden-" not in json.dumps(result)
    stats = result["evaluation"]
    assert stats["events"] == 4 and stats["frames"] == 96
    assert stats["primary"]["all"]["totals"][-1] == [24, 24, 24, 24, 0, 0, 24*192, 24*184]
    for record in result["training"].values():
        assert record["candidates"] == 128 and record["checked_rows"] == 34
        assert len(record["coefficient_sha256"]) == 64
    with pytest.raises(AssertionError):
        execute([clips[0], Clip("blender", "hidden-left", clips[1].indices)], ((0,), (1,)), Simulated)
