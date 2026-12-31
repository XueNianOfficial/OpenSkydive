"""Differential replay and protocol tests. Local checkpoint tests skip if absent."""
import numpy as np
import pytest

from openskydive.tempo.judge import CONTROL, VISUAL, Group, PixelMemo, Runtime, replay
from openskydive.tempo.live import dummy_bundle


@pytest.mark.skipif(not (VISUAL.is_file() and CONTROL.is_file()), reason="Local frozen checkpoints")
def test_original_controller_and_cached_replay_are_identical():
    import torch
    torch.set_num_threads(1)
    rt = Runtime()
    bank = rt.prepare(5)
    groups = [Group(policy, 1, "oracle") for policy in ("p0", "p3", "rule", "learned")]
    args = (rt, bank, 5, groups, [7, 5, 3, 1], [13, 9, 7, 3],
            ["unsure", "time", "cancel", "second"], dummy_bundle())
    raw = replay(*args)
    assert raw == replay(*args, memo=PixelMemo())
    for row in raw:
        assert not any(map(int, row["actions"][row["receipt"]:row["ready"]]))
        assert "1" not in row["veto"][row["receipt"]:]
    assert all(row["actions"][7:] == "0"*9 for row in raw[:8])
    with pytest.raises(ValueError):
        replay(rt, bank, 5, groups[:1], [5], [4], ["time"])


def test_history_cache_keys_are_exact_screen_bytes():
    import torch
    from openskydive.revision_memory.control import visual_features
    images = np.random.default_rng(9).integers(256, size=(8, 3, 48, 80), dtype=np.uint8)
    images[1] = images[0]
    memo = PixelMemo()
    assert torch.equal(memo.encode(images), visual_features(torch.from_numpy(images)))
    assert len(memo.rows) == 7
    images[1, 0, 0, 0] ^= 1
    assert torch.equal(memo.encode(images), visual_features(torch.from_numpy(images)))
    assert len(memo.rows) == 8
