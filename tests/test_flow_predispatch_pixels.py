"""Synthetic pixel controls for a second, optional pre-dispatch read."""

from dataclasses import replace

import numpy as np
import pytest

from openskydive.flow import cancel
from openskydive.flow import predispatch_pixels as pixels
from openskydive.flow.servo_pixels import read_target


def test_only_one_clock_and_one_source_can_detect_disappearance():
    table = pixels.experiment()
    assert len(table) == 2 * 5 * 16
    for (scene, kind, lag, tail), (codes, region, pointer) in table.items():
        timely = lag + tail <= 2
        assert timely == ((lag, tail) == (2, 0))
        assert region == (96 if timely and kind == "desktop" else 0)
        assert pointer == (96 if timely and kind in ("desktop", "pointer") else 0)
        if scene == "stable":
            assert codes == "H" * 96
        elif kind == "desktop" and timely:
            assert codes == "V" * 96
        else:
            assert codes == "M" * 96


def test_pointer_can_veto_but_never_refreshes_target():
    p = cancel.proposals()[0]
    first, second = pixels.samples(p, "stable", "pointer", moved=(0, 0))
    np.testing.assert_array_equal(first.pixels[..., :3], second.pixels[..., :3])
    assert pixels.decide((first, second), 2, 0) == ("visual", 160000, 162000)
    assert pixels.decide((first, second), 2, 2) == ("dispatch", 160000, 160000)


def test_unrelated_pixels_and_old_surface_keep_both_clocks():
    p = cancel.proposals()[0]
    first, other = pixels.samples(p, "hidden", "unrelated")
    assert not np.array_equal(first.pixels, other.pixels)
    assert pixels.decide((first, other), 2, 0) == ("dispatch", 160000, 160000)
    assert pixels.decide(pixels.samples(p, "hidden", "reread"), 2, 0) == (
        "dispatch",
        160000,
        160000,
    )
    with pytest.raises(ValueError, match="future"):
        pixels.decide((first, replace(other, region=163000)), 2, 0)


def test_later_pixels_cannot_revive_a_canceled_click():
    p = cancel.proposals()[0]
    first, restored = pixels.samples(p, "rebound", "desktop")
    assert read_target(first.pixels) is None
    assert read_target(restored.pixels) == p.current
    assert pixels.decide((first, restored), 2, 0)[0] == "visual"


def test_disappearing_at_163ms_is_indistinguishable(monkeypatch):
    original = cancel.world

    def delayed(p, scene, at):
        if scene == "after_probe":
            return None if at >= 163000 else original(p, "stable", at)
        return original(p, scene, at)

    monkeypatch.setattr(cancel, "world", delayed)
    for p in cancel.proposals():
        stable = pixels.samples(p, "stable", "desktop")
        late = pixels.samples(p, "after_probe", "desktop")
        for a, b in zip(stable, late, strict=True):
            np.testing.assert_array_equal(a.pixels, b.pixels)
        decision, region, _ = pixels.decide(late, 2, 0)
        assert decision == "dispatch" and region == pixels.PROBE
        assert cancel.score(p, "after_probe", decision, cancel.NORMAL) == "M"
