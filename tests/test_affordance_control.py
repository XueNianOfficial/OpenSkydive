import numpy as np
import pytest

from openskydive.flow.affordance_control import distances, fit_threshold


def test_aligned_patches_and_frozen_reference():
    reference = np.zeros((2, 3, 24, 24), dtype=np.float32)
    current = reference.copy()
    current[0, :, :12] = 1
    current[1] = 0.25
    np.testing.assert_array_equal(distances(reference, current), [0.5, 0.25])
    assert not reference.any()
    with pytest.raises(ValueError):
        distances(reference, current[:1])
    current[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        distances(reference, current)


def test_equal_distances_stay_together_and_ties_favor_wait():
    assert fit_threshold([0, 0], [True, False]) < 0
    assert fit_threshold([0.2, 0.4, 0.6], [True, False, True]) == 0.2
    with pytest.raises(ValueError):
        fit_threshold([0, 1], [0, 1])


def test_unchanged_initially_disabled_patch_is_falsely_enabled():
    cutoff = fit_threshold([0, 0.25], [True, False])
    disabled = np.full((1, 3, 24, 24), 0.75, dtype=np.float32)
    assert distances(disabled, disabled.copy())[0] <= cutoff


def test_global_brightness_shift_causes_false_waits_on_unchanged_controls():
    cutoff = fit_threshold([0.01, 0.25], [True, False])
    enabled = np.full((4, 3, 24, 24), 0.5, dtype=np.float32)
    assert (distances(enabled, enabled + 0.125) > cutoff).all()
