"""T1b is separate from the sealed T1 treatment. Use only development streams here."""
from dataclasses import replace
import numpy as np

from openskydive.revision_memory.clock_scene import make_clock_scene,time_target


def test_three_clocks_six_references_and_preserved_images():
    for seed in range(32):
        for history in (1,2):
            a,b=[make_clock_scene(seed,history,c,"dev") for c in (0,1)]
            m=replace(a,times_ms=(a.times_ms+b.times_ms)//2)
            assert np.array_equal(m.frames,a.frames)
            assert np.diff(m.times_ms).min()>=4
            assert np.array_equal(m.times_ms[[0,-1]],a.times_ms[[0,-1]])
            assert -887.5<=m.times_ms[list(m.cue_indices)].mean()<=-812.5
            assert [time_target(m,t) for t in (2,4)]==[0,1]
            assert time_target(a,2)==time_target(a,4)
            assert time_target(a,2)!=time_target(b,2)
