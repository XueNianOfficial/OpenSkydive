"""T1 input invariance. These tests never generate the sealed scene partition."""
from collections import Counter

import numpy as np
import pytest

from openskydive.revision_memory.clock_scene import SPLITS, make_clock_scene, time_target
from openskydive.revision_memory.scenario import Episode


@pytest.mark.parametrize("split",["train","dev"])
def test_clock_twins_and_immutable_physical_stream(split):
    start,n=SPLITS[split]
    cells=Counter()
    for seed in range(n):
        copies=[]
        for h in (1,2):
            a,b=[make_clock_scene(seed,h,k,split) for k in (0,1)]
            assert a.seed==b.seed==start+seed
            assert np.array_equal(a.frames,b.frames)
            assert np.array_equal(a.current,b.current)
            assert (a.lag,a.swap_tick,a.gate_tick,a.commands,a.layout,a.prepared)==(
                    b.lag,b.swap_tick,b.gate_tick,b.commands,b.layout,b.prepared)
            assert a.sides==b.sides==divmod(h,2)
            assert a.times_ms[[0,-1]].tolist()==b.times_ms[[0,-1]].tolist()
            assert sum(a.times_ms!=b.times_ms)>0
            assert a.evidence==b.evidence and a.cue_indices==b.cue_indices
            held=[np.array_equal(a.times_ms[list(steps)],b.times_ms[list(steps)]) for steps in a.evidence]
            assert sum(held)==1
            for p in (a,b):
                assert p.elapsed_ms[0]==0 and p.times_ms[-1]<0
                assert np.diff(p.times_ms).min()>=4
                midpoint=p.times_ms[list(p.cue_indices)].mean()
                assert midpoint < -900 or midpoint > -800
                assert time_target(p,2)==time_target(p,4)==int(midpoint < -900)
            assert time_target(a,2)!=time_target(b,2)
            if h==1:cells[held.index(True),time_target(a,2)]+=1
            copies.append((a,b))
        for x,y in zip(*copies):
            assert np.array_equal(x.times_ms,y.times_ms)
            assert np.array_equal(x.current,y.current)
            assert np.array_equal(Episode(x,0,False).rgb(),x.current)
            changed=np.flatnonzero((x.frames!=y.frames).any((1,2,3)))
            assert tuple(changed)==x.evidence[0]+x.evidence[1]
    assert len(cells)==4 and set(cells.values())=={n//4}


def test_invalid_inputs():
    with pytest.raises(ValueError):make_clock_scene(240,1,0,"train")
    with pytest.raises(ValueError):make_clock_scene(0,0,0,"dev")
    with pytest.raises(ValueError):make_clock_scene(0,1,2,"dev")
    with pytest.raises(ValueError):time_target(make_clock_scene(1,1,0,"dev"),3)
