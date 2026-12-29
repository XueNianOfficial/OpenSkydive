"""New camera and time controls on non-held-out worlds only."""
import numpy as np

from openskydive.revision_memory import eval_robust as r
from openskydive.revision_memory import report_robust as portable


def test_clock_is_ordered_and_preserves_pixels():
    world=r.raw_inputs("dev",0,2)
    shifted=r.episodes(world,"time")
    for old,new in zip(world,shifted):
        gap=np.diff(np.r_[new.times_ms,0])
        assert (gap>0).all() and (gap>=180).sum()==6 and (gap<=10).sum()==18
        assert np.array_equal(new.frames,old.frames)
        assert np.array_equal(new.current,old.current)
        assert new.elapsed_ms[0]==0


def test_color_curve_and_translation_for_all_four_styles():
    world=r.raw_inputs("dev",0,4)
    color=r.episodes(world,"camera")
    both=r.episodes(world,"both")
    assert r.pixel_read(both).correct.all()
    for a,b,c in zip(world,color,both):
        assert np.array_equal(b.current,c.current)
        assert np.array_equal(b.frames,c.frames)
        assert np.array_equal(a.times_ms,b.times_ms)
        assert not np.array_equal(a.frames,b.frames)
        assert (a.commands,a.prepared,a.lag)==(c.commands,c.prepared,c.lag)
    assert np.array_equal(r.CURVE[:,0],[0,0])
    assert np.array_equal(r.CURVE[:,-1],[255,255])


def test_verified_no_clipping_or_hidden_clock_goal():
    worlds=r.raw_inputs("dev",4,1)
    obs=r.episodes(worlds,"both")
    for p in obs:
        assert np.array_equal(p.current,obs[0].current)
        assert np.array_equal(p.times_ms,obs[0].times_ms)
    a=np.stack([p.current for p in worlds])
    b=r.camera(a,[p.seed for p in worlds],"both")
    assert np.array_equal(b,np.stack([p.current for p in obs]))


def test_hand_coded_control_replay_on_dev():
    worlds=r.raw_inputs("dev",0,2)
    obs=r.episodes(worlds,"both")
    cached=r.pixel_read(obs)
    paths,ledger=r.render_rule(worlds,obs,"both",cached)
    assert paths.shape==(64,16)
    score,_=r.summary(cached,ledger)
    assert score["sixteen"]==4
    assert score["good_read_bad_control"]==0


def test_compact_masks_keep_swap_and_direction_distinct():
    row=dict(model="clean",first=12,second=10,marks1=1,marks2=2,indices="0.1.0.1.0.1.0.1",
             static=65535,swap=65534,**{flag:0 for flag in portable.COUNTED})
    result=portable.scene(row)
    assert result["sixteen"]==1 and result["stable"]==1
    assert result["good_read_bad_control"]==1 and result["all4"]==1
    assert result["branches"]==31 and result["four"]==7
