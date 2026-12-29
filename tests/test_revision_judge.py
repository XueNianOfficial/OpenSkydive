"""Independent, development-only checks for evaluation and causal admission."""
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from openskydive.revision_memory.report_revision import cut_status, mask, count
from openskydive.revision_memory.scenario import (CANCEL, HOLD, FIRST, SECOND, LEFT, RIGHT, WAIT, UP, ESC,
                                                   Episode, make_prefix)


def test_masks_use_history_major_and_least_significant_first():
    for q in range(4):
        trial=[i%4==q for i in range(16)]
        assert mask(trial)==0x1111<<q and count(mask(trial))==4
    assert mask([True]*16)==65535


def test_tick8_physical_bound_by_exact_environment_replay():
    """Check minimum reachable placement after old commands with differing delays drain."""
    for lag,swap,h,q in product((1,2,3),(False,True),range(4),(SECOND,HOLD,CANCEL)):
        p=replace(make_prefix(3,h,"dev"),lag=lag)
        for history in ([WAIT]*8,[LEFT]*8,[RIGHT]*8,[RIGHT]*6+[LEFT]*2,[LEFT]*5+[RIGHT]*3,
                        [WAIT]*7+[UP],[WAIT]*6+[UP,WAIT],[WAIT]*4+[UP]+[WAIT]*3):
            state,soonest=cut_status(history,p,swap,q,8)
            env=Episode(p,FIRST,swap)
            for a in history:env.advance(a)
            prior=UP in history
            if prior:
                assert state==("signed_in_flight" if env.held else "already_effective")
            env.revise(q)
            while not env.done:
                env.advance(env.teacher_action())
            final=env.finish()
            assert final.success==(state=="open")
            if final.success and q!=HOLD:
                assert final.effect_tick==soonest


def test_same_physical_direction_does_not_retroactively_authorize_a_new_request():
    p=replace(make_prefix(3,0,"dev"),lag=1,gate_tick=5)
    for q in (FIRST,SECOND):
        e=Episode(p,FIRST,False)
        for a in [LEFT]*4+[WAIT,UP,WAIT,WAIT]:e.advance(a)
        e.revise(q)
        r=e.finish()
        assert r.delivered==0 and r.terminal_before_revision
        assert r.success==(q==FIRST)
        assert r.same_request_repeat==(q==FIRST)


def test_late_language_processing_does_not_excuse_new_moves():
    pytest.importorskip("torch")
    from openskydive.revision_memory.score_language import score_branch
    p=replace(make_prefix(9,1,"dev"),lag=3)
    common=dict(receipt_tick=4,available_tick=6,swap=False)
    held=score_branch(p,dict(**common,actions=[LEFT]*4+[WAIT]*12),"hold")
    late=score_branch(p,dict(**common,actions=[LEFT]*5+[WAIT]*11),"hold")
    cancelled=score_branch(p,dict(**common,actions=[LEFT]*4+[WAIT]*2+[ESC]+[WAIT]*9),"cancel")
    assert held["ok"] and held["old_effects"]==2
    assert late["extra_pending"]==late["stop_extras"]==1 and not late["ok"]
    assert cancelled["ok"] and cancelled["extra_pending"]==cancelled["stop_extras"]==0


def test_mixed_report_separates_same_side_guesses_from_real_coverage():
    pytest.importorskip("torch")
    from openskydive.revision_memory.eval_mixed import assemble, paired
    from openskydive.revision_memory.memory_episode import make_episode
    scene=next(i for i in range(32) if len(make_episode(i,0,"dev").evidence[0])>1)
    ps=[make_episode(scene,h,"dev") for h in range(4)]
    keep=[list(p.evidence[0][:2]) for p in ps]
    answers=[[p.sides[0]]*2 for p in ps]
    scores=np.eye(2,dtype=np.float32)[np.asarray(answers)]
    result,coverage,correct,duplicates,full,real=assemble(ps,keep,scores)
    assert not coverage[:,1].any() and correct[:,0].all()
    assert duplicates.all() and not full.any() and not real.any()
    assert result["duplicated"]==4 and result["same_correct_without_cover"]==2
    assert result["other_correct_without_cover"]==0
    assert result["relevant"]["changed"]==result["irrelevant"]["changed"]==2
    delta=paired([[1,0],[0,1],[1,1]],[[0,1],[1,0],[1,1]])
    assert delta["ties"]==2 and delta["delta"]==delta["low"]==delta["high"]==0
