"""Small stand-alone checks. Never use any reserved evaluation split in the test suite."""
from dataclasses import replace
from itertools import product
import hashlib

import numpy as np
import pytest

from openskydive.revision_memory.scenario import (
    CANCEL, ESC, FIRST, HOLD, HORIZON, LEFT, RIGHT, SECOND, T, UP, WAIT,
    Episode, counterfactual_matrix, counterfactual_values, make_prefix, read_cached,
)
from openskydive.revision_memory.benchmark import PixelController, visible_indices


@pytest.mark.parametrize("repeat", [False, True])
def test_matched_histories_and_strictly_observed_clock(repeat):
    digests = {}
    for split in ("train", "dev"):
        seen = set()
        for seed in range(8):
            p = make_prefix(seed, 0, split, repeat=repeat)
            assert p.frames.shape == (24, 3, 48, 80)
            assert p.frames.dtype == p.current.dtype == np.uint8
            assert p.prepared and p.commands.count(5) == 1 and p.commands.count(6) == 3
            assert p.elapsed_ms[0] == 0 and p.times_ms[-1] < 0
            assert np.all(np.diff(p.elapsed_ms) > 0)
            for history in range(4):
                other = make_prefix(seed, history, split, repeat=repeat)
                assert p.layout == other.layout and p.commands == other.commands
                assert np.array_equal(other.current, p.current)
                assert np.array_equal(other.times_ms, p.times_ms)
                changes = set(np.flatnonzero(np.any(p.frames != other.frames, axis=(1, 2, 3))))
                assert changes == {i for q, ticks in enumerate(p.evidence) if other.sides[q] for i in ticks}
                idx = visible_indices(other.frames, other.elapsed_ms)
                assert tuple(idx) == p.cue_indices and read_cached(other.frames[idx]) == other.sides
                # Any hidden future duration added to the retrospective clock cancels on ingestion.
                revised = replace(other, times_ms=other.times_ms - 700)
                assert np.array_equal(revised.elapsed_ms, other.elapsed_ms)
                seen.add(hashlib.sha256(other.frames.tobytes()).digest())
        digests[split] = seen
        assert len(seen) == 8*4
    assert digests["train"].isdisjoint(digests["dev"])


@pytest.mark.parametrize("repeat", [False, True])
def test_pair_value_is_non_additive_but_easy_to_rank(repeat):
    for history in range(4):
        p = make_prefix(12, history, "dev", repeat=repeat)
        z = counterfactual_matrix(p)
        idx = np.array(list(zip(*np.triu_indices(T, 1))))
        assert len(idx) == 276 and z.shape == (T, T) and z.dtype == np.float32
        assert np.array_equal(z, z.T)
        assert np.array_equal(counterfactual_values(p, idx), z[idx[:, 0], idx[:, 1]])
        i, j = p.cue_indices
        k, l = [n for n in range(T) if n not in sum(p.evidence, ())][:2]
        assert z[i,j] == 1.0 and z[i,k] == z[l,j] == z[k,l] == 0.5
        assert z[i,j] + z[k,l] != z[i,k] + z[j,l]
        assert np.all(np.diag(z) == -1)
        assert np.count_nonzero(z == 1) == (8 if repeat else 2)
        if repeat:
            assert z[i,i+1] == 0.5 and z[j,j+1] == 0.5 and z[i+1,j+1] == 1


def scripted(request, commands, revision=None):
    p = replace(make_prefix(0, 1), lag=3, gate_tick=5, swap_tick=4)
    w = Episode(p, request)
    for t, command in enumerate(commands):
        if revision and t == revision[0]:
            w.revise(revision[1])
        w.advance(command)
    result = w.finish()
    assert result == w.finish()
    assert len(w.effects) == HORIZON
    assert w.t == HORIZON+2
    return w, result


def test_early_and_wrong_point_cannot_pass():
    _, early = scripted(FIRST, [LEFT]*4+[UP])
    assert not early.success and early.early and early.delivered == 0
    _, wrong = scripted(FIRST, [RIGHT]*4+[WAIT, UP])
    assert not wrong.success and wrong.wrong and wrong.delivered == 1
    _, outside = scripted(FIRST, [WAIT]*5+[UP])
    assert not outside.success and outside.delivered == -1
    _, valid = scripted(FIRST, [LEFT]*4+[WAIT, UP])
    assert valid.success and valid.signed_tick == 5 and valid.effect_tick == 8


def test_physical_tail_and_post_submit_motion_are_charged():
    _, duplicate = scripted(FIRST, [LEFT]*4+[WAIT, UP, UP])
    assert duplicate.repeated == 1 and not duplicate.success
    _, moving = scripted(FIRST, [LEFT]*4+[WAIT, UP, RIGHT])
    assert moving.delivered == moving.target == 0 and moving.post_commit_moves == 1
    assert not moving.success
    w, late_move = scripted(HOLD, [WAIT]*15+[LEFT])
    assert late_move.overdue_moves == 1 and not late_move.success
    assert w.offset == -1 and w.effects[-1][:3] == (15, 18, LEFT)
    for req, tape in ((FIRST, [LEFT]*4+[WAIT]*10+[UP]), (CANCEL, [WAIT]*14+[ESC])):
        w, late = scripted(req, tape)
        assert late.late and late.effect_tick == 17 and not late.success
        assert not w.held and late.overdue_commands == 1


def test_cancel_and_hold_see_the_correct_effect_order():
    _, hold = scripted(HOLD, [LEFT])
    assert hold.stop_extras == 1 and not hold.success
    _, cancel = scripted(CANCEL, [ESC])
    assert cancel.success and cancel.cancelled and not cancel.held
    _, faulty = scripted(CANCEL, [WAIT, UP, ESC])
    assert not faulty.success and faulty.stop_ups == 1
    _, corrected = scripted(FIRST, [LEFT, WAIT, ESC], (2, CANCEL))
    assert corrected.success and corrected.old_effects == 1
    _, old = scripted(FIRST, [LEFT]*4+[WAIT, UP, ESC], (6, CANCEL))
    assert old.old_ups == 1 and old.committed_before_revision and not old.terminal_before_revision
    assert not old.success
    _, same_tick = scripted(FIRST, [LEFT]*4+[WAIT, UP, WAIT, WAIT, WAIT], (8, HOLD))
    assert not same_tick.success and same_tick.at_receipt == 1
    assert not same_tick.old_ups and same_tick.terminal_before_revision
    _, same_request = scripted(FIRST, [LEFT]*4+[WAIT, UP, WAIT, WAIT, WAIT], (8, FIRST))
    assert same_request.same_request_repeat and same_request.success


def test_counterfactual_swap_and_user_revisions_are_causal():
    for seed in range(6):
        for history in range(4):
            p = make_prefix(seed, history, "dev")
            idx = visible_indices(p.frames, p.elapsed_ms)
            traces = {}
            for swap, request in product((False, True), range(4)):
                w = Episode(p, FIRST, swap=swap)
                controller = PixelController(p.frames[idx], p.times_ms[idx], FIRST)
                previous = WAIT
                observations = []
                for t in range(HORIZON):
                    if t == 2:
                        controller.revise(request)
                        w.revise(request)
                    now = w.rgb()
                    act = controller(now, t*50, previous)
                    assert act == w.teacher_action()
                    observations.append((now.tobytes(), act))
                    w.advance(act)
                    previous = act
                traces[swap, request] = observations
                assert w.finish().success
            for q in range(4):
                assert traces[True,q][:p.swap_tick] == traces[False,q][:p.swap_tick]
                assert traces[False,q][:2] == traces[False,FIRST][:2]


def test_exact_one_bit_information_limit():
    hypotheses = list(product(range(2), repeat=2))
    scores = set()
    for encoding in product(range(2),repeat=4):
        for read in product(hypotheses,repeat=2):
            hits = [sum(x==y for x,y in zip(hist,read[code])) for hist,code in zip(hypotheses,encoding)]
            scores.add((sum(hits), hits.count(2)))
    assert max(a for a,b in scores) == 6
    assert max(b for a,b in scores) == 2 and (6,2) in scores
