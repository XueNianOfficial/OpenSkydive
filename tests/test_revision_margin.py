"""Synthetic unit tests for independent feedback and the speed/accuracy tradeoff."""
import numpy as np
import pytest
import torch

from openskydive.revision_memory.control import ControlNet, ControlFactory
from openskydive.revision_memory.margin import (
    PREFIXES, SIZE, WAIT, FIRST, TICK_MS, HORIZON, Episode, observe, roll, table_index, fit_simple, pick,
)
from openskydive.revision_memory.margin_score import matched, score


@pytest.fixture(scope="module",autouse=True)
def single_thread():
    saved=torch.get_num_threads()
    rng=torch.random.get_rng_state()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(saved)
        torch.random.set_rng_state(rng)


class Writer:
    def __init__(self):
        self.cache=[]
        self.clock=[]

    def push(self,image,stamp):
        self.cache.append(image)
        self.clock.append(stamp)

    def snapshot(self):
        return np.stack(self.cache[-2:],axis=1),np.stack(self.clock[-2:],axis=1),None


class Reader:
    def new_writer(self,method,batch):
        assert batch==1 and method=="learned"
        return Writer()

    def batch_read(self,cache,times,now):
        assert (times<0).all()
        return np.tile(np.eye(2),(len(now),1,1))


def test_branch_replay_equals_fresh_individual_episode():
    net=ControlNet()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        for head,code in enumerate((1,2,0,4)):
            net.policy[-1].bias[head*5+code]=10.
    factory=ControlFactory(net,None,"neural","cpu")
    point=observe(Reader(),factory,"train",3)
    assert point.features.shape==(4,SIZE)
    snapshot=point.motor.state.clone()
    projected=point.motor.issued.offset.copy()
    events=((0,99,0),(1,3,2),(2,4,4),(3,5,5))
    waits=(0,1,2,1)
    results=roll(point,factory,waits,events=events)
    assert torch.equal(snapshot,point.motor.state)
    assert np.array_equal(projected,point.motor.issued.offset)
    for i,(_,swap) in enumerate(PREFIXES):
        for j,(request,on,lag) in enumerate(events):
            episode=Episode(point.prefixes[i],FIRST,swap)
            controller=factory.from_logits(np.eye(2),FIRST)
            last=WAIT
            for t in range(HORIZON):
                if t==on:
                    episode.revise(request)
                if t==on+lag:
                    controller.revise(request)
                a=controller(episode.rgb(),t*TICK_MS,last)
                last=WAIT if 2<=t<2+waits[i] or on<=t<on+lag else a
                episode.advance(last)
            outcome=episode.finish()
            assert outcome.success==results["success"][i,j]
            assert outcome.old_effects==results["old_effects"][i,j]
            assert outcome.wrong==results["wrong"][i,j]
            assert outcome.stop_extras==results["stop_extra"][i,j]
            assert (outcome.effect_tick if outcome.success and outcome.effect_tick is not None
                    else 17)==results["duration"][i,j]


def test_features_and_table_ignore_future_choices():
    x=np.zeros((3,SIZE),np.float32)
    x[:,2+5]=1
    x[:,-1]=[0,.2,-.4]
    x[-1,0]=1
    assert table_index(x).tolist()==[0,1,5]
    constant,table=fit_simple(x,np.array([[1,0,0],[0,1,0],[0,1,0]],float))
    assert constant==1 and table.tolist()==[0,1,1,1,1,1]
    when=np.zeros((3,3,17))
    when[...,6]=1
    future=np.zeros((3,3,60))
    future[:,2]=.5
    choices=pick(x,when,future,constant,table)
    assert choices["learned"].tolist()==[2,2,2]
    assert choices["lag"].tolist()==[0,1,2]


def test_time_matched_mixture_does_not_reward_stalling():
    def profile(ms,u):
        return dict(penalized_ms=ms,normal_success=1,edit_success=.9,utility=u)
    rows=dict(move=profile(300,.8),wait1=profile(350,.79),wait2=profile(400,.86),learned=profile(350,.84))
    result=matched(rows)
    assert result["a"]=="move" and result["b"]=="wait2"
    assert result["absolute_speed_gap"]==0 and result["b_fraction"]==.5
    assert np.isclose(result["learned_minus_mixed"],.01)


def test_failure_atom_and_two_oracle_bounds():
    n=4
    shape=(n,4,3,61)
    hits=np.ones(shape,dtype=np.int16)
    hits[:,:,0,1:]=0
    hits[:,:,2,0]=0
    data={key:np.zeros(shape,dtype=np.int16) for key in ("wrong","early","late","stop_extra","old_effects")}
    data.update(success=hits,duration=np.where(hits,9,17),intact=np.ones(shape),
                sent=np.ones((n,4,2),dtype=np.int64))
    when=np.zeros((n,4,3,17))
    when[:,:,:2,8]=1
    when[:,:,2,-1]=1
    future=hits[...,1:]
    choices=pick(np.zeros((n,4,SIZE)),when,future,1,np.zeros(6,dtype=int))
    results=score(data,choices,when,future)
    assert results["methods"]["wait2"]["normal_failed"]==16
    assert results["methods"]["wait2"]["normal_ms_mean"] is None
    assert results["methods"]["wait2"]["penalized_ms"]==850
    assert results["methods"]["learned"]["choices"]==[0,16,0]
    assert results["brier_edit"]==0 and results["normal_mae_ms"]==0
