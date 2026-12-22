from concurrent.futures import ThreadPoolExecutor
import pytest
import torch

from openskydive.routes.features import PHRASES, DIR
from openskydive.routes.model import Memory, Planner
from openskydive.routes.session import Session
from openskydive.routes.evaluate import load_agent, trial
from openskydive.routes.world import cases, graph, distances
from openskydive.scene import TEST_LAYOUTS
import random


def test_holdout_and_order():
    assert set(sum(PHRASES[:6], ())).isdisjoint(sum(PHRASES[6:], ()))
    m = Memory().event(2, 8).event(0, 4).event(1, 7).event(3)
    assert m.goal == 4
    n = m.event(4)
    assert n.goal == 7 and m.goal == 4
    with pytest.raises(ValueError):
        n.receipt(4)
    assert n.receipt(7).goal == 8


def test_causal_receptive_field():
    planner = Planner()
    edges = graph(4, random.Random(100))
    d = torch.tensor(distances(edges, 0))
    h = planner.unroll(torch.tensor([edges]), torch.tensor([0]), 2)[0]
    assert torch.all(h[d > 2] == 0)
    assert (d > 2).any()
    h.sum().backward()
    assert planner.message[0].weight.grad is not None


@pytest.fixture(scope='module')
def scenario():
    if not (DIR/'planner.safetensors').exists() or not (DIR/'inputs.safetensors').exists():
        pytest.skip("Run the routes features and train stages first")
    torch.set_num_threads(1)
    return next(cases(1)), load_agent()


def test_three_way_interleaving(scenario):
    case, agent = scenario
    with ThreadPoolExecutor(max_workers=2) as pool:
        result = trial(case, 1, *agent, 0, pool=pool, trace=True)
    assert result['discarded_states'] == 1 and result['drops'] == 2
    assert result['optimal'] and result['returned']
    assert any(x['event'] == 'reuse' and x['depth'] > 0 for x in result['trace'])


def test_matched_counterfactuals(scenario):
    case, agent = scenario
    a, b = [trial(case, arm, *agent, 0, trace=True) for arm in (0, 1)]
    def path(r):
        return [x['node'] for x in r['trace'] if x['event'] == 'commit']
    assert path(a)[:case.switch] == path(b)[:case.switch]
    assert path(a)[case.switch] != path(b)[case.switch]
    assert path(a)[-1] == path(b)[-1] == case.bindings[2]
    assert a['optimal'] and b['optimal']
    late = trial(case, 1, *agent, 0, 'late_input')
    assert late['returned'] and not late['first_correct'] and not late['optimal']
    assert trial(case, 1, *agent, 0, 'ignore_screen')['reason'] == 'ignored_closure'


def test_old_input_and_old_frame_rejected(scenario):
    case, (model, slots, text) = scenario
    s = Session(model, slots, case.adj, case.start)
    for i in case.order:
        s.instruct(text[0, i], case.bindings[i])
    s.instruct(text[0, 3])
    move = s.propose(TEST_LAYOUTS[0])
    assert s.begin(move)
    assert not s.finish(move, TEST_LAYOUTS[1], case.adj)
    assert s.pos == case.start
    first = s.interrupt()
    second = s.interrupt()
    assert not s.begin(move) and not s.advance() and s.propose(TEST_LAYOUTS[0]) is None
    assert not s.instruct(text[0, 3], token=first)
    assert s.instruct(text[0, 4], token=second)
    assert not s.instruct(text[0, 3], token=second)
    assert s.memory.goal == case.bindings[1]
    assert s.depth > 0
    s.observe_map(case.adj)
    assert s.depth == 0 and s.memory.selected == case.bindings
