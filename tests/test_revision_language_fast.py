"""Direction previews must wait for receipt and must never authorize terminal commands."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from openskydive.revision_memory.language_fast import DEFER, grams, rule, threshold
from openskydive.revision_memory.language_fast_run import FastBatch, limit_pending, timing, read_items


@pytest.mark.parametrize(("text","expected"),[
    ("第一次亮的",0),("不是第一张，而是第二张",1),("第二次？",2),
    ("撤回第二张",2),("第一次还是第二次",2),("照旧",0),("先按住，稍后再说",2),
])
def test_rule(text,expected):
    assert rule(text)==expected


def test_direction_threshold():
    assert threshold((.45,0,0,0,.55,0))==0
    assert threshold((.01,.98,.01,0,0,0))==1
    assert threshold((0,.96,0,.04,0,0))==DEFER
    assert threshold((.1,.89,.01,0,0,0))==DEFER
    assert grams("１ 次")==grams("1次")


def test_terminal_shield_exhaustive():
    guard=np.tile(np.arange(5),3)
    sides=np.repeat(np.arange(3),5)
    out=limit_pending(guard,sides)
    assert out.tolist()==[0,1,2,0,0]*2+[0]*5
    assert guard.tolist()==list(range(5))*3


def test_early_answer_or_hint_rejected_before_vision():
    # Test input contracts independently from installed model checkpoints.
    mock=SimpleNamespace(log=[],receipt=4,ready=None)
    with pytest.raises(ValueError):
        FastBatch.step(mock,{"rule":1})
    with pytest.raises(ValueError):
        FastBatch.step(mock,answer="first")
    mock.log=[None]*4
    with pytest.raises(ValueError):
        FastBatch.step(mock)


def test_shared_slot_counts_late_work_once():
    edges=[(t-4)*50_000_000 for t in range(18)]
    batch=[dict(receipt_tick=r,advanced_ns=[(t-r)*50_000_000+200_000 for t in range(16)])
           for r in (4,2)]
    row=dict(episodes=batch,decision_ns=edges,scheduled_arrival_error_ns=200_000)
    assert timing(row)==(0,.2)
    batch[0]["advanced_ns"][4]=batch[1]["advanced_ns"][2]=51_000_000
    assert timing(row)==(1,51.0)


def test_loader_rejects_labels(tmp_path):
    import json
    file=tmp_path/"example.json"
    bad={"context":"拖动","items":[{"id":str(i),"text":"保持","label":"hold"} for i in range(80)]}
    file.write_text(json.dumps(bad),encoding="utf8")
    with pytest.raises(ValueError):
        read_items((file,file))
