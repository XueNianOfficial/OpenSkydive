"""Regression tests for continued Stage 15 experiments; no native desktop access."""
import asyncio
import time
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openskydive.duplex import ActionCommand, StepOutcome, ViewPrediction
from openskydive.duplex.evaluate import timeline
from openskydive.duplex.fast_planner import PlanPrediction, parse_canonical_plan, extract_structured_args
from openskydive.duplex.runtime import DuplexPipeline, Request
from openskydive.duplex.streams import (
    GoalBuffer, LanguageStream, MODES, Observation, _normalize_fast_prediction,
    frame_delta_fast,
)
from openskydive.duplex.train import build_planner_datasets, select_speculation_threshold, align_teacher_grid, _vision_cache_identity
from openskydive.studio.capture import Frame


def test_independent_masked_groups_and_calibration_fail_closed():
    splits = build_planner_datasets()
    groups = {k: {extract_structured_args(r["prompt"])[0].strip() for r in rows}
              for k, rows in splits.items()}
    for k, group in groups.items():
        assert len(group) == len(splits[k])
        assert all(not group.intersection(g) for other, g in groups.items() if other != k)
    assert len(groups["unseen_ood_holdout"]) == 20  # independent base intents, not wrappers
    assert select_speculation_threshold([.9, .8], [True, False], [True, True], [True, True],
                                        min_samples=1, min_coverage=.8) > 1
    assert select_speculation_threshold([.9, .8], [True, True], [True, True], [True, True],
                                        min_samples=1) == .8


def test_fast_planner_runtime_adapter_binds_real_dataclass_and_draft_save():
    prompt = "\u6253\u5f00\u4fbf\u7b7e\u5e76\u8f93\u5165\u300cABC\u300d"
    steps = parse_canonical_plan("\u4fbf\u7b7e|\u5199\u5165", {"text": "ABC"})
    pred = PlanPrediction(prompt, steps, "", .99, True, False)
    accepted, _, converted, _ = _normalize_fast_prediction(pred, [("ABC", False)], .9, prompt)
    assert accepted
    assert [s.op for s in converted] == ["open", "write_text"]
    assert converted[0].target == "notes"
    assert converted[1].target == "notes_input"
    assert converted[1].text == "ABC" and not converted[1].save
    assert not _normalize_fast_prediction(pred, [("ABC", True), ("ABC", False)], .9, prompt)[0]


def test_sparse_gate_detects_changed_unsampled_control():
    a = np.zeros((20, 20, 3), np.uint8)
    b = a.copy()
    b[1, 1] = 255
    b[2, 2] = 255
    assert not frame_delta_fast(a, a.copy())[0]
    assert frame_delta_fast(a, b)[0]


def test_offloaded_fast_inference_does_not_block_event_loop():
    class Planner:
        threshold = .9
        def predict(self, prompt):
            time.sleep(.04)
            return {"accepted": True, "confidence": .99, "steps": [{"op": "open", "target": "notes"}]}
    async def check():
        req = Request(1, "notes")
        buf = GoalBuffer(1)
        work = asyncio.create_task(LanguageStream(None, Planner()).produce(req, buf))
        await asyncio.sleep(.005)
        assert not work.done()
        await work
        assert req.planner_route == "fast_speculative" and buf.items
    asyncio.run(check())


def test_safety_blocked_driver_does_not_verify_or_emit_action_event():
    class Vision:
        pass
    class Eyes:
        vision = Vision()
        def set_llm_active(self, active): pass
        def notify_action_dispatched(self): pass
        def request_fresh(self): pass
        async def get(self, *a): raise AssertionError("blocked action must not verify")
    class Driver:
        on_input_sent = None
        async def dispatch(self, cmd, valid, preview):
            return StepOutcome(cmd, dispatched=False, safety_blocked=True, error="wrong foreground")
        async def cancel_active(self): pass
    async def check():
        pipe = DuplexPipeline(None, Eyes(), Driver(), MODES["no_verify"])
        req = Request(1, "notes")
        pipe._active_version = req.version
        stamp = time.perf_counter()
        rgb = np.zeros((20, 20, 3), np.uint8)
        obs = Observation(Frame(1, stamp, stamp, rgb), ViewPrediction({}, {}), stamp, stamp)
        with pytest.raises(ValueError, match="safety_blocked"):
            await pipe._dispatch_and_verify_one(req, ActionCommand("click", "app_notes", (1, 1)), obs)
        assert not req.first_action.is_set()
        assert not pipe.actions[0]["dispatched"] and pipe.actions[0]["safety_blocked"]
        assert pipe.actions[0]["checks"] == []
    asyncio.run(check())


def test_timeline_uses_actual_accepted_native_batches_not_proposals():
    req = SimpleNamespace(start=100.,end=100.3, version=1,text="notes",status="complete",
                          language=(100.05,100.25),invalidated=0)
    actions = [
        dict(version=1, issue=100.02, sent=100.08, dispatched=False, first_input_at=None,
             input_events=[], checks=[]),
        dict(version=1, issue=100.09, sent=100.25, dispatched=True, first_input_at=100.13,
             input_events=[{"at":100.13},{"at":100.17},{"at":100.24,"cleanup":True},{"at":100.245,"release_only":True}],
             checks=[]),
    ]
    eyes = SimpleNamespace(spans=[(100.1,100.2)],cache_hits=0)
    row = timeline(SimpleNamespace(requests=[req],eyes=eyes,actions=actions))
    assert row["first_action_ms"] == 130
    assert row["accepted_input_batches"] == 2
    assert row["overlap_3way_ms"] == 40
    assert row["input_telemetry"] == "accepted_native_batches"


def test_teacher_alignment_and_content_bound_cache():
    x = torch.zeros(1,2,3,5)
    x[:,0] = 1
    x[0,:,1,1] = torch.tensor([0.,1.])
    # One full 24px grid-cell shift right.
    shifted = align_teacher_grid(x,(24,0))
    assert shifted[0,1,1,2] > .99 and shifted[0,1,1,1] < .01
    a=torch.zeros(2,5,5,3,dtype=torch.uint8)
    b=a.clone()
    b[0,1,1,1]=1
    assert _vision_cache_identity(a) != _vision_cache_identity(b)


def test_requested_slider_value_is_checked_not_just_generic_verdict():
    class Vision:
        def judge(self, before, after, cmd): return "accept", [1.,0.,0.,0.]
    pipe = DuplexPipeline(None, SimpleNamespace(vision=Vision()), object())
    rgb=np.zeros((20,20,3),np.uint8)
    t=time.perf_counter()
    xy={"slider_start":(10.,10.),"slider_end":(110.,10.),"slider_knob":(70.,10.)}
    view=ViewPrediction({k:.9 for k in xy},xy)
    obs=Observation(Frame(1,t,t,rgb),view,t,t)
    correct=ActionCommand("drag","slider_knob",(10.,10.),end_xy=(70.,10.),meta={"percent":60})
    wrong=ActionCommand("drag","slider_knob",(10.,10.),end_xy=(90.,10.),meta={"percent":80})
    assert pipe._judge_transition(obs,obs,correct)[0]=="accept"
    assert pipe._judge_transition(obs,obs,wrong)[0]=="wait"
