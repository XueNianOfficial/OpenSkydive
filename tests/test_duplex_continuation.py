"""Regression tests for continued Stage 15 experiments; no native desktop access."""

import asyncio
import time
from types import SimpleNamespace

import numpy as np
import pytest

from openskydive.duplex import ActionCommand, StepOutcome, ViewPrediction
from openskydive.duplex.evaluate import timeline
from openskydive.duplex.fast_planner import PlanPrediction, parse_canonical_plan
from openskydive.duplex.runtime import DuplexPipeline, Request
from openskydive.duplex.streams import (
    MODES,
    GoalBuffer,
    LanguageStream,
    Observation,
    _normalize_fast_prediction,
    frame_delta_fast,
)
from openskydive.studio.capture import Frame


def test_fast_planner_runtime_adapter_binds_real_dataclass_and_draft_save():
    prompt = "\u6253\u5f00\u4fbf\u7b7e\u5e76\u8f93\u5165\u300cABC\u300d"
    steps = parse_canonical_plan("\u4fbf\u7b7e|\u5199\u5165", {"text": "ABC"})
    pred = PlanPrediction(prompt, steps, "", 0.99, True, False)
    accepted, _, converted, _ = _normalize_fast_prediction(
        pred, [("ABC", False)], 0.9, prompt
    )
    assert accepted
    assert [s.op for s in converted] == ["open", "write_text"]
    assert converted[0].target == "notes"
    assert converted[1].target == "notes_input"
    assert converted[1].text == "ABC" and not converted[1].save
    assert not _normalize_fast_prediction(
        pred, [("ABC", True), ("ABC", False)], 0.9, prompt
    )[0]


def test_sparse_gate_detects_changed_unsampled_control():
    a = np.zeros((20, 20, 3), np.uint8)
    b = a.copy()
    b[1, 1] = 255
    b[2, 2] = 255
    assert not frame_delta_fast(a, a.copy())[0]
    assert frame_delta_fast(a, b)[0]


def test_offloaded_fast_inference_does_not_block_event_loop():
    class Planner:
        threshold = 0.9

        def predict(self, prompt):
            time.sleep(0.04)
            return {
                "accepted": True,
                "confidence": 0.99,
                "steps": [{"op": "open", "target": "notes"}],
            }

    async def check():
        req = Request(1, "notes")
        buf = GoalBuffer(1)
        work = asyncio.create_task(LanguageStream(None, Planner()).produce(req, buf))
        await asyncio.sleep(0.005)
        assert not work.done()
        await work
        assert req.planner_route == "fast_speculative" and buf.items

    asyncio.run(check())


def test_safety_blocked_driver_does_not_verify_or_emit_action_event():
    class Vision:
        pass

    class Eyes:
        vision = Vision()

        def set_llm_active(self, active):
            pass

        def notify_action_dispatched(self):
            pass

        def request_fresh(self):
            pass

        async def get(self, *a):
            raise AssertionError("blocked action must not verify")

    class Driver:
        on_input_sent = None

        async def dispatch(self, cmd, valid, preview):
            return StepOutcome(
                cmd, dispatched=False, safety_blocked=True, error="wrong foreground"
            )

        async def cancel_active(self):
            pass

    async def check():
        pipe = DuplexPipeline(None, Eyes(), Driver(), MODES["no_verify"])
        req = Request(1, "notes")
        pipe._active_version = req.version
        stamp = time.perf_counter()
        rgb = np.zeros((20, 20, 3), np.uint8)
        obs = Observation(
            Frame(1, stamp, stamp, rgb), ViewPrediction({}, {}), stamp, stamp
        )
        with pytest.raises(ValueError, match="safety_blocked"):
            await pipe._dispatch_and_verify_one(
                req, ActionCommand("click", "app_notes", (1, 1)), obs
            )
        assert not req.first_action.is_set()
        assert not pipe.actions[0]["dispatched"] and pipe.actions[0]["safety_blocked"]
        assert pipe.actions[0]["checks"] == []

    asyncio.run(check())


def test_timeline_uses_actual_accepted_native_batches_not_proposals():
    req = SimpleNamespace(
        start=100.0,
        end=100.3,
        version=1,
        text="notes",
        status="complete",
        language=(100.05, 100.25),
        invalidated=0,
    )
    actions = [
        {
            "version": 1,
            "issue": 100.02,
            "sent": 100.08,
            "dispatched": False,
            "first_input_at": None,
            "input_events": [],
            "checks": [],
        },
        {
            "version": 1,
            "issue": 100.09,
            "sent": 100.25,
            "dispatched": True,
            "first_input_at": 100.13,
            "input_events": [
                {"at": 100.13},
                {"at": 100.17},
                {"at": 100.24, "cleanup": True},
                {"at": 100.245, "release_only": True},
            ],
            "checks": [],
        },
    ]
    eyes = SimpleNamespace(spans=[(100.1, 100.2)], cache_hits=0)
    row = timeline(SimpleNamespace(requests=[req], eyes=eyes, actions=actions))
    assert row["first_action_ms"] == 130
    assert row["accepted_input_batches"] == 2
    assert row["overlap_3way_ms"] == 40
    assert row["input_telemetry"] == "accepted_native_batches"


def test_requested_slider_value_is_checked_not_just_generic_verdict():
    class Vision:
        def judge(self, before, after, cmd):
            return "accept", [1.0, 0.0, 0.0, 0.0]

    pipe = DuplexPipeline(None, SimpleNamespace(vision=Vision()), object())
    rgb = np.zeros((20, 20, 3), np.uint8)
    t = time.perf_counter()
    xy = {
        "slider_start": (10.0, 10.0),
        "slider_end": (110.0, 10.0),
        "slider_knob": (70.0, 10.0),
    }
    view = ViewPrediction({k: 0.9 for k in xy}, xy)
    obs = Observation(Frame(1, t, t, rgb), view, t, t)
    correct = ActionCommand(
        "drag", "slider_knob", (10.0, 10.0), end_xy=(70.0, 10.0), meta={"percent": 60}
    )
    wrong = ActionCommand(
        "drag", "slider_knob", (10.0, 10.0), end_xy=(90.0, 10.0), meta={"percent": 80}
    )
    assert pipe._judge_transition(obs, obs, correct)[0] == "accept"
    assert pipe._judge_transition(obs, obs, wrong)[0] == "wait"
