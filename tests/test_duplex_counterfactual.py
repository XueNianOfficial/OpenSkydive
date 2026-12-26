"""Fake-only counterfactual runtime tests. No model weights or OS input."""

import asyncio
from time import perf_counter
from types import SimpleNamespace

import pytest

from openskydive.duplex import ActionCommand, StepOutcome, ViewPrediction
from openskydive.duplex.runtime import DuplexPipeline, Request
from openskydive.duplex.streams import MODES, DuplexEyes, Observation, PlanStep


def view(app, **targets):
    return ViewPrediction(
        {t: 0.95 for t in targets},
        targets,
        foreground_app=app,
        foreground_probs={app: 0.95},
    )


class FakeEyes:
    def __init__(self, views):
        self.vision = SimpleNamespace()
        self.views = iter(views)
        self.calls = []
        self.seq = 0
        self.fresh = 0

    def request_fresh(self):
        self.fresh += 1

    def notify_action_dispatched(self):
        self.request_fresh()

    def set_llm_active(self, _):
        pass

    async def get(self, after, seq=0):
        self.seq = max(seq, self.seq) + 1
        self.calls.append((after, seq))
        current_view = next(self.views)
        t = max(perf_counter(), after)
        return Observation(
            SimpleNamespace(rgb=None, start=t, seq=self.seq, ms=0), current_view, t, t
        )


class FakeDriver:
    def __init__(self, blocked=False):
        self.calls = []
        self.on_input_sent = None
        self.blocked = blocked
        self.cancel_calls = 0

    def cancel_active(self):
        self.cancel_calls += 1

    async def dispatch(self, cmd, valid, preview):
        assert valid(), "must not call the fake driver with an expired epoch"
        self.calls.append(cmd)
        if self.blocked:
            return StepOutcome(
                cmd,
                dispatched=False,
                safety_blocked=True,
                error="fixture refuses input",
            )
        t_move = perf_counter()
        move = {"at": t_move, "type": "mouse_move", "count": 1, "cleanup": False}
        t_down = perf_counter()
        down = {"at": t_down, "type": "mouse_down", "count": 1, "cleanup": False}
        if self.on_input_sent:
            self.on_input_sent(move)
            self.on_input_sent(down)
        return StepOutcome(
            cmd,
            dispatched=True,
            details={
                "input_events": [move, down],
                "first_input_at": t_move,
                "first_effect_input_at": t_down,
                "last_input_at": t_down,
            },
        )


def setup(views, blocked=False):
    eyes = FakeEyes(views)
    driver = FakeDriver(blocked=blocked)
    pipe = DuplexPipeline(None, eyes, driver, mode=MODES["duplex_full"])
    req = Request(version=1, text="the same goal")
    pipe.requests.append(req)
    pipe._active_version = req.version
    return pipe, req, eyes, driver


def test_same_click_goal_uses_observed_parent_window():
    async def scenario():
        goal = PlanStep(op="click_target", target="calc_5")
        # A: widget is visible in its app; no redundant app click.
        direct = view("calc", calc_5=(500, 340))
        p, r, _eyes, d = setup([direct, direct])
        await p._execute_step(r, goal)
        assert [(c.kind, c.target, c.xy) for c in d.calls] == [
            ("click", "calc_5", (500, 340))
        ]
        # B: identical goal, widget absent and different app foreground.
        mail = view("mail", app_calc=(45, 240))
        p, r, _eyes, d = setup([mail, direct, direct])
        await p._execute_step(r, goal)
        assert [(c.kind, c.target, c.xy) for c in d.calls] == [
            ("click", "app_calc", (45, 240)),
            ("click", "calc_5", (500, 340)),
        ]
        assert all(a["checks"][0]["frame_start"] >= a["sent"] for a in p.actions)

    asyncio.run(scenario())


def test_same_navigation_goal_routes_page_flip_from_visible_state():
    async def scenario():
        goal = PlanStep(op="open", target="calc")
        app = view("calc", app_calc=(60, 120))
        p, r, _eyes, d = setup([view("mail", page_flip=(80, 550)), app, app])
        await p._execute_step(r, goal)
        assert [(c.kind, c.target) for c in d.calls] == [
            ("flip_page", "page_flip"),
            ("click", "app_calc"),
        ]

    asyncio.run(scenario())


def test_wrong_foreground_retries_bounded_using_fresh_target_coordinates():
    async def scenario():
        goal = PlanStep(op="open", target="calc")
        # Neural judge not injected. Runtime's observed foreground cross-check
        # rejects wrong focus and resolves coordinates from a newer frame.
        wrong = view("mail", app_calc=(20, 120))
        moved = view("mail", app_calc=(80, 210))
        correct = view("calc", app_calc=(80, 210))
        p, r, _eyes, d = setup([wrong, wrong, moved, correct])
        await p._execute_step(r, goal)
        assert [c.xy for c in d.calls] == [(20, 120), (80, 210)]
        assert [a["checks"][-1]["verdict"] for a in p.actions] == ["retry", "accept"]
        assert all(a["checks"][-1]["frame_start"] >= a["sent"] for a in p.actions)

        p, r, _eyes, d = setup([wrong] * 6)
        with pytest.raises(LookupError, match="retry budget"):
            await p._execute_step(r, goal)
        assert len(d.calls) == 3
        assert all(a["checks"][-1]["verdict"] == "retry" for a in p.actions)

    asyncio.run(scenario())


def test_expired_epoch_never_dispatches_or_proposes():
    async def scenario():
        p, r, eyes, d = setup([view("mail", app_calc=(20, 120))])
        before = await eyes.get(p.boundary)
        # Emulate replacement while an earlier plan is waiting for the writer.
        p._active_version = r.version + 1
        verdict, _, _ = await p._dispatch_and_verify_one(
            r, ActionCommand(kind="click", target="app_calc", xy=(20, 120)), before
        )
        assert verdict == "cancelled"
        assert not d.calls and not p.actions and not r.first_action.is_set()

    asyncio.run(scenario())


def test_safety_block_no_verification_or_first_actual_input():
    async def scenario():
        p, r, eyes, d = setup([view("mail", app_calc=(20, 120))], blocked=True)
        before = await eyes.get(p.boundary)
        with pytest.raises(ValueError, match="safety_blocked"):
            await p._dispatch_and_verify_one(
                r, ActionCommand(kind="click", target="app_calc", xy=(20, 120)), before
            )
        await asyncio.sleep(0)
        assert len(d.calls) == 1 and len(p.actions) == 1  # proposal exists
        a = p.actions[0]
        assert a["dispatched"] is False and a["input_events"] == []
        assert a["first_effect_input_at"] is None and not r.first_action.is_set()
        assert not a["checks"] and len(eyes.calls) == 1  # no effect check

    asyncio.run(scenario())


def test_eyes_get_rejects_both_stale_time_and_stale_sequence():
    async def scenario():
        # The consumer needs the same generation and producer state as a live stream.
        eyes = DuplexEyes(feed=None, vision=None, mode=MODES["duplex_full"])
        eyes._source_start = 9

        def obs(t, seq, source=None, generation=None):
            return SimpleNamespace(
                frame=SimpleNamespace(start=t, seq=seq),
                source_start=t if source is None else source,
                generation=eyes._fresh_generation if generation is None else generation,
            )

        eyes.latest = obs(9, 20)
        task = asyncio.create_task(eyes.get(after=10, seq=8, timeout=0.5))
        await asyncio.sleep(0)
        assert not task.done()
        assert eyes._fresh_generation == 1 and eyes._force_fresh
        eyes.latest = obs(11, 8)
        eyes.signal.set()
        await asyncio.sleep(0)
        assert not task.done()
        # New capture time and sequence are insufficient when the prediction
        # still comes from stale cached pixels or a prior freshness generation.
        eyes.latest = obs(12, 9, source=9)
        eyes.signal.set()
        await asyncio.sleep(0)
        assert not task.done()
        eyes.latest = obs(13, 10, generation=0)
        eyes.signal.set()
        await asyncio.sleep(0)
        assert not task.done()
        wanted = obs(14, 11)
        eyes.latest = wanted
        eyes.signal.set()
        assert await task is wanted

    asyncio.run(scenario())


class FakeFeedbackQwen:
    def __init__(self, forced=None, on_generate=None):
        self.prompts = []
        self.forced = forced
        self.on_generate = on_generate

    def generate_stream_json(self, prompt, max_tokens, emit, cancelled):
        self.prompts.append(prompt)
        if self.on_generate:
            self.on_generate()
        route = (
            self.forced or prompt.split("Allowed outputs: ", 1)[1].split(" / ", 1)[0]
        )
        return route, 1


def test_same_goal_feedback_prompt_and_validated_route_depend_on_state():
    from openskydive.duplex.feedback_replan import (
        VisualFeedback,
        request_navigation_replan,
    )

    qwen = FakeFeedbackQwen()
    common = {
        "epoch": 1,
        "seq": 3,
        "frame_start": 20.0,
        "app": "calc",
        "state": "ready",
    }
    states = [
        VisualFeedback(
            **common,
            foreground="mail",
            foreground_confidence=0.95,
            visible_target=True,
            visible_page_flip=False,
        ),
        VisualFeedback(
            **common,
            foreground="mail",
            foreground_confidence=0.95,
            visible_target=False,
            visible_page_flip=True,
        ),
        VisualFeedback(
            **common,
            foreground="calc",
            foreground_confidence=0.95,
            visible_target=True,
            visible_page_flip=False,
        ),
    ]
    assert [request_navigation_replan(qwen, s, lambda: False)[0] for s in states] == [
        "OPEN",
        "FLIP_OPEN",
        "ALREADY_OPEN",
    ]
    assert (
        len(set(qwen.prompts)) == 3
    )  # actual language input changed with observed state
    assert all("target=calc" in p for p in qwen.prompts)


def test_feedback_refuses_unrelated_output_and_cancellation():
    from threading import Event

    from openskydive.duplex.feedback_replan import (
        VisualFeedback,
        request_navigation_replan,
    )

    feedback = VisualFeedback(1, 2, 3, "calc", "mail", 0.95, "ready", True, False)
    for unsafe in (
        "FLIP_OPEN",
        "OPEN mail",
        "ALREADY_OPEN",
        "OPEN | STOP",
        "click 200 200",
    ):
        qwen = FakeFeedbackQwen(forced=unsafe)
        assert request_navigation_replan(qwen, feedback, lambda: False)[0] == "STOP"
    cancel = Event()
    qwen = FakeFeedbackQwen(forced="OPEN", on_generate=cancel.set)
    assert request_navigation_replan(qwen, feedback, cancel.is_set)[0] == "STOP"
    assert len(qwen.prompts) == 1
    assert request_navigation_replan(qwen, feedback, cancel.is_set)[0] == "STOP"
    assert len(qwen.prompts) == 1  # cancelled before inference, no extra call


async def run_feedback_scenario(views, qwen, step=None):
    driver = FakeDriver()
    eyes = FakeEyes(views(driver) if callable(views) else views)
    p = DuplexPipeline(qwen, eyes, driver, mode=MODES["duplex_full"])

    async def produce(req, buffer):
        req.planner_route = "fixture_initial_plan"
        req.language = (perf_counter(), perf_counter())
        buffer.put(step or PlanStep(op="open", target="calc"))
        buffer.close()

    p.language_stream.produce = produce  # fixed goal; real feedback route still invoked
    req = p.submit("navigate to calculator")
    await p.finish()
    return p, req, eyes, driver


def test_feedback_integration_uses_new_coordinates_and_no_duplicate_initial_action():
    async def scenario():
        # Initial state cannot locate the app; after failure, it becomes visible.
        # It moves again after language feedback. Use the post-feedback coordinate,
        # never the language-snapshot coordinate.
        missing = view("mail")
        before_language = view("mail", app_calc=(25, 125))
        after_language = view("mail", app_calc=(80, 225))
        opened = view("calc", app_calc=(80, 225))

        def scenes(d):
            yield missing
            yield before_language
            while True:
                yield opened if d.calls else after_language

        p, req, _eyes, d = await run_feedback_scenario(scenes, FakeFeedbackQwen())
        assert req.status == "complete", req.error
        assert len(req.feedback) == 1 and req.feedback[0]["route"] == "OPEN"
        assert len(d.calls) == 1 and d.calls[0].xy == (80, 225)
        assert p.actions[0]["seq"] > req.feedback[0]["seq"]

    asyncio.run(scenario())


def test_feedback_integration_one_attempt_and_no_non_navigation_replay():
    async def scenario():
        missing = view("mail")
        visible = view("mail", app_calc=(25, 125))
        qwen = FakeFeedbackQwen()
        # Repair sees visible calc once, then the target disappears again.
        _p, req, _eyes, d = await run_feedback_scenario(
            [missing, visible, missing, missing, missing], qwen
        )
        assert req.status == "failed"
        assert len(req.feedback) == len(qwen.prompts) == 1
        assert not d.calls
        # Missing write target: neither language replay of the write nor motor input.
        qwen = FakeFeedbackQwen()
        _p, req, _eyes, d = await run_feedback_scenario(
            [view("notes")],
            qwen,
            PlanStep(op="write_text", target="notes_input", text="fixture"),
        )
        assert req.status == "failed"
        assert not req.feedback and not qwen.prompts and not d.calls

    asyncio.run(scenario())


def test_feedback_integration_stale_already_open_and_cancellation_fail_closed():
    async def scenario():
        missing = view("mail")
        already = view("calc", app_calc=(20, 120))
        # Qwen saw already-open calc, but it closed before the decision returned.
        _p, req, _eyes, d = await run_feedback_scenario(
            [missing, already, missing], FakeFeedbackQwen()
        )
        assert req.status == "failed"
        assert req.feedback[0]["route"] == "ALREADY_OPEN"
        assert req.feedback[0]["validated"] is False
        assert not d.calls

    asyncio.run(scenario())


def test_preempt_while_verifying_accepted_effect_no_extra_input():
    async def scenario():
        direct = view("calc", calc_5=(500, 340))
        p, r, eyes, d = setup([direct, direct])
        real_get = eyes.get

        async def interrupting_get(after, seq=0):
            obs = await real_get(after, seq)
            if d.calls:  # accepted previous effect, before vision verifies
                r.cancel.set()
                p._active_version = 2
            return obs

        eyes.get = interrupting_get
        result = await p._execute_step(r, PlanStep(op="click_target", target="calc_5"))
        assert result is None
        assert len(d.calls) == len(p.actions) == 1
        assert p.actions[0]["interrupted"]
        assert not p.actions[0]["checks"]
        assert len(p.actions[0]["input_events"]) == 2

    asyncio.run(scenario())


def test_persistent_modal_never_executes_underlying_navigation():
    async def scenario():
        modal = view("mail", modal_dismiss=(400, 300), app_calc=(30, 130))
        modal.state = "modal"
        p, r, _eyes, d = setup([modal] * 4)
        with pytest.raises(LookupError, match="modal"):
            await p._execute_step(r, PlanStep(op="open", target="calc"))
        assert 1 <= len(d.calls) <= 2
        assert all(c.kind == "cancel_modal" for c in d.calls)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "app,target", [("calc", "calc_5"), ("settings", "toggle_sync")]
)
def test_ambiguous_accepted_effect_never_actuates_nonidempotent_control_twice(
    app, target
):
    async def scenario():
        current = view(app, **{target: (400, 300)})
        p, r, eyes, d = setup([current] * 8)

        # Actual fixture driver reports accepted input, while a lagging vision
        # judge cannot yet confirm success. A second toggle or digit would be
        # incorrect if the first one already reached the app.
        def lagging_judge(before, after, target, kind):
            return "retry", [0.0, 1.0, 0.0, 0.0]

        eyes.vision.judge = lagging_judge
        with pytest.raises(LookupError):
            await p._execute_step(r, PlanStep(op="click_target", target=target))
        assert len(d.calls) == 1
        assert p.actions[0]["dispatched"] is True
        assert p.actions[0]["checks"][-1]["verdict"] == "retry"

    asyncio.run(scenario())
