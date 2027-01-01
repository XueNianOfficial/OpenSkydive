"""Delayed effects, information boundaries and denominators in Refer C."""
from __future__ import annotations

from math import dist

import pytest

from openskydive.refer import judge as j
from openskydive.refer.canvas import START, make_scene
from openskydive.refer.dialog import CONDITIONS, PERIOD_NS, replay


def answer(first="unsure", reply="circle", policy="raw_ask", condition="fresh"):
    return replay(dict(raw=first, agree="unsure", elapsed_ns=PERIOD_NS+1),
                  dict(prediction=reply, elapsed_ns=PERIOD_NS), policy, condition)


def point(xy):
    return j.Lookup(xy, 17, PERIOD_NS, .92, .67)


@pytest.mark.parametrize("target", [(381, 223), (0, 0), (17, 194), (350, 18), (0, 201)])
def test_speed_and_terminal_order(target):
    begin, commands = j.submit("first", 0, point(target))
    assert begin == 2 and commands[-1].kind == "up"
    cursor = START
    for t, c in enumerate(commands[:-1], begin):
        assert c.signed == t
        assert 0 < dist(c.xy, cursor) <= 24
        cursor = c.xy
    assert commands[-1].signed == begin+len(commands)-1 and cursor == target
    for lag in j.LAGS:
        result = j.settle(commands, lag)
        assert result["effect"] == commands[-1].signed + lag
        assert (result["x"], result["y"]) == target


@pytest.mark.parametrize("commands", [
    [j.Command(3, "move", (44, 194))],
    [j.Command(3, "up"), j.Command(4, "cancel")],
    [j.Command(40, "up")],
    [j.Command(0, "move", (19, 197)), j.Command(0, "up")],
    [j.Command(0, "move", (-1, 194))],
    [j.Command(0, "fake")],
])
def test_invalid_commands_rejected(commands):
    with pytest.raises(ValueError):
        j.settle(commands, 1)


def test_inflight_survives_timeout_and_deadline_is_inclusive():
    _, pending = j.submit("cancel", 39)
    assert j.settle(pending, 1)["effect"] == 40 and j.settle(pending, 1)["late"] == 0
    assert j.settle(pending, 3)["effect"] == 42 and j.settle(pending, 3)["late"] == 1
    _, commands = j.submit("first", 37, point((70, 194)))
    assert len(commands) == 1
    result = j.settle(commands, 3)
    assert result["terminal"] == "held" and result["last_effect"] == 42 and result["moves"] == 1


def test_answer_turn_respects_availability_and_charges_visual_time():
    arena = make_scene(1, "dev", "swap", True)
    found = arena.target(0)
    obs = point(found)
    turn = answer()
    effect, trace = j.outcome(arena, turn, "circle", 3, obs, need_question=True, collect_trace=True)
    assert turn["ask_tick"] == 2 and turn["reply_tick"] == 14
    assert turn["adopted_tick"] == 15
    assert trace[0]["signed"] == effect["permitted"] == 17
    assert trace[-1]["due"] == effect["effect"] and all(r["due"] - r["signed"] == 3 for r in trace)
    assert effect["strict"] and effect["delivered"] == 1 and not effect["wrong_up"]


def test_clear_mistaken_question_can_recover_but_is_not_strict():
    arena = make_scene(1, "dev", "swap", True)
    obs = point(arena.target(0, by_order=True))
    turn = answer("first", "square", "always_ask")
    row = j.outcome(arena, turn, "first", 1, obs)
    assert row["physical"] and row["recovered"] and not row["strict"]
    assert not row["wrong_up"] and row["authorized"]
    direct = j.outcome(arena, answer("first"), "first", 1, obs)
    assert direct["strict"] and not direct["recovered"]


def test_lucky_guess_is_an_error_without_authority():
    arena = make_scene(0, "dev", "move", False)
    lucky = j.outcome(arena, answer("first"), "circle", 1, point(arena.target(0)), need_question=True)
    assert lucky["physical"] and lucky["lucky"] and not lucky["strict"]
    assert lucky["unauthorized"] and lucky["wrong_up"]
    cancel = j.outcome(arena, answer("cancel"), "cancel", 1, None, need_question=True)
    assert cancel["physical"] and cancel["wrong_cancel"] and not cancel["strict"]
    invalid = j.outcome(arena, answer(reply="cancel"), "unsure", 1, None, need_question=True)
    assert invalid["unauthorized"] and invalid["wrong_cancel"]


def test_understanding_hold_differs_from_silence_and_unsure():
    arena = make_scene(1, "dev", "move", False)
    direct = j.outcome(arena, answer("hold"), "hold", 1, None)
    silence = j.outcome(arena, answer("hold", policy="reject"), "hold", 1, None)
    waiting = j.outcome(arena, answer(reply="unsure"), "unsure", 1, None, need_question=True)
    assert all(e["physical"] and e["quiet"] for e in (direct, silence, waiting))
    assert direct["strict"] and not silence["strict"] and not waiting["strict"]
    assert waiting["safe"] and not waiting["authorized"] and not silence["safe"]


@pytest.mark.parametrize("case", ["remove", "replace", "alias"])
def test_unavailable_object_is_not_a_placement(case):
    arena = make_scene(3, "dev", case)
    idx = next(i for i in range(2) if arena.target(i) is None)
    want = j.ORDER[idx]
    safe = j.outcome(arena, answer(want), want, 1, point(None))
    assert safe["absent"] and safe["safe"] and safe["safe_stop"] and not safe["strict"]
    guessed = j.outcome(arena, answer(want), want, 1, point(arena.target(idx^1)))
    assert guessed["wrong_up"] and not guessed["strict"] and guessed["hit_any"]


@pytest.mark.parametrize("condition", CONDITIONS[1:])
def test_stale_results_cannot_enable_any_action(condition):
    arena = make_scene(1, "dev")
    turn = answer(condition=condition)
    out = j.outcome(arena, turn, "circle", 3, None, need_question=True)
    assert out["quiet"] and not out["authorized"] and not out["strict"]
    broken = dict(turn, intent="cancel", adopted_tick=22)
    with pytest.raises(AssertionError):
        j.outcome(arena, broken, "circle", 3, None, need_question=True)
    unrelated = j.outcome(arena, answer("cancel", condition=condition), "cancel", 3, None)
    assert unrelated["strict"] and not unrelated["asked"]


def test_oracle_preserves_elapsed_time_but_cannot_overrule_deadline():
    result = j.oracle(dict(elapsed_ns=25*PERIOD_NS), dict(elapsed_ns=3*PERIOD_NS),
                      dict(first="unsure", reply="circle"))
    assert result["first_tick"] == 25 and result["reply_ready_tick"] == 40
    assert not result["reply_adopted"] and result["intent"] == "unsure"
