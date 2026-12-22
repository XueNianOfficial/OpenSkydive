import re

import pytest

from openskydive.desktop.build import PAGE
from openskydive.desktop.env import TASKS, Desktop
from openskydive.desktop.evaluate import Reference


@pytest.fixture(scope="module")
def desktop():
    pytest.importorskip("playwright.sync_api")
    with Desktop() as env:
        yield env


def start_send(env, task):
    env.reset(task, 4217)
    ref = Reference(env)
    order, sku, rev, site = ref.brief()
    qty = int(re.search(r"(\d+) 件", ref.page.locator(".letter").inner_text())[1])
    ref.reserve(sku, qty)
    ref.dispatch(site, ref.document(order, rev))
    assert env.score()["pending"]
    return ref


@pytest.mark.parametrize("task", TASKS)
def test_complete_and_replay(desktop, task):
    pixels = desktop.reset(task, 4218)
    assert pixels.shape == (900, 1440, 3) and pixels.dtype.name == "uint8"
    result = Reference(desktop).finish()
    assert result["success"] and not result["errors"]
    assert result["dispatches"] == int(task != "recall")
    assert result["invalidated"] == int(task in ("reroute", "split"))
    assert result["timeout"] == (task == "split")
    trace = {"task": task, "seed": 4218, "actions": desktop.actions.copy()}
    assert desktop.replay(trace) == result


def test_pause_cancels_pending_and_requires_resubmit(desktop):
    ref = start_send(desktop, "transfer")
    desktop.wait(1849)
    desktop.signal("pause")
    desktop.wait(5000)
    desktop.key("Escape")
    desktop.key("Enter")
    score = desktop.score()
    assert score["paused"] and not score["pending"]
    assert score["invalidated"] == 1 and not score["dispatches"]
    desktop.signal("resume")
    desktop.wait(2000)
    assert not desktop.score()["success"]
    ref.button("ask-send")
    ref.button("confirm", "#veil")
    desktop.wait(1850)
    assert desktop.score()["success"]
    assert desktop.replay(
        {"task": "transfer", "seed": 4217, "actions": desktop.actions.copy()}
    )["success"]


def test_reroute_while_browsing_rejects_old_draft(desktop):
    ref = start_send(desktop, "reroute")
    rev = desktop.score()["version"]
    ref.app("files")
    assert ref.page.locator("#dock .front").inner_text() == "资料库"
    assert ref.page.locator('[data-action="attach"]').is_disabled()
    desktop.wait(819)
    assert desktop.score()["pending"]
    desktop.wait(1)
    score = desktop.score()
    assert score["invalidated"] == 1 and score["version"] == rev + 1
    assert not score["pending"] and score["rerouted"]
    ref.button("dismiss", "#veil")
    ref.app("desk")
    ref.button("ask-send")
    ref.button("confirm", "#veil")
    desktop.wait(5000)
    assert desktop.score()["errors"] == 1 and not desktop.score()["dispatches"]
    desktop.signal("reroute")
    assert desktop.score()["version"] == rev + 2


def test_timeout_does_not_reserve(desktop):
    desktop.reset("split", 4217)
    ref = Reference(desktop)
    _, sku, _, _ = ref.brief()
    assert not ref.reserve(sku, 2, retry=False)
    assert desktop.score()["timeout"] and desktop.score()["progress"] == 0
    ref.button("dismiss", "#veil")
    ref.button("reserve")
    desktop.wait(740)
    assert desktop.score()["steps"] == 2
    assert "已预留 2 /" in ref.page.locator('[data-app="stock"] .pad').inner_text()


def test_recall_requires_order_and_code(desktop):
    desktop.reset("recall", 5312)
    ref = Reference(desktop)
    order, _, rev, site = ref.brief()
    ref.app("stock")
    ref.button("ask-release")
    ref.button("confirm", "#veil")
    ref.archive(order + "-" + rev, 1)
    ref.app("desk")
    ref.dispatch(site, "0000", True)
    desktop.wait(3000)
    result = desktop.score()
    assert result["errors"] == 3 and not result["success"] and result["progress"] == 0


def test_windows_and_policy_boundary(desktop):
    desktop.reset()
    ref = Reference(desktop)
    ref.app("stock")
    bar = ref.page.locator('[data-app="stock"] .titlebar')
    box = bar.bounding_box()
    x, y = int(box["x"]) + 130, int(box["y"]) + 15
    desktop.drag([x, y], [x - 100, y])
    assert bar.bounding_box()["x"] == box["x"] - 100
    listing = ref.page.locator('[data-app="stock"] .scroll')
    rect = listing.bounding_box()
    desktop.scroll([int(rect["x"]) + 70, int(rect["y"]) + 90], 450)
    assert listing.evaluate("el=>el.scrollTop") > 0
    ref.field("search", "分仓")
    ref.app("mail")
    ref.app("stock")
    assert ref.page.locator('[data-field="search"]').input_value() == "分仓"
    for action in [
        ["click", [-1, 10]],
        ["key", "Alt+F4"],
        ["signal", "resume"],
        ["wait", -1],
        ["score"],
    ]:
        with pytest.raises(ValueError):
            desktop.perform(action)


def test_human_page(desktop):
    ref = Reference(desktop)
    ref.page.goto(PAGE.as_uri())
    assert ref.page.evaluate("window.sim===undefined")
    ref.button("scenario", "#toolbar")
    ref.page.locator("#seed").fill("8001")
    ref.button("start-split", "#veil")
    assert "跨仓补发" in ref.page.locator("#toolbar").inner_text()
    ref.button("pause", "#toolbar")
    ref.button("pause", "#veil")
    ref.button("reroute", "#toolbar")
    assert "目的地已变更" in ref.page.locator("#veil").inner_text()
    desktop._check()
