import pytest
import torch

from openskydive.desktop.env import Desktop
from openskydive.desktop.evaluate import Reference
from openskydive.grounding import OUT, ROLES
from openskydive.grounding.language import DispatchInput, alias
from openskydive.grounding.net import Grounder, assign_stations, predict


def test_joint_assignment_when_independent_peaks_collide():
    maps = torch.zeros(4, 80, 100)
    for i, (x, y) in enumerate(((18, 15), (79, 15), (18, 60), (79, 60))):
        maps[i, y, x] = 20
    maps[1, 15, 18] = 21
    result = assign_stations(maps).flatten(1).argmax(1)
    assert result.tolist() == [1518, 1579, 6018, 6079]


def test_inventory_hint_selects_visible_row():
    maps = torch.zeros(len(ROLES), 120, 200)
    plane = maps[ROLES.index("lot")]
    plane[28, 18] = 14
    plane[74, 13] = 12
    assert predict(maps, "lot", 298) == (54, 298, 12.0)


def test_alias_and_retraction():
    assert alias("不去南湾站了，改去北岸站") == ("不去备用站了，改去主站", [0, 3])
    for text in [
        "暂停前往东港站",
        "去东港站还是松林站还是南湾站",
        "改个地方",
        "去主站再去东港站",
    ]:
        assert alias(text) is None


def test_partial_input_never_commits(monkeypatch):
    from types import SimpleNamespace

    from openskydive.grounding import language

    class TestSession:
        def __init__(self, engine):
            pass

        def replace(self, text):
            return SimpleNamespace(
                label=0, depth=8, reused=28, probs=torch.tensor([1.0, 0.0, 0.0])
            )

        def reset(self):
            pass

    monkeypatch.setattr(language, "Session", TestSession)
    events = []
    env = SimpleNamespace(
        signal=events.append, redirect=lambda target: events.append(target) or True
    )
    session = DispatchInput(SimpleNamespace(thresholds={32: 0.95}))
    assert session.submit(env, "去南湾站", final=False) is None
    assert session.submit(env, "暂停", final=True) is None
    assert events == ["pause"]
    assert session.submit(env, "去东港站", final=True) == 1
    assert events == ["pause", "resume", 1]


def test_layout_is_replayable_and_not_policy_controlled():
    pytest.importorskip("playwright.sync_api")
    with Desktop() as env:
        env.reset("reroute", 4217, layout=8016)
        ref = Reference(env)
        order = ref.page.locator(".fact b").first.inner_text()
        dock = ref.page.locator("#dock").bounding_box()
        ref.app("stock")
        env.signal("pause")
        env.signal("resume")
        assert env.redirect(2)
        ref.button("dismiss", "#veil")
        assert ref.brief()[3] == 2
        score = env.score()
        assert (
            env.replay(
                {
                    "task": "reroute",
                    "seed": 4217,
                    "layout": 8016,
                    "actions": env.actions.copy(),
                }
            )
            == score
        )
        with pytest.raises(ValueError):
            env.perform(["redirect", 0])
        with pytest.raises(ValueError):
            env.redirect(4)
        env.reset("reroute", 4217)
        assert ref.page.locator(".fact b").first.inner_text() == order
        assert ref.page.locator("#dock").bounding_box() != dock


@pytest.mark.skipif(not (OUT / "pointer.pt").exists(), reason="train the pointer first")
def test_location_on_held_out_dock():
    import json

    import numpy as np
    from PIL import Image

    path = OUT / "check"
    if not (path / "labels.json").exists():
        pytest.skip("collect validation crops first")
    row = json.loads((path / "labels.json").read_text())[0]
    net = Grounder.load("cpu")
    with Image.open(path / row["name"]) as im:
        rgb = np.array(im)
    rgb = np.pad(
        rgb,
        ((0, -rgb.shape[0] % 4), (0, -rgb.shape[1] % 4), (0, 0)),
        constant_values=245,
    )
    with torch.inference_mode():
        maps = net(torch.from_numpy(rgb)[None])[0]
    for name, boxes in row["targets"].items():
        x, y, w, h = boxes[0]
        px, py, score = predict(maps, name)
        assert x <= px < x + w and y <= py < y + h and score >= 7
