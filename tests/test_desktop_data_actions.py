"""Synthetic examples only. No corpus, desktop or GPU required."""

from collections import Counter
import json

import pytest

from openskydive.desktop_data.actions import UNKNOWN, instruction_text, parse_action
from openskydive.desktop_data.agentnet import candidates
from openskydive.desktop_data.audit import validate_action
from openskydive.desktop_data.common import box_for


@pytest.mark.parametrize(("code", "kind", "xy"), [
    ("pyautogui.click(x=.25, y=.5)", "click", (0.25, 0.5)),
    ("pyautogui.doubleClick(y=1, x=0)", "double_click", (0.0, 1.0)),
    ("pyautogui.rightClick(x=.2, y=.3)", "right_click", (0.2, 0.3)),
    ("pyautogui.moveTo(x=.9,y=.1)", "move", (0.9, 0.1)),
    ("pyautogui.moveTo(x=.1,y=.2)\npyautogui.dragTo(x=.4,y=.5,button='left')", "drag", (0.1, 0.2)),
    ("pyautogui.moveTo(x=.1,y=.2)\npyautogui.hscroll(1)\npyautogui.scroll(-2)", "scroll", (.1, .2)),
    ("pyautogui.write(message='payload')\npyautogui.press('enter')", "type", None),
    ("pyautogui.press('X', presses=2)", "key", None),
    ("pyautogui.hotkey(['shift', 'X'])", "key", None),
    ("computer.terminate(status='payload')", "stop", None),
])
def test_fixed_action_whitelist(code, kind, xy):
    action = parse_action(code)
    assert (action.action, action.xy) == (kind, xy)
    assert "payload" not in repr(action)


@pytest.mark.parametrize("code", [
    None, "", 0, "pyautogui.click(x=1.01,y=.1)", "pyautogui.click(x=-.5,y=.1)",
    "pyautogui.click(x=True,y=.1)", "pyautogui.click(x=1e999,y=.1)",
    "pyautogui.click(x=foo(),y=.1)", "pyautogui.click(x=.1,y=.2); foo()",
    "pyautogui.write(message=unknown())", "pyautogui.write(message=f'{foo()}')",
    "pyautogui.press('X',presses=0)", "unknown.click(x=0,y=.2)",
    "pyautogui.click(x=.2,x=.3,y=.4)", "pyautogui.scroll(-1)",
    "pyautogui.moveTo(x=.2,y=.3)\npyautogui.dragTo(x=2,y=.5,button='left')",
    "pyautogui.press('x')\n" * 1000,
])
def test_partial_and_nonliteral_labels_are_unknown(code):
    assert parse_action(code) == UNKNOWN


def test_first_sentence_and_redaction():
    assert instruction_text("Open settings. Then change options.") == "Open settings."
    assert instruction_text("启动应用。随后执行下一步。") == "启动应用。"
    assert instruction_text("Open https://example.test/a") == "Open [redacted]"
    assert instruction_text("Enter sample@example.test") == "Enter [redacted]"
    assert instruction_text("Open 'arbitrary payload'") == "Open [redacted]"
    assert instruction_text("Open C:\\Users\\private\\file.txt") == "Open [redacted]"
    assert instruction_text("Change password now") == ""
    assert instruction_text("输入账号后继续") == ""
    assert instruction_text("Use pyautogui.click") == ""
    assert instruction_text("Open DESKTOP-ABC123") == "Open [redacted]"
    assert instruction_text("Choose x=0.342") == ""


def test_coordinates_include_letterbox():
    box = box_for(1920, 1080)
    assert box == (0, 4, 384, 216)
    action = parse_action("pyautogui.click(x=1,y=0)").canvas(box)
    assert action["xy"] == [1, 4/224]
    validate_action(action, list(box))
    with pytest.raises(ValueError, match="letterbox"):
        validate_action({**action, "xy": [1, 0]}, list(box))
    assert box_for(1440, 900) == (13, 0, 358, 224)
    assert UNKNOWN.canvas(box) == {"action": "unknown", "xy": [0.0, 0.0], "xy_valid": False}


def test_no_current_or_future_fields_in_history(tmp_path):
    task = {"task_id": "synthetic", "instruction": "Open the editor. More detail.",
            "task_completed": True, "actual_task": "FORBIDDEN",
            "traj": [{"index": i, "image": f"{i}.png", "value": {
                "code": code, "thought": "FORBIDDEN", "reflection": "FORBIDDEN",
                "action": "FORBIDDEN", "observation": "FORBIDDEN",
            }} for i, code in enumerate([
                "pyautogui.write(message='FORBIDDEN')", "foo()", "pyautogui.click(x=.1, y=.2)",
                "computer.terminate(status='FORBIDDEN')",
            ])]}
    meta = {"task_id": "synthetic", "instruction": task["instruction"], "system": "Windows",
            "applications": ["personal device"], "screen_width": 1920, "screen_height": 1080}
    (tmp_path / "meta_data_merged.jsonl").write_text(json.dumps(meta), encoding="utf-8")
    path = tmp_path / "agentnet_win_mac_18k.jsonl"

    def result():
        path.write_text((json.dumps(task) + "\n") * 2, encoding="utf-8")
        counts = Counter()
        selected = candidates(tmp_path, {"1.png": None, "2.png": None}, counts)
        assert counts["repeated_task_records"] == counts["unknown_target"] == 1
        assert set(selected) == {"2.png"}
        return selected["2.png"].row(box_for(1280, 720), 1280, 720)

    first = result()
    assert [h["action"] for h in first["history"]] == ["type", "unknown"]
    assert first["instruction"] == "Open the editor."
    assert "FORBIDDEN" not in json.dumps(first)
    task["traj"][2]["value"]["code"] = "pyautogui.press('FORBIDDEN')"
    task["traj"][3]["value"]["code"] = "pyautogui.click(x=.9,y=.5)"
    second = result()
    assert first["action"] != second["action"]
    assert all(first[k] == second[k] for k in first if k not in {"action", "xy", "xy_valid"})
