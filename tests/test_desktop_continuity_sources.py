"""Synthetic source-selection and geometry cases, independent of any study directory."""

import hashlib
import io
import json
import uuid
import zlib
from collections import Counter
from dataclasses import replace

import pytest
from PIL import Image

from openskydive.desktop_data.actions import Action, instruction_text, task_key
from openskydive.desktop_data.archive import Member
from openskydive.desktop_data.common import digest
from openskydive.desktop_continuity.images import canvas_label, decode, load_frames, placement, rgb_bytes
from openskydive.desktop_continuity.selection import PriorKeys, Step, Task, prefix_keys, select


def synthetic():
    codes = ["pyautogui.write(message='DISCARD')", "pyautogui.click(x=.5, y=.1)",
             "computer.terminate(status='DISCARD')"]
    return {
        "task_id": "synthetic", "instruction": "Open the menu. DISCARD",
        "task_completed": True, "reason": "DISCARD",
        "traj": [
            {"index": i, "image": str(uuid.UUID(int=i+1)) + ".png",
             "value": {"code": code, "observation": "DISCARD", "reflection": "DISCARD",
                       "thought": "DISCARD", "action": "DISCARD", "last_step_correct": False}}
            for i, code in enumerate(codes)
        ],
    }


def selected(row, *, extra=None, old=None):
    frequencies = Counter(x["image"] for x in row["traj"])
    if extra:
        frequencies[extra] += 1
    return select(row, frequencies, old or PriorKeys(set(), set()))


def test_outcome_and_private_payloads_do_not_affect_eligibility():
    row = synthetic()
    task, reason = selected(row)
    assert reason == "selected" and len(task.steps) == 3
    assert task.instruction == "Open the menu."
    assert "DISCARD" not in repr(task)
    row.pop("task_completed")
    row["traj"][0]["value"]["last_step_correct"] = True
    row["traj"][1]["value"]["last_step_redundant"] = True
    assert selected(row)[0] == task


@pytest.mark.parametrize("change", ["gap", "offset", "repeat", "reused_elsewhere", "missing_stop",
                                     "early_stop", "unknown", "invalid_path", "invalid_coordinate"])
def test_entire_source_rejected(change):
    row = synthetic()
    events = row["traj"]
    extra = None
    if change == "gap":
        events[2]["index"] = 3
    if change == "offset":
        for event in events:
            event["index"] += 1
    if change == "repeat":
        events[0]["image"] = events[1]["image"]
    if change == "reused_elsewhere":
        extra = events[1]["image"]
    if change == "missing_stop":
        events[2]["value"]["code"] = "pyautogui.press('a')"
    if change == "early_stop":
        events[0]["value"]["code"] = events[2]["value"]["code"]
    if change == "unknown":
        events[1]["value"]["code"] = "other()"
    if change == "invalid_path":
        events[1]["image"] = "../escape.png"
    if change == "invalid_coordinate":
        events[1]["value"]["code"] = "pyautogui.click(x=2, y=0)"
    assert selected(row, extra=extra)[0] is None


@pytest.mark.parametrize("field", ["source", "original", "visible"])
def test_identity_intersection_blocks_full_source(field):
    row = synthetic()
    keys = PriorKeys(set(), set())
    if field == "source":
        keys.sources.add(digest(row["task_id"]))
    elif field == "original":
        keys.texts.add(digest(task_key(row["instruction"])))
    else:
        keys.texts.add(digest(task_key(instruction_text(row["instruction"]))))
    assert selected(row, old=keys) == (None, "legacy_text_or_id")


def test_prefix_reader_never_requires_a_row_payload(tmp_path):
    fields = {k: digest(k) for k in ("id", "trajectory", "_task", "_original_task")}
    prefix = (json.dumps({**fields, "step": 3}, separators=(",", ":"))[:-1] + ",").encode()
    path = tmp_path / "prefixes"
    path.write_bytes(prefix + b"\xffnot-json\n")
    proof = prefix_keys(path, hashlib.sha256(prefix).hexdigest(), 1)
    assert proof.sources == {fields["trajectory"]}
    assert proof.texts == {fields["_task"], fields["_original_task"]}
    with pytest.raises(ValueError, match="proof changed"):
        prefix_keys(path, "0"*64, 1)


def compressed_image(name="a", size=(64, 32), alpha=None):
    data = io.BytesIO()
    pixel = (13, 37, 201)
    image = Image.new("RGB", size, pixel) if alpha is None else Image.new("RGBA", size, (*pixel, alpha))
    image.save(data, "PNG")
    raw = data.getvalue()
    compressed = zlib.compress(raw, wbits=-15)
    return Member(name, 0, 0, len(compressed), len(raw), zlib.crc32(raw)), compressed


@pytest.mark.parametrize("alpha", [None, 255])
def test_geometry_is_derived_from_verified_png_only(alpha):
    member, compressed = compressed_image(alpha=alpha)
    click = Action("click", (0.0, 1.0))
    frame, size, _ = decode(member, compressed, click)
    assert size == (64, 32)
    assert tuple(frame[112, 192]) == (13, 37, 201)
    assert not frame[:16].any() and not frame[-16:].any()
    assert canvas_label(click, size)["xy"] == [0, 208/224]


def test_invalid_pixels_and_unverifiable_coordinates():
    member, compressed = compressed_image(alpha=127)
    with pytest.raises(ValueError, match="ambiguous_transparency"):
        decode(member, compressed, Action("key"))
    with pytest.raises(ValueError, match="zip_crc"):
        rgb_bytes(replace(member, crc=member.crc ^ 1), compressed)
    with pytest.raises(ValueError, match="coordinate_mask"):
        canvas_label(Action("click"), (64, 32))
    with pytest.raises(ValueError, match="coordinate_roundtrip"):
        canvas_label(Action("click", (-0.1, 0.2)), (64, 32))
    assert placement([(1, (64, 32)), None]) is None
    assert placement([(1, (64, 32)), (2, (64, 33))]) is None


class MockArchive:
    def __init__(self):
        self.files = {}
        self.members = {}
        self.counts = Counter()

    def add(self, name, size=(64, 32), damage=False):
        member, encoded = compressed_image(name, size)
        self.members[name] = replace(member, crc=member.crc ^ int(damage))
        self.files[name] = encoded

    def compressed(self, member):
        return self.files[member.name]


def test_decode_failure_invalidates_earlier_successful_steps(tmp_path):
    archive, tasks = MockArchive(), {}
    for key in ("valid", "absent", "unstable", "bad"):
        first, second = key + "-1", key + "-2"
        tasks[key] = Task(key, key, key, "", (Step(first, Action("key")), Step(second, Action("stop"))))
        archive.add(first)
        if key != "absent":
            archive.add(second, (65, 32) if key == "unstable" else (64, 32), key == "bad")
    accepted, result = load_frames(archive, tasks, tmp_path / "stage.npy", 1)
    assert set(accepted) == {"valid"}
    assert result["rejected_rows"] == {
        "missing_member": 2, "unstable_png_dimensions": 2, "decode_failed": 2,
    }
    assert result["accepted_rows"] == 2
