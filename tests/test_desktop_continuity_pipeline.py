"""End-to-end CPU contract with an isolated synthetic root and miniature split archive."""

import hashlib
import io
import json
import struct
import uuid
import zlib

from PIL import Image
import pytest

from openskydive.desktop_data.actions import Action
from openskydive.desktop_data.archive import CENTRAL, LOCAL, ZIP64_EOCD, Member
from openskydive.desktop_continuity import audit, images, pipeline
from openskydive.desktop_continuity.isolation import LegacyImages
from openskydive.desktop_continuity.selection import Step, Task


def encoded(number):
    color = 3 + number * 6
    buf = io.BytesIO()
    Image.new("RGB", (192, 112), (color, color, color)).save(buf, "PNG")
    raw = buf.getvalue()
    name = str(uuid.UUID(int=number+1)) + ".png"
    block = zlib.compress(raw, wbits=-15)
    return Member(name, 0, number, len(block), len(raw), zlib.crc32(raw)), block


def test_synthetic_thirteenth_part_crosses_to_tail(tmp_path, monkeypatch):
    member, compressed = encoded(0)
    name = member.name.encode()
    fields = (member.crc, member.compressed, member.size, len(name))
    local = LOCAL.pack(b"PK\x03\x04", 20, 0, 8, 0, 0, *fields, 0) + name
    directory = CENTRAL.pack(b"PK\x01\x02", 798, 20, 0, 8, 0, 0, *fields, 0, 0, 12, 0, 0, 0) + name
    end = ZIP64_EOCD.pack(b"PK\x06\x06", 44, 798, 45, 13, 13, 1, 1, len(directory), 7)
    locator = struct.pack("<4sLQL", b"PK\x06\x07", 13, 7 + len(directory), 14)
    footer = struct.pack("<4s4H2LH", b"PK\x05\x06", 13, 13, 65535, 65535, len(directory), 7, 0)
    blobs = [b"synthetic"] * 12 + [local + compressed[:-7], compressed[-7:] + directory + end + locator + footer]
    volumes = []
    for i, blob in enumerate(blobs, 1):
        filename = f"images.z{i:02d}" if i < 14 else "images.zip"
        (tmp_path / filename).write_bytes(blob)
        volumes.append((filename, len(blob), hashlib.sha256(blob).hexdigest()))
    monkeypatch.setattr(images, "VOLUMES", tuple(volumes))
    with images.UbuntuArchive(tmp_path) as source:
        assert source.compressed(source.members[member.name]) == compressed
    (tmp_path / "images.z01").write_bytes(b"Synthetic")
    with pytest.raises(ValueError, match="digest mismatch"):
        images.UbuntuArchive(tmp_path)


class SyntheticArchive:
    def __init__(self, _):
        self.members, self.bytes, self.counts = {}, {}, {}
        for i in range(40):
            member, raw = encoded(i)
            self.members[member.name] = member
            self.bytes[member.name] = raw

    def compressed(self, member):
        return self.bytes[member.name]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None


@pytest.mark.parametrize("all_uncertain", (False, True))
def test_prepare_publish_and_independent_recheck(tmp_path, monkeypatch, all_uncertain):
    previous = LegacyImages()
    if all_uncertain:
        previous.add("a"*64, 0)
    tasks = {}
    for i in range(20):
        key = f"source-{i}"
        images_for_task = [str(uuid.UUID(int=j+1)) + ".png" for j in (2*i, 2*i+1)]
        steps = (Step(images_for_task[0], Action("click", (.25, .6))), Step(images_for_task[1], Action("stop")))
        tasks[key] = Task(key, key+"r", key+"v", "", steps)
    monkeypatch.setattr(pipeline, "cohort", lambda _: (tasks, {"synthetic": True}))
    monkeypatch.setattr(pipeline, "UbuntuArchive", SyntheticArchive)
    monkeypatch.setattr(audit, "UbuntuArchive", SyntheticArchive)
    monkeypatch.setattr(LegacyImages, "read", staticmethod(lambda _: previous))
    pipeline.prepare(tmp_path, 1)
    work = tmp_path / "continuity/v2"
    reports = work / "data-reports"
    assert (reports / "prepared.json").is_file()
    assert not (work / "processed").exists()
    if all_uncertain:
        prepared = json.loads((reports / "prepared.json").read_bytes())
        quarantine = prepared["components"]["quarantine"]["exclusive"]
        assert quarantine["old_dhash_unresolved"]["rows"] == 40
        with pytest.raises(ValueError, match="empty split"):
            pipeline.publish(tmp_path)
        assert not (work / "processed").exists()
        return

    pipeline.publish(tmp_path)
    audit.audit(tmp_path)
    report = json.loads((reports / "audit.json").read_bytes())
    assert report["passed"] and report["split_rows"] == {"train": 28, "dev": 6, "test": 6}
    assert report["checks"]["sampled_png_decodes"] >= 3
    with pytest.raises(ValueError, match="already prepared"):
        pipeline.prepare(tmp_path, 1)
    with pytest.raises(ValueError, match="already exists"):
        pipeline.publish(tmp_path)
    path = work / "processed/agentnet/dev.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="publication changed"):
        audit.audit(tmp_path)
    assert json.loads((reports / "audit.json").read_bytes())["passed"] is False
