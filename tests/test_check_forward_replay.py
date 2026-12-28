"""Synthetic replay packaging only. No browser, recorded images, hardware or study folders."""

from base64 import b64encode
from copy import deepcopy
from hashlib import sha256
from html.parser import HTMLParser
from json import loads
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest

from openskydive.check_forward import replay
from openskydive.check_forward.store import Store, blob_path, digest, read, sha, write

PIN = "b" * 64
OTHER = "d" * 64
FIELD = {"pixels": False, "synthetic": True}
LOCAL = {"pixels": True, "synthetic": True}


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.scripts = {}
        self.current = None
        self.policies = []

    def handle_starttag(self, tag, attributes):
        fields = dict(attributes)
        assert not fields.keys() & {"src", "href", "srcset", "action"}
        assert not any(k.startswith("on") for k in fields)
        if "id" in fields:
            assert fields["id"] not in self.ids
            self.ids.add(fields["id"])
        if tag == "meta" and fields.get("http-equiv") == "Content-Security-Policy":
            self.policies.append(fields["content"])
        if tag == "script":
            self.current = fields.get("type", "program")
            assert self.current not in self.scripts
            self.scripts[self.current] = ""

    def handle_data(self, data):
        if self.current:
            self.scripts[self.current] += data

    def handle_endtag(self, tag):
        if tag == "script":
            self.current = None


def artificial():
    """Only packaging fields; no assigned rows, model claims or executable study."""
    return {
        "sessions": [{"name": "P01F", "verified": False, "rows": []}],
        "labels": [">", "项目进度00完成", "abc", "a\u2028b", "x\u2029y"],
    }


@pytest.mark.parametrize("options", [FIELD, LOCAL])
def test_separate_program_and_literal_data(options):
    bundle = artificial()
    html = replay.document(bundle, PIN, **options).decode("utf8")
    parser = Page()
    parser.feed(html)
    parser.close()
    assert set(parser.scripts) == {"application/json", "program"}
    assert {
        "pair",
        "filter",
        "language",
        "requests",
        "evidence",
        "clock",
        "comparison",
    } <= parser.ids
    content = parser.scripts["application/json"]
    assert r"\u003e" in content and not any(char in content for char in "<>&")
    assert loads(content) == {"bundle": bundle, "receipt": PIN, **options}
    script = parser.scripts["program"]
    assert script == Path(replay.__file__).with_name("viewer.js").read_text(
        encoding="utf8"
    )
    signature = b64encode(sha256(script.encode("utf8")).digest()).decode("ascii")
    (policy,) = parser.policies
    images = "file:" if options["pixels"] else "'none'"
    assert set(policy.split("; ")) == {
        "default-src 'none'",
        f"img-src {images}",
        "style-src 'unsafe-inline'",
        f"script-src 'sha256-{signature}'",
        "base-uri 'none'",
        "form-action 'none'",
        "object-src 'none'",
    }
    assert not any(
        item in html for item in ("@@HASH@@", "@@PROGRAM@@", "@@DATA@@", "@@IMAGES@@")
    )
    assert not any(
        item in script
        for item in ("innerHTML", "eval(", "window.open(", "fetch(", "XMLHttpRequest")
    )


@pytest.mark.parametrize(
    "invalid",
    [
        {"pid": 5},
        {"hidden": "C:\\fixture"},
        {"text": "</script><script>bad()"},
        {"key": "https://fixture"},
    ],
)
def test_unsafe_record_never_becomes_a_document(invalid):
    with pytest.raises(ValueError):
        replay.document(invalid, PIN, **FIELD)


def test_metadata_mode_never_opens_pixel_streams(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("metadata-only access reached a private asset path")

    for name in ("images", "blob", "unpack", "lossless", "inspect"):
        monkeypatch.setattr(replay, name, unexpected)
    root = tmp_path.resolve()
    folder = root / "timeline"
    data = artificial()
    members = replay.materialize(data, PIN, **FIELD)
    assert list(members) == [replay.ENTRY]
    receipt = replay.store(folder, members, PIN, **FIELD)
    assert receipt == digest(folder / replay.RECEIPT)
    result = replay.verify(folder, data, PIN, receipt, **FIELD)
    assert result == {
        "members": 1,
        "zip": digest(folder / replay.ARCHIVE),
        "receipt": receipt,
        "pixels": False,
    }
    with pytest.raises(FileExistsError):
        replay.store(folder, members, PIN, **FIELD)
    with pytest.raises(ValueError):
        replay.materialize(data, PIN, raw_root=root, **FIELD)
    with pytest.raises(ValueError):
        replay.materialize(data, PIN, **LOCAL)
    with pytest.raises(ValueError):
        replay.document(data, PIN, pixels=0, synthetic=True)
    with pytest.raises(ValueError):
        replay.document(data, OTHER.upper(), **FIELD)
    with pytest.raises(ValueError):
        replay.verify(folder, data, PIN, receipt, pixels=False, synthetic=False)
    with pytest.raises(ValueError):
        replay.verify(folder, data, OTHER, receipt, **FIELD)
    with pytest.raises(ValueError):
        replay.verify(folder, data, PIN, OTHER, **FIELD)


def assets(root):
    rgb = bytes((31, 70, 125)) * (960 * 576)
    gray = b"\x35" * (240 * 144) + b"\xbd" * (240 * 144)
    source = root / "raw-fixture"
    folder = source / "P01C"
    folder.mkdir(parents=True)
    private = Store(folder)
    key = private.keep("rgb", rgb)
    picture = f"images/{key}.png"
    painted = private.keep("png", replay.lossless(picture, rgb))
    receipt = private.keep("gray", gray)
    comparison = f"checks/{receipt}.png"
    packet = artificial()
    # An unaudited arm deliberately points at a non-existent source.
    packet["sessions"][0].update(frames=[{"rgb": OTHER}])
    check = {"receipt": {"gray": receipt}}
    packet["sessions"].append(
        {
            "verified": True,
            "name": "P01C",
            "frames": [{"rgb": key}, {"rgb": key}],
            "draws": [{"png": painted, "rgb": key}],
            "actions": [
                {
                    "checks": [{"receipt": None}, check],
                    "comparison_timeout": deepcopy(check),
                }
            ],
        }
    )
    return packet, source, {picture: rgb, comparison: gray}


def test_lossless_image_and_comparison_order_and_references(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    packet, source, raw = assets(root)
    refs = list(replay.images(packet))
    assert [r[1] for r in refs] == ["gray", "png", "rgb"]
    assert {r[0] for r in refs} == {"P01C"}
    assert {r[-1] for r in refs} == set(raw)
    members = replay.materialize(packet, PIN, raw_root=source, **LOCAL)
    assert set(members) == {replay.ENTRY, *raw}
    for path, expected in raw.items():
        shape, mode, key = replay.shape(path)
        assert (
            sha(expected) == key
            and replay.unpack(members[path], shape, mode) == expected
        )
        if mode == "L":
            assert shape == (240, 288)
            assert expected[0] == 53 and expected[240 * 144] == 189
        else:
            assert shape == (960, 576) and mode == "RGB"
            assert expected[:3] == bytes((31, 70, 125))
    folder = root / "replay"
    receipt = replay.store(folder, members, PIN, **LOCAL)
    monkeypatch.setattr(replay, "blob", lambda *args: pytest.fail("reopened raw files"))
    assert replay.verify(folder, packet, PIN, receipt, **LOCAL)["members"] == 3
    with ZipFile(folder / replay.ARCHIVE) as stream:
        assert stream.namelist() == sorted(members)
        assert all(
            stream.read(name) == data == (folder / name).read_bytes()
            for name, data in members.items()
        )
    # A check drained on timeout still has an actual comparison input.
    packet["sessions"][1]["actions"][0]["checks"] = []
    assert list(replay.images(packet)) == refs


@pytest.mark.parametrize("kind", ["rgb", "png", "gray"])
@pytest.mark.parametrize("change", ["missing", "changed"])
def test_multiple_references_to_the_same_picture_do_not_hide_damaged_sources(
    tmp_path, kind, change
):
    packet, source, _ = assets(tmp_path.resolve())
    name, _, key, _ = next(r for r in replay.images(packet) if r[1] == kind)
    path = blob_path(source / name, kind, key)
    if change == "missing":
        path.unlink()
    else:
        with path.open("ab") as stream:
            stream.write(b"!")
    with pytest.raises(ValueError):
        replay.materialize(packet, PIN, raw_root=source, **LOCAL)


@pytest.mark.parametrize(
    "name",
    [
        "images/../X",
        "../index.html",
        "checks/gray.png",
        "Images/" + PIN + ".png",
        "images/" + PIN.upper() + ".png",
        "images/" + PIN + ".png:note",
        "checks\\" + PIN + ".png",
        "images/" + PIN + ".jpg",
        "images/" + PIN + ".png\n",
        "images/" + PIN + ".png/other",
    ],
)
def test_noncanonical_asset_never_opens_a_destination(tmp_path, name):
    folder = tmp_path.resolve() / "no-output"
    with pytest.raises(ValueError):
        replay.store(folder, {replay.ENTRY: b"fake", name: b"fake"}, PIN, **LOCAL)
    assert not folder.exists()
    with pytest.raises(ValueError):
        replay.shape(name)


def test_unknown_session_or_misidentified_plane(tmp_path):
    packet, source, raw = assets(tmp_path.resolve())
    session = packet["sessions"][1]
    for fields in (
        {"name": "P01F"},
        {"name": "P00C"},
        {"name": "P13F"},
        {"verified": 1},
    ):
        with pytest.raises(ValueError):
            list(
                replay.images(
                    {"sessions": [packet["sessions"][0], {**session, **fields}]}
                )
            )
    session["draws"][0]["rgb"] = OTHER
    with pytest.raises(ValueError):
        replay.materialize(packet, PIN, raw_root=source, **LOCAL)
    for path, data in raw.items():
        with pytest.raises(ValueError):
            replay.lossless(path, data[:-1])
        with pytest.raises(ValueError):
            replay.lossless(path, bytes(len(data)))
        with pytest.raises(ValueError):
            replay.unpack(replay.lossless(path, data), (1, 1), "L")


def reseal(folder, **changes):
    path = folder / replay.RECEIPT
    claim = read(path)
    path.unlink()
    return write(path, {**claim, "zip": digest(folder / replay.ARCHIVE), **changes})


@pytest.mark.parametrize(
    "damage",
    [
        "evidence",
        "fixture",
        "pixels",
        "extra_key",
        "html",
        "file",
        "extra_member",
        "duplicate",
        "comment",
        "entry_comment",
        "header",
        "wrong_program",
        "wrong_content",
        "member_order",
        "zip",
    ],
)
def test_archive_damage_cannot_be_hidden_by_updating_the_zip_digest(tmp_path, damage):
    data = artificial()
    members = replay.materialize(data, PIN, **FIELD)
    folder = tmp_path.resolve() / "test"
    pin = replay.store(folder, members, PIN, **FIELD)
    archive = folder / replay.ARCHIVE
    changes = {}
    if damage == "evidence":
        changes["evidence"] = OTHER
    elif damage == "fixture":
        changes["synthetic"] = False
    elif damage == "pixels":
        changes["pixels"] = True
    elif damage == "extra_key":
        changes["unlisted"] = 1
    elif damage == "html":
        (folder / replay.ENTRY).write_bytes(b"changed")
    elif damage == "file":
        (folder / "other").touch()
    elif damage == "extra_member":
        with ZipFile(archive, "a") as stream:
            stream.writestr("../outside", b"unlisted")
    elif damage == "duplicate":
        with (
            pytest.warns(UserWarning, match="Duplicate name"),
            ZipFile(archive, "a") as stream,
        ):
            stream.writestr(replay.ENTRY, members[replay.ENTRY])
    elif damage == "comment":
        with ZipFile(archive, "a") as stream:
            stream.comment = b"unlisted"
    elif damage in {
        "entry_comment",
        "header",
        "wrong_program",
        "wrong_content",
        "member_order",
    }:
        with ZipFile(archive, "w") as stream:
            info = ZipInfo(replay.ENTRY)
            info.create_system = 0
            info.external_attr = 0o600 << 16
            content = members[replay.ENTRY]
            if damage == "entry_comment":
                info.comment = b"unlisted"
            elif damage == "header":
                info.external_attr = 0o777 << 16
            elif damage == "wrong_program":
                content = content.replace(b"force01", b"force99")
                (folder / replay.ENTRY).write_bytes(content)
                changes["members"] = {replay.ENTRY: sha(content)}
            elif damage == "wrong_content":
                content = b"x" * len(content)
            else:
                stream.writestr("index2.html", content)
            stream.writestr(info, content, compress_type=ZIP_DEFLATED)
    else:
        with archive.open("ab") as stream:
            stream.write(b"extra")
    if damage != "zip":
        pin = reseal(folder, **changes)
    with pytest.raises(ValueError):
        replay.verify(folder, data, PIN, pin, **FIELD)
    assert not (folder.parent / "outside").exists()


def test_changed_local_picture_cannot_be_relabelled_as_the_original(tmp_path):
    root = tmp_path.resolve()
    packet, source, _ = assets(root)
    members = replay.materialize(packet, PIN, raw_root=source, **LOCAL)
    comparison = next(name for name in members if name.startswith("checks/"))
    changed = bytes(240 * 288)
    members[comparison] = replay.lossless(f"checks/{sha(changed)}.png", changed)
    folder = root / "different"
    receipt = replay.store(folder, members, PIN, **LOCAL)
    with pytest.raises(ValueError, match="image differs"):
        replay.verify(folder, packet, PIN, receipt, **LOCAL)
