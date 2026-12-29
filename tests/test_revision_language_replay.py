"""Offline L3 replay tests. No model, GPU, desktop access or downloads."""
import base64
import json
import os
import struct
import zlib

import numpy as np
import pytest

from openskydive.revision_memory.language_replay import (
    Atlas, DEFAULT, TRACE, build, page, png, shortcuts, visual_replay,
)
from openskydive.revision_memory.scenario import HORIZON, LEFT, RIGHT, WAIT, UP, ESC, make_prefix


def test_lossless_rgb_and_deduplication():
    image = np.random.default_rng(520).integers(0, 256, (3, 48, 80), dtype=np.uint8)
    encoded = base64.b64decode(png(image), validate=True)
    assert encoded[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    while pos < len(encoded):
        n = struct.unpack_from(">I", encoded, pos)[0]
        kind = encoded[pos+4:pos+8]
        content = encoded[pos+8:pos+8+n]
        assert zlib.crc32(kind+content) == struct.unpack_from(">I", encoded, pos+8+n)[0]
        if kind == b"IDAT":
            assert zlib.decompress(content) == b"".join(b"\0"+r.tobytes() for r in image.transpose(1, 2, 0))
        pos += 12+n
    atlas = Atlas()
    assert atlas.frame(image) == atlas.frame(image.copy()) == 0
    assert atlas.frame(255-image) == 1
    with pytest.raises(ValueError):
        png(image.astype(np.float32))


@pytest.mark.parametrize("last", (WAIT, UP, ESC))
def test_truth_labels_do_not_change_simulator_pixels_or_landing_time(last):
    prefix = make_prefix(60007, 1, "dev")
    actions = [LEFT, RIGHT]+[WAIT]*(HORIZON-3)+[last]
    ep = dict(receipt_tick=4, swap=True, actions=actions, proposals=[UP]*HORIZON)
    atlas = Atlas()
    observed = []
    for truth in ("first", "second", "cancel", "hold", None):
        final, images = visual_replay(prefix, ep, truth, atlas)
        observed.append(images)
        assert len(images) == HORIZON+prefix.lag
        assert final.held == (last == WAIT)
        assert final.effect_tick == (None if last == WAIT else HORIZON-1+prefix.lag)
    assert all(r == observed[0] for r in observed)


def test_shortcuts_keep_first_eligible_rank_and_never_assign_ambiguous_success():
    def case(rank, kind, ok, slow, truth="first"):
        return dict(rank=rank, style=kind, pred=slow, truth=truth, branches=[
            dict(lanes={name:dict(state=dict(ok=v)) for name, v in zip(("wait", "learned"), pair)})
            for pair in ok])
    items = [
        case(0, "twice", [(True, True)]*4, "second"),
        case(1, "direct", [(True, False)]*4, "first"),
        case(2, "embedded", [(True, True)]*2+[(False, True)]*2, "first"),
        case(3, "ambiguous", [(None, None)]*4, "unsure", None),
        case(4, "ambiguous", [(None, None)]*4, "first", None),
        case(5, "direct", [(False, True)]*4, "first"),
    ]
    assert shortcuts(items) == dict(twice=[0, 0], loss=[1, 0], rescue=[2, 2], unclear=[4, 0])


def test_script_escaping_and_no_external_payload():
    case = {"text": "</script><img src=x onerror='alert(1)'>" + "&中文版"}
    html = page(case)
    assert "</script><img" not in html and "__L3_DATA__" not in html
    chunk = html.split('<script type="application/json" id="payload">')[1].split("</script>")[0]
    assert json.loads(chunk) == case
    assert 'src="http' not in html and 'href="http' not in html
    assert "default-src 'none'" in html


def test_optional_full_checked_trace():
    if os.environ.get("OPENSKYDIVE_VALIDATE_L3") != "1":
        pytest.skip("Set OPENSKYDIVE_VALIDATE_L3=1 to verify the local measured trace")
    assert TRACE.is_file()
    result = build()
    assert result["totals"]["wait"] == [54, 576]
    assert result["totals"]["learned"][0] == 68
    assert len(result["items"]) == 96
    assert sum(len(v["branches"]) for v in result["items"]) == 768
    if DEFAULT.exists():
        assert DEFAULT.read_bytes() == page(result).encode("utf-8")


def test_public_replay_rebuilds_identical_page_without_raw_measurement(monkeypatch):
    import hashlib
    from openskydive.revision_memory import language_replay_public as summary
    from openskydive.revision_memory import language_replay as replay
    raw = summary.PUBLIC.read_bytes()
    assert raw[:4] == b"\x1f\x8b\x08\x00" and raw[4:8] == bytes(4)
    monkeypatch.setattr(replay, "build", lambda *_: pytest.fail("Tried to load the private measurement"))
    result = summary.load_public()
    assert len(result["items"]) == 96 and len(result["images"]) > 0
    assert result["totals"] == {"wait": [54, 576], "learned": [68, 604], "rule": [59, 586]}
    rebuilt = page(result).encode("utf-8")
    # Equivalent DEFLATE streams need not have identical bytes across zlib builds.
    # Check all non-image bytes and the exact ordered, uncompressed PNG scanlines.
    shell = page({**result, "images": []}).encode("utf-8")
    assert hashlib.sha256(shell).hexdigest() == "b9d1d14aad46a3d652d0d61edae2f0e2dce721f9b2235ae3f3a3867e29c0643e"
    rasters = hashlib.sha256()
    assert len(result["images"]) == 1460
    for b64 in result["images"]:
        data = base64.b64decode(b64, validate=True)
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        assert data[12:29] == b"IHDR" + struct.pack(">IIBBBBB", 80, 48, 8, 2, 0, 0, 0)
        assert data[37:41] == b"IDAT" and data[-8:-4] == b"IEND"
        length = struct.unpack_from(">I", data, 33)[0]
        assert length + 57 == len(data)
        assert zlib.crc32(data[37:41+length]) == struct.unpack_from(">I", data, 41+length)[0]
        scanlines = zlib.decompress(data[41:41+length])
        assert len(scanlines) == 48*(1 + 3*80)
        rasters.update(scanlines)
    assert rasters.hexdigest() == "aabba238013212abd5dddf01086793d44db9bd1ec2e0a3905c72f83a2b9b4225"
    if os.environ.get("OPENSKYDIVE_VALIDATE_L3") == "1":
        assert DEFAULT.read_bytes() == rebuilt
    monkeypatch.setattr(summary, "PUBLIC_SHA", "0"*64)
    with pytest.raises(ValueError, match="SHA-256"):
        summary.load_public()
