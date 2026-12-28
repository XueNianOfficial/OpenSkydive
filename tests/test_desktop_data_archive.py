"""Craft an in-memory miniature of the pinned split-archive layout."""

import io
import struct
import zlib
from dataclasses import replace

from PIL import Image
import pytest

from openskydive.desktop_data.archive import (
    CENTRAL, LOCAL, MAX_PNG, ZIP64_EOCD, Member, SplitImageArchive, verified_png, zip64_offset,
)


NAME = b"00000000-0000-0000-0000-000000000001.png"


def png() -> bytes:
    data = io.BytesIO()
    Image.new("RGB", (96, 48), (10, 50, 200)).save(data, "PNG")
    return data.getvalue()


def seal(raw):
    compressed = zlib.compress(raw, wbits=-15)
    member = Member(NAME.decode(), 0, 0, len(compressed), len(raw), zlib.crc32(raw))
    return member, compressed


def fixture(folder, local_name=NAME, central_name=NAME):
    m, compressed = seal(png())
    local = LOCAL.pack(b"PK\x03\x04", 20, 0, 8, 0, 0, m.crc, m.compressed, m.size,
                       len(local_name), 0) + local_name
    (folder / "images.z01").write_bytes(local + compressed[:-6])
    (folder / "images.z02").write_bytes(compressed[-6:])
    central = CENTRAL.pack(b"PK\x01\x02", 798, 20, 0, 8, 0, 0, m.crc, m.compressed, m.size,
                           len(central_name), 0, 0, 0, 0, 0, 0) + central_name
    eocd = ZIP64_EOCD.pack(b"PK\x06\x06", 44, 798, 45, 23, 23, 1, 1, len(central), 0)
    locator = struct.pack("<4sLQL", b"PK\x06\x07", 23, len(central), 24)
    tail = struct.pack("<4s4H2LH", b"PK\x05\x06", 23, 23, 65535, 65535, len(central), 0, 0)
    (folder / "images.zip").write_bytes(central + eocd + locator + tail)
    return m


def test_local_boundary_requires_selected_volume(tmp_path):
    m = fixture(tmp_path)
    with SplitImageArchive(tmp_path, [1]) as archive:
        with pytest.raises(ValueError, match="spans_missing_volume"):
            archive.compressed(m)
    with SplitImageArchive(tmp_path, [1, 2]) as archive:
        assert archive.members[m.name] == m
        assert verified_png(m, archive.compressed(m)) == png()


def test_inconsistent_header_or_unsafe_path(tmp_path):
    m = fixture(tmp_path, local_name=NAME.replace(b"1", b"9"))
    with SplitImageArchive(tmp_path, [1, 2]) as archive:
        with pytest.raises(ValueError, match="local_name_mismatch"):
            archive.compressed(m)
    fixture(tmp_path, central_name=b"../escape.png")
    with SplitImageArchive(tmp_path, [1, 2]) as archive:
        assert archive.members == {}
        assert archive.counts["invalid_name_or_method"] == 1


def test_zip64_offset_only():
    raw = struct.pack("<HHQ", 1, 8, 2**32 + 135)
    assert zip64_offset(0xffffffff, raw) == 2**32 + 135
    with pytest.raises(ValueError, match="ZIP64"):
        zip64_offset(0xffffffff, raw[:-1])


def test_zip_and_inner_png_both_checked():
    member, compressed = seal(png())
    with pytest.raises(ValueError, match="zip_crc"):
        verified_png(replace(member, crc=member.crc ^ 1), compressed)
    with pytest.raises(ValueError, match="zip_crc"):
        verified_png(replace(member, size=member.size - 1), compressed)
    with pytest.raises(ValueError, match="invalid_size"):
        verified_png(replace(member, size=MAX_PNG + 1), compressed)
    with pytest.raises(ValueError, match="zip_crc"):
        verified_png(replace(member, compressed=member.compressed + 1), compressed + b"X")
    damaged = bytearray(png())
    damaged[-1] ^= 1
    with pytest.raises(ValueError, match="png_crc"):
        verified_png(*seal(damaged))
