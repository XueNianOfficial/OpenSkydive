"""Read the pinned AgentNet split ZIP64 in-place. No extraction or archive paths as files."""

from __future__ import annotations

import re
import struct
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

IMAGE = re.compile(rb"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}\.png")
MAX_PNG = 16 * 1024**2
MAX_DIRECTORY = 96 * 1024**2
ZIP64_EOCD = struct.Struct("<4sQ2H2L4Q")
CENTRAL = struct.Struct("<4s6H3L5H2L")
LOCAL = struct.Struct("<4s5H3L2H")


@dataclass(frozen=True, slots=True)
class Member:
    name: str
    disk: int
    offset: int
    compressed: int
    size: int
    crc: int


def zip64_offset(offset: int, extra: bytes) -> int:
    if offset != 0xFFFFFFFF:
        return offset
    pos = 0
    while pos + 4 <= len(extra):
        tag, size = struct.unpack_from("<HH", extra, pos)
        pos += 4
        if pos + size > len(extra):
            break
        if tag == 1 and size == 8:
            return struct.unpack_from("<Q", extra, pos)[0]
        pos += size
    raise ValueError("missing or ambiguous ZIP64 offset")


def read_directory(path: Path, selected: set[int]) -> tuple[dict[str, Member], Counter, int, int]:
    """Constrain parsing to this release's single-disk directory and offset-only ZIP64 extras."""
    with path.open("rb") as fh:
        fh.seek(-98, 2)
        endpos = fh.tell()
        sig, size, _, _, disk, start, n, count, length, offset = ZIP64_EOCD.unpack(fh.read(56))
        loc, ldisk, loff, disks = struct.unpack("<4sLQL", fh.read(20))
        tail = struct.unpack("<4s4H2LH", fh.read(22))
        if not (
            sig == b"PK\x06\x06" and size == 44 and disk == start == ldisk == disks - 1
            and loc == b"PK\x06\x07" and loff == endpos
            and tail == (b"PK\x05\x06", disk, disk, 65535, 65535, length, offset, 0)
            and 0 < n == count <= 1_000_000 and 0 < length <= MAX_DIRECTORY
            and offset + length == endpos
        ):
            raise ValueError("unsupported multi-volume directory")
        fh.seek(offset)
        data = fh.read(length)
    counts = Counter(total_entries=n)
    result = {}
    pos = 0
    for _ in range(n):
        header = CENTRAL.unpack_from(data, pos)
        pos += CENTRAL.size
        name_size, extra_size, comment_size, volume = header[10:14]
        if header[0] != b"PK\x01\x02" or volume > disk:
            raise ValueError("invalid directory entry")
        name = data[pos:pos + name_size]
        extra = data[pos + name_size:pos + name_size + extra_size]
        pos += name_size + extra_size + comment_size
        if volume not in selected:
            counts["missing_volume"] += 1
            continue
        if not IMAGE.fullmatch(name) or header[3:5] != (0, 8):
            counts["invalid_name_or_method"] += 1
            continue
        crc, compressed, expanded = header[7:10]
        if not (0 < compressed <= MAX_PNG and 0 < expanded <= MAX_PNG):
            counts["size_limit"] += 1
            continue
        key = name.decode("ascii")
        if key in result:
            raise ValueError("duplicate archive name")
        result[key] = Member(key, volume, zip64_offset(header[-1], extra), compressed, expanded, crc)
        counts["indexed"] += 1
    if pos != len(data):
        raise ValueError("directory length mismatch")
    return result, counts, disk, offset


class SplitImageArchive:
    """Read selected 1-based .zNN parts, plus the final .zip. One producer per instance."""

    def __init__(self, folder: Path, volumes: list[int]):
        final = folder / "images.zip"
        if not volumes or any(n < 1 or n > 23 for n in volumes):
            raise ValueError("expected explicit part numbers 1..23")
        self.paths = {n - 1: folder / f"images.z{n:02d}" for n in volumes}
        self.paths[23] = final
        self.members, self.counts, disk, boundary = read_directory(final, set(self.paths))
        if disk != 23:
            raise ValueError("unexpected last disk")
        self.limits = {n: p.stat().st_size for n, p in self.paths.items()}
        self.limits[disk] = boundary
        self.handles: dict[int, BinaryIO] = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for handle in self.handles.values():
            handle.close()

    def _read(self, disk: int, pos: int, count: int) -> bytes:
        if disk not in self.handles:
            self.handles[disk] = self.paths[disk].open("rb")
        stream = self.handles[disk]
        stream.seek(pos)
        raw = stream.read(count)
        if len(raw) != count:
            raise ValueError("truncated_member")
        return raw

    def compressed(self, m: Member) -> bytes:
        remaining = self.limits[m.disk] - m.offset
        if remaining < LOCAL.size:
            raise ValueError("header_boundary")
        head = LOCAL.unpack(self._read(m.disk, m.offset, LOCAL.size))
        if (head[0] != b"PK\x03\x04" or head[2:4] != (0, 8)
                or head[6:9] != (m.crc, m.compressed, m.size)
                or head[9] != len(m.name) or head[10] > 4096):
            raise ValueError("local_header_mismatch")
        start = LOCAL.size + head[9] + head[10]
        if remaining < start:
            raise ValueError("header_boundary")
        name = self._read(m.disk, m.offset + LOCAL.size, head[9])
        if name != m.name.encode("ascii"):
            raise ValueError("local_name_mismatch")
        available = min(m.compressed, remaining - start)
        data = self._read(m.disk, m.offset + start, available)
        if available < m.compressed:
            missing = m.compressed - available
            if self.limits.get(m.disk + 1, 0) < missing:
                raise ValueError("spans_missing_volume")
            data += self._read(m.disk + 1, 0, missing)
        return data


def verified_png(member: Member, compressed: bytes) -> bytes:
    if not 0 < member.size <= MAX_PNG or len(compressed) != member.compressed:
        raise ValueError("invalid_size")
    stream = zlib.decompressobj(-15)
    raw = stream.decompress(compressed, member.size + 1)
    if (len(raw) != member.size or not stream.eof or stream.unused_data
            or stream.unconsumed_tail or zlib.crc32(raw) != member.crc):
        raise ValueError("zip_crc_or_size")
    if raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[8:16] != b"\x00\x00\x00\rIHDR":
        raise ValueError("invalid_png")
    if raw[24:29] != b"\x08\x02\x00\x00\x00":
        raise ValueError("unsupported_png_mode")
    # Only RGB8 PNGs from the release qualify. Drop ancillary data before decoding.
    view = memoryview(raw)
    pos = 8
    chunks = []
    while pos + 12 <= len(raw):
        length, tag = struct.unpack_from(">I4s", raw, pos)
        end = pos + 8 + length
        if end + 4 > len(raw) or len(chunks) > 4096:
            raise ValueError("invalid_png_chunk")
        if zlib.crc32(view[pos+4:end]) != struct.unpack_from(">I", raw, end)[0]:
            raise ValueError("png_crc")
        if tag in (b"IHDR", b"IDAT", b"IEND"):
            if tag == b"IHDR" and pos != 8:
                raise ValueError("second_png_header")
            chunks.append(view[pos:end+4])
        elif tag[:1].isupper():
            raise ValueError("unsupported_png_chunk")
        pos = end + 4
        if tag == b"IEND" and length == 0 and pos == len(raw):
            return b"".join([raw[:8], *chunks])
        if tag == b"IEND":
            break
    raise ValueError("invalid_png_ending")
