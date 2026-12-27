"""Build or verify route01 from two pinned public archives, using the standard library."""

import argparse
import gzip
import json
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from . import inputs, join, summary
from .marker import CONDITIONS, require

FORMAT = "openskydive.check_routing.v1"
OUTPUT = inputs.ROOT / "research/online/check-routing.jsonl.gz"
META = {
    "format": FORMAT,
    "upstream": inputs.UPSTREAM,
    "protocol": inputs.PROTOCOL,
    "docs": inputs.DOCS,
    "page_sha256": inputs.PAGE,
    "demand_sha256": inputs.DEMAND,
    "primary_condition": "E/risk",
    "conditions": list(CONDITIONS),
    "clock": "original_session_ns",
}


def analysis():
    rows = []
    for identity, raw, stored in inputs.sessions():
        try:
            rows.append(join.session(identity, raw, stored))
        except Exception as exc:
            raise ValueError(f"failed on {identity}: {exc}") from exc
    return {**META, **summary.report(rows)}, rows


def line(x):
    return (
        json.dumps(
            x, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode("ascii")
        + b"\n"
    )


def strings(data):
    """Reject paths and unstructured text in the projection, including escaped strings."""
    require(b"\\" not in data and data.isascii(), "unexpected escape or byte")
    values = {x.decode("ascii") for x in re.findall(rb'"([^"]*)"', data)}
    status = r"(?:hit|different_call|no_entry|idle|closed|tie|early|read|check)"
    for x in sorted(values):
        require(
            x in CONDITIONS
            or x in inputs.DOCS
            or x == FORMAT
            or re.fullmatch(status + ":" + status, x)
            or (
                re.fullmatch("[a-zA-Z0-9_]{1,64}", x)
                and not re.search(
                    r"(?i)(?:^|_)(pid|tid|uuid|user|path|host|thread|token|password|"
                    r"secret|key|cookie|mask|processor)(?:_|$)",
                    x,
                )
            ),
            "unexpected text in route projection",
        )
    return len(values)


def encode(head, rows):
    plain = b"".join(line(o) for o in (head, *rows))
    count = strings(plain)
    buf = BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, filename="") as dest:
        dest.write(plain)
    return plain, buf.getvalue(), count


def write_new(target, compressed):
    with target.open("xb") as dest:
        dest.write(compressed)
    require(target.read_bytes() == compressed, "changed output")


def verify(target, plain):
    raw = target.read_bytes()
    require(gzip.decompress(raw) == plain, "different route archive")
    return sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="exclusive new analysis file")
    mode.add_argument("--verify", type=Path, help="read-only comparison")
    args = parser.parse_args()
    path = args.output or args.verify or OUTPUT
    require(path.name.endswith(".jsonl.gz"), "expected JSONL gzip")
    require(not args.output or not path.exists(), "archive already exists")
    head, rows = analysis()
    plain, data, n = encode(head, rows)
    require(len(rows) == 48 and plain.count(b"\n") == 49, "missing sessions")
    if args.output:
        write_new(path, data)
    digest = verify(path, plain)
    print("sessions", len(rows), "strings", n)
    print("plain", len(plain), sha256(plain).hexdigest())
    print("archive", path.stat().st_size, digest)
    for arm in ("H", "P4"):
        print(arm, head["primary"][arm])
        print(arm, head["arms"][arm]["all"]["rejections"]["joint"])
    print("consider separate design", head["consider_separate_design"])


if __name__ == "__main__":
    main()
