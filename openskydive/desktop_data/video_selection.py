"""Rebuild the v1 selection from three local metadata files. No media or ML dependencies."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

REVISION = "b50aeccec6d24a56ed4f8fbb9f5b2a16846b46a9"
SEED = "20261228.public.desktop.r1"
PER_APP = 48
MAX_METADATA_BYTES = 1024 * 1024  # Every pinned source is smaller than 1 MiB.

# Dictionary insertion order fixes the three consecutive blocks in the v1 file.
METADATA_SHA256 = {
    "vscode": "d462eeda1338c0023c32646e4eae514fd2fc4a227946e6969048ef03df949f91",
    "excel": "bb7187f7c043ce6b22a5c96377c22c783f0c194bcd394256c6fb4d6d8d873d44",
    "blender": "badc10152993b071a5e6d9001e685a14af2af69359851395a4751fa0f18885da",
}
SELECTION_SHA256 = "9b097eb728044d9a7020bd733d2f8e57d0447548955d6f62cb31b5a69e056882"


def select_app(app: str, metadata: bytes) -> list[dict]:
    """Rank single-segment recordings whose category matches their source directory."""
    if app not in METADATA_SHA256:
        raise ValueError("unknown application")
    candidates = []
    seen = set()
    for number, line in enumerate(metadata.splitlines(), 1):
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{app} line {number}: expected an object")
        segments, seconds = row.get("num_segments"), row.get("trimmed_duration")
        if row.get("category") != app or type(segments) is not int or segments != 1:
            continue
        if type(seconds) not in (int, float) or not 75 <= seconds <= 720:
            continue
        name = row.get("file_name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{11}\.mp4", name):
            raise ValueError(f"{app} line {number}: unsafe filename")
        if name in seen:
            raise ValueError(f"{app} line {number}: duplicate candidate")
        seen.add(name)
        path = f"data/{app}/{name}"
        key = hashlib.sha256(f"{SEED}|{path}".encode("utf-8")).hexdigest()
        candidates.append({"key": key, "path": path, "app": app, "duration": seconds})
    if len(candidates) < PER_APP:
        raise ValueError(f"{app}: fewer than {PER_APP} eligible files")
    return sorted(candidates, key=lambda item: item["key"])[:PER_APP]


def rebuild(root: Path) -> bytes:
    items = []
    for app, expected in METADATA_SHA256.items():
        path = root / "sources/computer-use-large/data" / app / "metadata.jsonl"
        with path.open("rb") as stream:
            metadata = stream.read(MAX_METADATA_BYTES + 1)
        if len(metadata) > MAX_METADATA_BYTES or hashlib.sha256(metadata).hexdigest() != expected:
            raise ValueError(f"{app}: metadata SHA-256 mismatch")
        items.extend(select_app(app, metadata))
    manifest = {
        "source": "markov-ai/computer-use-large",
        "revision": REVISION,
        "license": "CC-BY-4.0",
        "seed": SEED,
        "seconds_min": 75,
        "seconds_max": 720,
        "segments": 1,
        "rank": "first48 per app by SHA256(seed + | + relative path)",
        "items": items,
    }
    # Emit the original CRLF bytes on every platform, with no final line terminator.
    return json.dumps(manifest, indent=2, allow_nan=False).replace("\n", "\r\n").encode("utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Private working directory containing sources/")
    parser.add_argument("--output", type=Path, help="Alternative private manifest path")
    parser.add_argument("--check", action="store_true", help="Check an existing manifest without writing")
    args = parser.parse_args(argv)
    output = args.output or args.root / "acceptance/video-selection-v1.json"
    try:
        data = rebuild(args.root)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    except OSError:
        raise SystemExit("Cannot read local metadata") from None
    digest = hashlib.sha256(data).hexdigest()
    if digest != SELECTION_SHA256:
        raise SystemExit(f"Unexpected selection SHA-256: {digest}")
    try:
        if args.check:
            with output.open("rb") as stream:
                if stream.read(len(data) + 1) != data:
                    raise SystemExit("Existing selection differs from the reconstruction")
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("xb") as stream:
                stream.write(data)
    except FileExistsError:
        raise SystemExit("Refusing to overwrite an existing selection. Use --check to verify it.") from None
    except OSError:
        raise SystemExit("Cannot access local selection") from None
    print(f"items={PER_APP * len(METADATA_SHA256)} sha256={digest}")


if __name__ == "__main__":
    main()
