"""Shared image geometry, identifiers and local-only artifact helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

WIDTH, HEIGHT = 384, 224
SHAPE = (HEIGHT, WIDTH, 3)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def box_for(width: int, height: int) -> tuple[int, int, int, int]:
    if not (32 <= width <= 16384 and 32 <= height <= 16384 and width * height <= 36_000_000):
        raise ValueError("source image outside configured bounds")
    scale = min(WIDTH / width, HEIGHT / height)
    w, h = round(width * scale), round(height * scale)
    return (WIDTH - w) // 2, (HEIGHT - h) // 2, w, h


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
