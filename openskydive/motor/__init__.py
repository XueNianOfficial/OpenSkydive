"""Pixel-to-primitive desktop control."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "motor"
ACTIONS = (
    "stock",
    "mail",
    "files",
    "stock_search",
    "file_search",
    "lot",
    "quantity",
    "reserve",
    "release",
    "read",
    "row",
    "archive",
    "site",
    "code",
    "primary",
    "folder",
    "key.Enter",
    "key.Control+a",
    "key.Escape",
    "key.Home",
    "key.ArrowDown",
    "type.sku",
    "type.amount",
    "type.document",
    "type.receipt",
    "type.seal",
    "wait.850",
    "wait.1000",
    "stop",
)
