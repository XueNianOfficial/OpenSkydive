"""Visual click grounding for the randomized Harbor desktop."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "grounding"
ROLES = (
    "mail",
    "stock",
    "files",
    "desk",
    "search",
    "quantity",
    "reserve",
    "release",
    "read",
    "row",
    "archive",
    "site0",
    "site1",
    "site2",
    "site3",
    "code",
    "primary",
    "folder",
    "lot",
)
