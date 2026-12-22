"""Screen-driven policy for the Harbor desktop."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "pilot"
ACTIONS = (
    "stock",
    "reserve",
    "retry",
    "lookup",
    "read",
    "attach",
    "dispatch",
    "withdraw",
    "confirm",
    "poll",
    "amend",
    "release",
    "archive",
    "receipt",
    "move",
    "cancel_folder",
    "ack_folder",
    "done",
)
