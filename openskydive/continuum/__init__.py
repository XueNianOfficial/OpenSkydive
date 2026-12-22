"""Dynamic visual object memory and preemptible desktop sessions."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "continuum"
VARIANTS = ("gru", "transformer", "hybrid")
