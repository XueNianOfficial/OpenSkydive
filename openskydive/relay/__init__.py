"""Stage 14: concurrent instruction, vision and action streams on a virtual desktop."""

from ..atlas import ROOT

OUT = ROOT / "artifacts" / "relay"
WIDTH, HEIGHT = 960, 576
STRIDE = 32
APPS = "ABCDEFGHIJKL"
BUTTONS = APPS + ">"
STATES = ("ready", "busy", "refused", "saved")
# Dense pixel supervision. Zero is background.
CLASSES = 1 + len(BUTTONS) + len(APPS) + len(STATES)
