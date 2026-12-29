"""Offline complete-trajectory Ubuntu adapter. No display, network, or model runtime."""

HISTORY = 32
SEED = "desktop/20261228/ubuntu/v2"
FRACTIONS = {"train": 0.70, "dev": 0.15, "test": 0.15}
SCHEMA = "desktop-continuity/2"


def require(condition, reason: str) -> None:
    if not condition:
        raise ValueError(reason)
