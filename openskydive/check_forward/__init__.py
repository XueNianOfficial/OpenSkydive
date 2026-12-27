"""Isolated Relay same-frame comparison. Importing this package starts no work."""

DESIGN = "8da844747c86b5e33d3a4291549b504cb67d159c"
ADDENDUM = "6ada9eac0e61c7acac5e79145f182db64fe5c96f"
FORMAT = "openskydive.check_forward.boundaries.v1"
MS = 1_000_000


def require(condition, detail):
    if not condition:
        raise ValueError(detail)
