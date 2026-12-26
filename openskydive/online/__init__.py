"""Isolated CPU experiments on live, versioned Recall receipts in the Relay page."""

import random

from ..relay import APPS

SEED = 416315
CONDITIONS = (
    "clean",
    "refuse",
    "corrupt",
    "delay",
    "before_issue",
    "before_enter",
    "before_wait",
    "after_wait",
    "at_receipt",
    "candidate",
    "in_comparison",
)
REVISING = frozenset(CONDITIONS[4:])
POLICIES = ("frame", "gru", "transformer", "hybrid", "additive", "delta")


def schedule(index, *, comparison=True):
    """Pairs differ initially only in the identity of the backup bookmark."""
    seed = SEED + index // 2
    rng = random.Random(seed)
    work, first, second, *others = rng.sample(APPS, len(APPS))
    jobs = list(CONDITIONS if comparison else CONDITIONS[:-1])
    rng.shuffle(jobs)
    return {
        "run": f"s{index:03d}",
        "seed": seed,
        "flipped": bool(seed % 2),
        "work": work,
        "backup": (first, second)[index % 2],
        "jobs": [
            {
                "condition": kind,
                "role": rng.randrange(2),
                "foreground": others[i % len(others)],
            }
            for i, kind in enumerate(jobs)
        ],
    }
