"""Cohort and balanced execution order for the offline CPU-only Reader study."""

from hashlib import sha256

from ..online import SEED, reader_study
from ..online.publication_study import fingerprint
from ..paired.evidence import digest, load, require

NAME = "rstripe01"
PROTOCOL = "bfb19867d0899a39e31dac3fe5be1cdffd7a28fc"
DOCS = {
    "research/READER_STRIPES_PROTOCOL.md": "5bf28e94bfe8977d09091c8a8f355cbd8f4ae5eb7a26e3d0f162815b75da042f",
    "research/READER_STRIPES_PROTOCOL.en.md": "f5de60853d4e1d7bcbeae903cf9315137d441afcd2c3a00ccadd0447d15eb112",
}
BASE_SOURCES = "3e5b392b53228586575f73c432aa07dd4eaf913ee2ab2d1d3f413e07101af26a"
KEYS = "b4e53b29b6145aabce5665fa851562805b57139e2b4db3bdfc315f50050eefb9"
ORDER = "c306dc1bedf613717186086af7b1937d702ed90bc2249ff15769373503b6f810"
SCOPE = "offline_frozen_cpu_reader_previously_used_relay_rgb"
ARMS = ("H", "S4", "P2", "P3", "P4", "Z4")
CANDIDATES = ("P2", "P3", "P4")
LATIN = (0, 1, 5, 2, 4, 3)
ROUNDS = 6
WARM = 3


def cohort(batches):
    """One reference per distinct RGB. Retain every candidate and role in the count."""
    result = {}
    for name, rows in batches.items():
        arm, offset = reader_study.DESIGN[name]
        layout = SEED + offset
        for row in rows:
            require(row["schedule"]["seed"] == layout, "layout changed")
            for o in row["readings"]:
                if o["reason"] == "cache":
                    continue
                source = row["captures"][o["seq"] - 1]
                require(source["seq"] == o["seq"] == o["source"], "unmatched RGB")
                key = source["rgb"]
                src = result.setdefault(
                    key,
                    {
                        "layout": layout,
                        "scores": o["scores"],
                        "cells": o["cells"],
                        "count": dict.fromkeys("AHL", 0),
                        "batch": None,
                    },
                )
                require(
                    src["layout"] == layout
                    and src["scores"] == o["scores"]
                    and src["cells"] == o["cells"],
                    "original Reader outputs diverge",
                )
                src["count"][arm] += 1
                if arm == "H":
                    src["batch"] = name
    require(
        len(result) == 328
        and all(min(d["count"].values()) > 0 and d["batch"] for d in result.values())
        and [sum(d["count"][a] for d in result.values()) for a in "AHL"]
        == [2972, 3026, 2831],
        "unexpected source population",
    )
    require(fingerprint(sorted(result)) == KEYS, "different RGB population")
    return dict(sorted(result.items()))


def records(*, models=None, git=False, local=False):
    require(
        digest(reader_study.PROOF) == reader_study.PROOF_DIGEST
        and digest(reader_study.STUDY) == reader_study.STUDY_DIGEST,
        "unexpected Reader schedules",
    )
    proof = load(reader_study.PROOF)
    if local:
        require(
            fingerprint(reader_study.local_proof()) == fingerprint(proof),
            "originals changed",
        )
    batches = reader_study.batches(proof, models, git=git)
    return batches, cohort(batches)


def order(keys):
    """Each RGB occurs in all six orders, covering each directed adjacency once."""
    keys = sorted(keys)
    require(len(keys) == len(set(keys)) >= WARM, "duplicate or missing images")
    for i in range(WARM):
        yield -1, keys[i], [ARMS[(j + i) % 6] for j in LATIN]
    rank = {k: i for i, k in enumerate(keys)}
    for r in range(ROUNDS):
        for key in sorted(
            keys, key=lambda k: sha256(f"{NAME}/{r}/{k}".encode()).digest()
        ):
            yield r, key, [ARMS[(j + rank[key] + r) % 6] for j in LATIN]


def schedule(keys):
    jobs = list(order(keys))
    require(fingerprint(jobs) == ORDER, "unregistered sequence")
    return jobs
