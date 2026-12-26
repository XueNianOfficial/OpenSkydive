"""Fixed pulse06 design and source provenance, with no GPU or collector side effects."""

import subprocess

from ..online.reader_plan import git_digests
from ..overlap.disclosure import fingerprint
from ..paired import ROOT
from ..paired.evidence import require
from ..paired.publication_audit import PUBLICATION_SCHEMA

NAME = "pulse06"
SCOPE = "isolated_headless_edge_live_qwen_cuda_reader_localization_only"
SUITE = "priority-bounded-reencode"
ARGS = ["-X", "utf8", "-B", "-m", "openskydive.reencode.worker", NAME]
BASE = "517fd9ec3d0fd76e4904f23a62bf88d763032fa9"
BASE_SOURCES = "f09f9fb383de015947730eafe83924b4749138f984d089253bdb4bae9f34dad3"
PROTOCOL = "bf65cd0415858dd28a86d65745a81eaa050821be"
DOCS = {
    "research/PULSE_REENCODE_PROTOCOL.md": "9dcc34f6411e6a30d3bdf4f134783a97b3136d85dabc342304e7903fa379878e",
    "research/PULSE_REENCODE_PROTOCOL.en.md": "b180d4c69f5f92cd887716a35d55046d6e95618d116d5c6b9aa856e0a19a7b70",
}
ORDER = "753f760a10ae244ef681754f879cb6d6a932c6d568433f58a3a39003d425eb15"
ARMS = ("A", "S", "F", "R")
SEEDS = (7650, 7654, 7658)
DURATIONS = (40, 75)
SEQUENCES = ("ASRF", "SFAR", "FRSA", "RAFS")
SLOT = ("2026-12-26T13:40:00+00:00", "2026-12-26T13:55:00+00:00")


def design():
    schedule = []
    trials = []
    for cycle in range(4):
        for i, seed in enumerate(SEEDS):
            for j, ms in enumerate(DURATIONS):
                sequence = SEQUENCES[(cycle + 2 * i + j) % 4]
                for pos, arm in enumerate(sequence):
                    schedule.append([seed, ms, cycle, arm])
                    trials.append(
                        {
                            "run": f"r{len(schedule):02d}-{arm}",
                            "seed": seed,
                            "duration_ms": ms,
                            "pair": cycle,
                            "position": pos,
                            "arm": arm,
                            "mode": "priority",
                            "role": "C",
                            "timer": "wall",
                            "publication_audit": True,
                            "publication_schema": PUBLICATION_SCHEMA,
                        }
                    )
    require(fingerprint(schedule) == ORDER, "unregistered re-encoding order")
    return trials


def warmups():
    first = design()[0]
    return [
        {**first, "run": "warm-" + arm, "arm": arm, "position": i, "pair": -1}
        for i, arm in enumerate(ARMS)
    ]


def jobs():
    return warmups() + design()


def evidence_names():
    return {
        "manifest.json",
        "warmup.json",
        "postflight.json",
        *(r["run"] + ".json" for r in jobs()),
    }


def check_revision(revision, sources):
    """Verify the whole collector tree and the unchanged pre-registration baseline."""
    prefix = "openskydive/reencode/"
    frozen = {k: v for k, v in sources.items() if not k.startswith(prefix)}
    tracked = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", revision, "openskydive"],
        cwd=ROOT,
        text=True,
    ).splitlines()
    require(
        sources.keys() == {k for k in tracked if k.endswith(".py")}
        and git_digests(revision, sources) == sources
        and len(frozen) == 329
        and fingerprint(frozen) == BASE_SOURCES
        and git_digests(BASE, frozen) == frozen
        and git_digests(PROTOCOL, DOCS) == git_digests(revision, DOCS) == DOCS,
        "changed collector, omitted file, baseline or preregistration",
    )
