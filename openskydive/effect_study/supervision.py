"""Bind the public projection to the three original, time-bounded child jobs."""

import re
from datetime import datetime, timedelta
from xml.etree.ElementTree import parse

from ..duplex.device_overlap_audit import typed_equal
from ..overlap.disclosure import fields, fingerprint
from ..overlap.proof import private
from ..paired import ROOT
from ..paired.evidence import digest, require
from . import collect

REVISION = "cd864d2644e002f13ba07ced5308934e8693d61b"
SOURCES = "722835d9d974451cc9ce4ea6be2f2289b210ebf9868f07e8cbcd381eb9c00cb8"
HOST = ROOT / "artifacts/agent2-publication-checks/effect-work"
OPEN = "2026-12-27T03:07:00+00:00"
CUTOFF = "2026-12-27T03:18:35+00:00"
JOBS = ("tests", "preflight", "formal")
REMAINING = (40, 90, 390)
COMMENTS = ("8110436027", "8110436027", "8110498682")
TEST_COUNT = 75
PROJECTION = "bfdbce931d4b8e1f25733f4df8b4a0352939a49d377a0dd3eae4888822486fa5"


def at(value):
    time = datetime.fromisoformat(value)
    require(time.tzinfo is not None and not time.utcoffset(), "expected UTC")
    return time


def originals(pin):
    """Omit the local path to the XML and the test runner's host metadata."""
    jobs = []
    xml = HOST / "tests.xml"
    tests = parse(xml).findall(".//testcase")
    require(
        len(tests) == TEST_COUNT
        and all(
            "test_effect_boundary" in case.attrib["classname"]
            and all(case.find(k) is None for k in ("error", "failure", "skipped"))
            for case in tests
        ),
        "incomplete synthetic tests",
    )
    commands = (
        [
            "-m",
            "pytest",
            "-q",
            "-rs",
            "--junitxml",
            str(xml),
            "tests/test_effect_boundary.py",
        ],
        ["-m", collect.MODULE, "--preflight"],
        ["-m", collect.MODULE, "--collect", pin],
    )
    for stage, args in zip(JOBS, commands, strict=True):
        g = HOST / (stage + "-guard.json")
        log = HOST / (stage + ".log")
        receipt = HOST / (stage + ".json")
        guard = private(g)
        r = private(receipt)
        fields(
            guard,
            (
                "stage",
                "issue",
                "revision",
                "sources",
                "start",
                "cutoff",
                "args",
                "wrapper",
            ),
        )
        fields(r, ("stage", "revision", "start", "end", "status", "sha", "guard"))
        require(
            guard["stage"] == r["stage"] == stage
            and guard["start"] == r["start"]
            and guard["args"] == args
            and guard["wrapper"] == digest(HOST / "slot.py")
            and guard["sources"] == SOURCES
            and guard["cutoff"] == CUTOFF
            and guard["revision"] == r["revision"] == REVISION
            and r["sha"] == digest(log)
            and r["guard"] == digest(g),
            "different original supervision",
        )
        jobs.append({**r, "issue": guard["issue"], "receipt": digest(receipt)})
    expected = "verified exit 0 " + fingerprint(
        private(collect.PRIVATE / "exit.json")["files"]
    )
    require(
        (HOST / "preflight.log").read_text("utf8").strip() == "preflight " + pin
        and (HOST / "formal.log").read_text("utf8").strip() == expected,
        "original process did not confirm completion",
    )
    return {
        "opened": OPEN,
        "cutoff": CUTOFF,
        "jobs": jobs,
        "wrapper": digest(HOST / "slot.py"),
        "tests": len(tests),
        "junit": digest(xml),
    }


def verify(projected, launch, exit_record):
    fields(projected, ("opened", "cutoff", "jobs", "wrapper", "tests", "junit"))
    require(
        fingerprint(projected) == PROJECTION
        and projected["opened"] == OPEN
        and projected["cutoff"] == CUTOFF
        and typed_equal(projected["tests"], TEST_COUNT)
        and all(
            re.fullmatch("[0-9a-f]{64}", projected[k]) for k in ("wrapper", "junit")
        ),
        "unrecognized supervision projection",
    )
    previous = at(OPEN)
    for stage, seconds, job, comment in zip(
        JOBS, REMAINING, projected["jobs"], COMMENTS, strict=True
    ):
        fields(
            job,
            (
                "stage",
                "revision",
                "start",
                "end",
                "status",
                "sha",
                "guard",
                "issue",
                "receipt",
            ),
        )
        start, end = at(job["start"]), at(job["end"])
        require(
            job["stage"] == stage
            and job["issue"] == comment
            and job["revision"] == REVISION
            and typed_equal(job["status"], 0)
            and all(
                re.fullmatch("[0-9a-f]{64}", job[k])
                for k in ("sha", "guard", "receipt")
            )
            and previous <= start < end <= at(CUTOFF)
            and start + timedelta(seconds=seconds) <= at(CUTOFF),
            "failed, overlapping or unbound stage",
        )
        previous = end
    formal = projected["jobs"][-1]
    require(
        at(formal["start"])
        <= at(launch["start"])
        < at(exit_record["end"])
        <= at(formal["end"]),
        "original child outside supervised interval",
    )
