"""Project the minimum host receipt for the visit01 collector, excluding its private paths."""

from datetime import timedelta
from re import fullmatch
from xml.etree.ElementTree import parse

from ..duplex.device_overlap_audit import typed_equal
from ..online.publication_study import raw_digest
from ..overlap.disclosure import fields, fingerprint
from ..overlap.proof import private
from ..paired.evidence import digest, require
from . import collect
from .collect import utc_time

REVISION = "ff5a36ef0586763cb6105b93e883b20f2d1b19a1"
SOURCES = "e3f6797a764b15589e39fde55dbc47183bb6f6fe56b784d0425ef67ae2dda174"
TEST = "3fd756f1ea345c935bbc60f04627d5ded49f9d0faf2ff8acbbb59f4f4e6e910e"
WRAPPER = "7c3887245d7c5782fec36e344a9a812dc73ee0245f0066a19cb81644654315dd"
BOOKING = "0e0bd99bf38bee8950f1b38b056a53f39fbaf38cdb0b5f69e9be4984d4e1d6b5"
RELEASE = "8113158575"
PROPOSAL = "8113180154"
APPROVAL = "8113352639"
CLEARANCE = "8113440541"
OPEN = "2026-12-27T06:08:00+00:00"
STOP = "2026-12-27T06:25:00+00:00"
STAGES = ("tests", "preflight", "formal")
SECONDS = (55, 60, 435)
FIRST = "8113511500"
RESULTS = "8113528875"
FINAL_APPROVAL = "8113556462"
FINAL_BINDING = "f5d4c5d4c7b4bc8bf14a7a517ccdea54df4c2c194232273d57fbc99b1a321d81"
FORMAL = "8113574990"
COUNT = 129


def original(launch, exit_record):
    host = collect.HOST
    xml = host / "tests.xml"
    tests = parse(xml).findall(".//testcase")
    require(
        len(tests) == len({case.attrib["name"] for case in tests}) == COUNT
        and all(
            case.attrib["classname"].rsplit(".", 1)[-1] == "test_visit_identity"
            and all(case.find(k) is None for k in ("failure", "error", "skipped"))
            for case in tests
        )
        and f"{COUNT} passed" in (host / "tests.log").read_text("utf8")
        and digest(host / "slot.py") == WRAPPER
        and digest(host / "booking.py") == BOOKING,
        "incomplete tests or wrong supervisor",
    )
    jobs = []
    commands = [
        ["-m", "pytest", "-q", "-rs", "--junitxml", str(xml), collect.TEST],
        ["-m", collect.MODULE, "--preflight"],
        ["-m", collect.MODULE, "--collect", launch["pin"]],
    ]
    for stage, args in zip(STAGES, commands, strict=True):
        file = host / f"{stage}.json"
        log = host / f"{stage}.log"
        guard = host / f"{stage}-guard.json"
        decision = host / f"{stage}-discussion.json"
        seen = private(decision)
        entry, g = private(file), private(guard)
        fields(
            g,
            (
                "stage",
                "issue",
                "revision",
                "sources",
                "start",
                "cutoff",
                "args",
                "wrapper",
                "discussion",
            ),
        )
        require(
            g["args"] == args
            and entry["guard"] == digest(guard) == raw_digest(g)
            and entry["sha"] == digest(log)
            and entry["start"] == g["start"]
            and entry["stage"] == g["stage"] == stage
            and g["revision"] == REVISION
            and g["sources"] == SOURCES
            and g["cutoff"] == STOP
            and g["wrapper"] == WRAPPER
            and seen["phase"] == "collection"
            and seen["proposal"] == PROPOSAL
            and seen["approval"] == APPROVAL
            and seen["clearance"] == CLEARANCE
            and seen["through"] == g["issue"]
            and ("formal_review" in seen) == (stage == "formal")
            and g["discussion"] == digest(decision) == raw_digest(seen),
            "unbound private guard",
        )
        jobs.append(
            {
                "issue": g["issue"],
                "receipt": digest(file),
                "discussion": digest(decision),
                "proposed_at": seen["proposed_at"],
                "approved_at": seen["approved_at"],
                "cleared_at": seen["cleared_at"],
                "confirmed_at": seen["confirmed_at"],
                "reviewed_at": seen["reviewed_at"],
                **entry,
            }
        )
    review = seen["formal_review"]
    binding = private(host / "formal-review.json")
    require(
        digest(host / "formal-review.json") == FINAL_BINDING == review["binding"]
        and binding["report"] == review["report"] == RESULTS
        and binding["approval"] == review["approval"] == FINAL_APPROVAL
        and digest(host / "formal-results.md") == binding["report_digest"]
        and digest(host / "formal-approval.md") == binding["approval_digest"],
        "changed post-preflight authorization",
    )
    require(
        jobs[0]["junit"] == digest(xml)
        and (host / "preflight.log").read_text("utf8").strip()
        == "preflight " + launch["pin"]
        and (host / "formal.log").read_text("utf8").strip()
        == "verified exit 0 " + fingerprint(exit_record["files"]),
        "changed test, preflight or formal log",
    )
    return {
        "start": OPEN,
        "cutoff": STOP,
        "wrapper": WRAPPER,
        "booking": BOOKING,
        "release": RELEASE,
        "proposal": PROPOSAL,
        "approval": APPROVAL,
        "clearance": CLEARANCE,
        "formal_review": review,
        "jobs": jobs,
        "tests": COUNT,
    }


def verify(proof, launch, exit_record):
    fields(
        proof,
        (
            "start",
            "cutoff",
            "wrapper",
            "booking",
            "release",
            "proposal",
            "approval",
            "clearance",
            "formal_review",
            "jobs",
            "tests",
        ),
    )
    ids = (RELEASE, PROPOSAL, APPROVAL, FIRST, RESULTS, FINAL_APPROVAL, FORMAL)
    require(
        proof["start"] == OPEN
        and proof["cutoff"] == STOP
        and proof["wrapper"] == WRAPPER
        and proof["booking"] == BOOKING
        and proof["release"] == RELEASE
        and proof["proposal"] == PROPOSAL
        and proof["approval"] == APPROVAL
        and proof["clearance"] == CLEARANCE
        and fullmatch("[1-9][0-9]{9,11}", CLEARANCE)
        and (CLEARANCE == APPROVAL or CLEARANCE not in ids)
        and typed_equal(proof["tests"], COUNT)
        and type(proof["jobs"]) is list
        and len(proof["jobs"]) == 3
        and fullmatch("[a-f0-9]{64}", WRAPPER)
        and fullmatch("[a-f0-9]{64}", BOOKING)
        and all(fullmatch("[1-9][0-9]{9,11}", number) for number in ids)
        and len(set(ids)) == len(ids),
        "wrong outer workload",
    )
    prior = utc_time(OPEN)
    require(prior < utc_time(STOP) <= prior + timedelta(minutes=20), "bad time window")
    for i, (job, stage, seconds) in enumerate(
        zip(proof["jobs"], STAGES, SECONDS, strict=True)
    ):
        extra = (
            "issue",
            "receipt",
            "discussion",
            "proposed_at",
            "approved_at",
            "cleared_at",
            "confirmed_at",
            "reviewed_at",
        )
        keys = ("stage", "revision", "start", "end", "status", "sha", "guard")
        fields(job, (*keys, *extra, *(["junit"] if i == 0 else [])))
        begin, finish = utc_time(job["start"]), utc_time(job["end"])
        record = {k: v for k, v in job.items() if k not in extra}
        confirmed = utc_time(job["confirmed_at"])
        reviewed = utc_time(job["reviewed_at"])
        require(
            job["stage"] == stage
            and job["revision"] == REVISION
            and job["issue"] == (FIRST if i < 2 else FORMAL)
            and typed_equal(job["status"], 0)
            and job["receipt"] == raw_digest(record)
            and all(
                fullmatch("[0-9a-f]{64}", job[k])
                for k in ("guard", "sha", "receipt", "discussion")
            )
            and (i != 0 or fullmatch("[0-9a-f]{64}", job["junit"]))
            and utc_time(job["proposed_at"])
            < utc_time(job["approved_at"])
            < confirmed
            <= reviewed
            and confirmed >= utc_time(OPEN)
            and utc_time(job["proposed_at"]) < utc_time(job["cleared_at"]) < confirmed
            and (CLEARANCE != APPROVAL or job["approved_at"] == job["cleared_at"])
            and all(
                job[name] == proof["jobs"][0][name]
                for name in ("proposed_at", "approved_at", "cleared_at")
            )
            and (i != 1 or job["confirmed_at"] == proof["jobs"][0]["confirmed_at"])
            and (i != 2 or confirmed > prior)
            and prior
            <= reviewed
            <= begin
            < finish
            <= begin + timedelta(seconds=seconds)
            <= utc_time(STOP),
            "wrong job order, time or receipt",
        )
        prior = finish
    formal = proof["jobs"][-1]
    review = proof["formal_review"]
    fields(review, ("report", "reported_at", "approval", "approved_at", "binding"))
    require(
        review["report"] == RESULTS
        and review["approval"] == FINAL_APPROVAL
        and review["binding"] == FINAL_BINDING
        and fullmatch("[a-f0-9]{64}", FINAL_BINDING)
        and utc_time(proof["jobs"][1]["end"])
        < utc_time(review["reported_at"])
        < utc_time(review["approved_at"])
        < utc_time(formal["confirmed_at"]),
        "invalid post-preflight results or formal approval",
    )
    started = utc_time(launch["start"])
    require(
        launch["guard"] == formal["guard"]
        and launch["cutoff"] == STOP
        and started + timedelta(seconds=collect.REMAINING) <= utc_time(STOP)
        and utc_time(formal["start"])
        <= started
        < utc_time(exit_record["end"])
        <= utc_time(formal["end"]),
        "child outside its reservation",
    )
