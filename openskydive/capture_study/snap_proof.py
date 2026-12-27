"""Verify the pre-reservation screens, last load check and private Job receipt."""

from datetime import UTC, datetime

from ..duplex.device_overlap_audit import typed_equal
from ..overlap.disclosure import fields, fingerprint, strict_json
from ..overlap.proof import private
from ..paired import ROOT
from ..paired.evidence import digest, require
from ..transient.consumption_archive import numbers, stamp
from . import screen

LOGS = ROOT / "artifacts/agent2-publication-checks"
OPEN = "2026-12-27T02:04:00+00:00"
CUTOFF = "2026-12-27T02:11:00+00:00"
RESERVED = "2026-12-27T01:51:46+00:00"
COMMENT = "8109098310"
OUTER = "3851b1f407fc1093b82b13a4d609c3bd276391b6798020ea686ec30aadfbe8a8"
PROJECTION = "fdf7d3849a82cb0f03aaee04628d9abea38e917bdad9d50489e5cc80fbb6b162"
SCREENS = {
    "20261226-154026": "255a786b2ce9c89be0500289fb82bd7cb48782097c6e4c94682809cd65c3842d",
    "20261226-161702": "c47ceb5d71b5423e489b7c7a075f8522539cce77c5f0c96db67703e5ac6d2634",
    "20261226-164741": "2e2bbe6ab219bbd31b84c90d2095738b0df8fa0fb66d4c5812ca2ed517a48971",
    "20261227-012756": "6bddc7ded4eac964dcb3c1986e7d0f6fbe296e08d77ffc46ad4495684e602d60",
}
INTERRUPTED = "20261226-164741"
PRIVATE_PINS = {
    "snap04_outer.py": "bd96227368fd981bc66580161f812f5b7e712d45ce99655d0e603165eee570d6",
    "quiet_board.py": "7868b0862fdaae606af49b64be8387dd70d2734d60e13fc16ccfdf1fe008208e",
    "pulse06_outer.py": "58f004eb5c2bd2e59522214940211cfcfa5e3ab0f88e3b43e172426605de1d09",
    "snap04-precheck.log": "1b720c5a1e113923bbf5ffbfcdfff07ac31331321d027dc21051ca531a110c96",
    "snap04-reservation.json": "4846ef7a01b931417859799f9096886cad254f16c904e9aa500df38cea8853ac",
}


def originals():
    data = {}
    for name, pin in SCREENS.items():
        path = LOGS / f"passive-{name}.jsonl"
        require(
            digest(path) == pin
            and datetime.fromtimestamp(path.stat().st_mtime, UTC) <= stamp(RESERVED),
            "screen missing or after reservation",
        )
        data[name] = screen.project(
            [strict_json(s) for s in path.read_bytes().splitlines()]
        )
    slot = LOGS / "snap04-reservation.json"
    outer = LOGS / "snap04-outer.json"
    require(
        all(digest(LOGS / k) == v for k, v in PRIVATE_PINS.items())
        and digest(outer) == OUTER,
        "unrecognized launch or watchdog",
    )
    receipt = private(outer)
    passed = next(reversed(SCREENS))
    require(
        digest(slot) == receipt["slot_sha"]
        and private(slot)
        == {
            "opens": OPEN,
            "cutoff": CUTOFF,
            "reserved": RESERVED,
            "issue": "https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-"
            + COMMENT,
            "screen": f"passive-{passed}.jsonl",
            "sha256": SCREENS[passed],
        },
        "unrecognized slot",
    )
    guards = [
        p
        for p in LOGS.glob("snap04-before-*.json")
        if digest(p) == receipt["before_sha"]
    ]
    require(len(guards) == 1, "expected exactly one matching guard")
    guard = private(guards[0])
    fields(guard, ("time", "pass", "values", "screen"))
    busy, free, temp = guard["values"]
    require(
        guard["pass"] is True
        and numbers((busy, free, temp))
        and busy <= 15
        and free >= 24576
        and temp < 80
        and typed_equal(guard["screen"], receipt["screen"])
        and receipt["outer_status"] == 0
        and receipt["stop"] == CUTOFF,
        "invalid launch guard",
    )
    return {
        "screens": data,
        "screen": receipt["screen"],
        "checked": guard["time"],
        "start": receipt["start"],
        "end": receipt["end"],
        "outer_sha256": OUTER,
        "guard_sha256": receipt["before_sha"],
        "slot_sha256": receipt["slot_sha"],
    }


def verify(data, proof):
    fields(
        data,
        (
            "screens",
            "screen",
            "checked",
            "start",
            "end",
            "outer_sha256",
            "guard_sha256",
            "slot_sha256",
        ),
    )
    require(
        list(data["screens"]) == list(SCREENS)
        and stamp(RESERVED)
        < stamp(OPEN)
        <= stamp(data["checked"])
        <= stamp(data["start"])
        <= stamp(proof["start"])
        < stamp(proof["end"])
        <= stamp(data["end"])
        < stamp(CUTOFF)
        and (stamp(CUTOFF) - stamp(data["start"])).total_seconds() > 250
        and (stamp(CUTOFF) - stamp(OPEN)).total_seconds() <= 420
        and data["outer_sha256"] == OUTER,
        "unrecognized supervision or reservation order",
    )
    out = {}
    passed = next(reversed(SCREENS))
    for name, rows in data["screens"].items():
        if name == INTERRUPTED:
            result = screen.summarize(rows)
            require(
                rows[-1][0] < 1800 * screen.SECOND and result["first_eligible"] is None,
                "interrupted screen granted eligibility",
            )
            state = "interrupted"
        else:
            result = screen.completed(rows)
            require(
                (result["first_eligible"] is not None) == (name == passed),
                "wrong reservation screen",
            )
            state = "passed" if name == passed else "timeout"
        out[name] = {"status": state, **result}
    require(
        out[passed]["status"] == "passed"
        and typed_equal(
            data["screen"],
            {
                "sha256": SCREENS[passed],
                "samples": out[passed]["samples"],
                "tail_ns": out[passed]["longest_ns"],
            },
        )
        and fingerprint(data) == PROJECTION,
        "changed screen or outer evidence",
    )
    return out
