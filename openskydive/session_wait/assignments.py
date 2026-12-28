"""Bind the published wait01 schedule to the fixed Relay releases, without any run."""

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import pairwise
from json import loads

from ..check_forward.plan import PINS, ROOT, population, schedule, sessions
from ..check_forward.recount import assignments
from ..check_forward.store import fingerprint, stable
from .accounting import NAMES
from .interval import nonnegative, require
from .streams import PLAN

STUDY = "wait01"
BASE = "ae2f83344f8e2e12d85d82f9698838f5a73766eb"
PROTOCOL_TREE = "9a82d29d293d18bb931b20fd25395ff6824cd59e"
DESIGN = "0f89f56dd98aafee79c65582c5794efa838b0cd32fd7f90c167304800285b5a9"
TASKS = "eceecd4f1381c3037ee3d017dc181bcc25cb0e0a46ea35a0fe7fa9a60b776bf1"
SHARED = (
    "models",
    "reader",
    "mode",
    "latest_only",
    "publication",
    "publication_lifecycle",
    "capture",
    "init_columns",
    "init",
    "lead_ms",
    "duration_ms",
    "slot_ms",
    "slot_close_ms",
    "first_ms",
    "tick_at_slot_zero",
    "validity_margin_ns",
    "first_response_ms_exclusive",
    "layout_columns",
    "layouts",
    "pair_columns",
    "pairs",
    "slot_columns",
    "slots",
    "request_columns",
    "requests",
    "gates",
)


def position(row):
    """Full identity outside the scoring functions, including study and arm."""
    require(
        type(row) is dict
        and row.get("study") == STUDY
        and type(row.get("pair")) is str
        and row.get("arm") in ("C", "F")
        and row["pair"] + row["arm"] in NAMES
        and nonnegative(row.get("request"))
        and row["request"] < 20,
        "unknown study position",
    )
    return STUDY, row["pair"], row["arm"], row["request"]


def paired(row):
    study, pair, _, request = position(row)
    return study, pair, request


def _positions(spec):
    actual = [{"study": STUDY, **asdict(row)} for row in population(spec)]
    other = [{"study": STUDY, **row} for row in assignments(spec)]
    require(
        len(actual) == len(other) == len(set(map(position, actual))) == 480
        and stable(sorted(actual, key=position)) == stable(sorted(other, key=position)),
        "different independent expansions",
    )
    by_pair = {}
    for row in actual:
        shared = {k: v for k, v in row.items() if k not in ("arm", "position")}
        require(
            stable(by_pair.setdefault(paired(row), shared)) == stable(shared),
            "different conditions for a pair",
        )
    require(len(by_pair) == 240, "missing pair")
    return actual


@dataclass(frozen=True, slots=True)
class Design:
    """Keep the two pinned inputs immutable. Expand a fresh spec for every reader."""

    plan: bytes
    commands: bytes

    def __post_init__(self):
        require(
            type(self.plan) is type(self.commands) is bytes
            and sha256(self.plan).hexdigest() == PLAN
            and sha256(self.commands).hexdigest() == PINS["PLAN.json"],
            "changed schedule or commands",
        )
        design, tasks = loads(self.plan), loads(self.commands)
        source = design["input"]
        require(
            fingerprint(design) == DESIGN
            and fingerprint(tasks) == TASKS
            and design["study"] == STUDY
            and design["base"] == BASE
            and design["protocol_tree"] == PROTOCOL_TREE
            and source["models"] == tasks["models"]
            and source["sha256"] == PINS["PLAN.json"]
            and all(
                source[field] is False
                for field in (
                    "reuse_observations",
                    "reuse_receipts",
                    "allow_resume",
                    "allow_replacement",
                    "change_default",
                )
            )
            and set(tasks)
            == {*SHARED, "schema", "study", "status", "base", "motivation"},
            "wrong task or reuse policy",
        )
        items = []
        for index, item in enumerate(sessions(tasks)):
            pair, wave, layout, arm, order = item
            agenda, rows = schedule(tasks, item)
            require(len(agenda) == 41, "different release count")
            items.append([index, pair + arm, wave, layout, order, len(rows)])
        edges = Counter(a[-1] + b[-1] for a, b in pairwise(NAMES))
        require(
            stable(items) == stable(design["sessions"])
            and tuple(row[1] for row in items) == NAMES
            and dict(edges) == design["transitions"],
            "different session order or handoffs",
        )

    def spec(self):
        source = loads(self.commands)
        return {
            "study": STUDY,
            "schema": "openskydive.session_wait.tasks.v1",
            "design": DESIGN,
            "source": TASKS,
            **{k: source[k] for k in SHARED},
        }

    def session(self, index, name):
        require(
            nonnegative(index) and index < len(NAMES) and name == NAMES[index],
            "unassigned session",
        )
        return tuple(sessions(self.spec()))[index]

    def rows(self):
        return _positions(self.spec())


def read_design():
    """Only the public design and command tables. No evidence or authorization."""
    folder = ROOT / "research"
    return Design(
        (folder / "SESSION_WAIT_PLAN.json").read_bytes(),
        (folder / "CHECK_FORWARD_PLAN.json").read_bytes(),
    )
