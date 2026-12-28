"""Bind supplied wait01 process receipts to the receiver clock. Never start a child.

The host independently checks the appointment, manifest, directories and actual
file bytes. These functions check agreement of the resulting observations. A
closed child is not a verified task and says nothing about later missing tasks.
"""

from dataclasses import asdict, dataclass
from datetime import timedelta
from hashlib import sha256
from re import fullmatch

from ..check_forward.chain import drained, utc
from ..check_forward.cost import cpu
from ..check_forward.job import anchor_matches
from ..check_forward.store import fingerprint, stable
from ..check_forward.timeline import ordered
from .accounting import NAMES, Evidence, S, Session, reconcile
from .finalize import WorkerSummary
from .initial import InitialReview, inspect_initial
from .interval import FRESH, nonnegative, require
from .review import Intent
from .streams import PLAN, Opening, pin, restore, valid_pin

STAGE = "wait01.collect.v1"
EDGE = "159.0.4402.78"
SCOPE = "owned_headless_relay_cpu"
PAYLOAD = ("clock.json", "events.json", "evidence.json")
METADATA = (*PAYLOAD, "ticket.json", "started.json", "sealed.json", "console.log")


def file_hash(value):
    """Original metadata files have a final LF. Chain entries hash the JSON body."""
    return sha256(stable(value) + b"\n").hexdigest()


@dataclass(frozen=True, slots=True)
class Context:
    """Facts from the outer verifier, not the ticket being checked."""

    opening: Opening
    booking: str
    parent: int
    revision: str
    runtime: str
    first: str
    stop: str

    def __post_init__(self):
        require(
            type(self.opening) is Opening
            and valid_pin(self.booking)
            and type(self.parent) is int
            and self.parent > 0
            and type(self.revision) is str
            and fullmatch("[a-f0-9]{40}", self.revision)
            and valid_pin(self.runtime)
            and self.opening.manifest != self.booking
            and type(self.first) is type(self.stop) is str
            and timedelta(seconds=2700)
            <= utc(self.stop) - utc(self.first)
            <= timedelta(seconds=2940)
            and self.opening.before <= (2700 - 45) * S,
            "invalid external run identity",
        )


@dataclass(frozen=True, slots=True)
class Link:
    """An independently read chain append, in absolute monotonic nanoseconds."""

    index: int
    prior: str
    receipt: str
    at: int

    def __post_init__(self):
        require(
            nonnegative(self.index)
            and self.index < len(NAMES)
            and valid_pin(self.prior)
            and valid_pin(self.receipt)
            and self.prior != self.receipt
            and nonnegative(self.at),
            "invalid session chain link",
        )


@dataclass(frozen=True, slots=True)
class Bound:
    session: Session
    creation_returned: int
    cpu_ns: int
    lifetime_cpu_ns: int
    endpoint_errors_ns: tuple[tuple[int, int], tuple[int, int]]
    endpoints_ok: bool


def _ticket(context, index, name, prior, intent, ticket):
    require(
        type(context) is Context
        and nonnegative(index)
        and index < len(NAMES)
        and name == NAMES[index]
        and valid_pin(prior)
        and (prior == context.opening.manifest) == (index == 0)
        and type(intent) is Intent
        and intent.index == index
        and intent.previous == prior
        and intent.cursor > 0
        and intent.checked <= intent.written < context.opening.before
        and type(ticket) is dict
        and type(ticket.get("stop")) is str
        and nonnegative(ticket.get("issued"))
        and ticket["issued"] >= context.opening.origin + intent.written
        and utc(context.first) < utc(ticket["stop"]) < utc(context.stop),
        "unassigned, expired or unregistered ticket",
    )
    expected = {
        "stage": STAGE,
        "study": "wait01",
        "schedule": PLAN,
        "scope": SCOPE,
        "booking": context.booking,
        "manifest": context.opening.manifest,
        "opening": pin(context.opening),
        "revision": context.revision,
        "edge": EDGE,
        "runtime": context.runtime,
        "parent": context.parent,
        "prior": prior,
        "intent": pin(intent),
        "index": index,
        "name": name,
        "issued": ticket["issued"],
        "stop": ticket["stop"],
    }
    require(stable(ticket) == stable(expected), "different ticket or run")
    return fingerprint(ticket)


def _files(files, ticket, started, clock, seal, receipt):
    require(
        type(files) is dict
        and set(files) == {*METADATA, "receipt.json"}
        and all(valid_pin(v) for v in files.values())
        and files["console.log"] == sha256(b"").hexdigest()
        and files["ticket.json"] == file_hash(ticket)
        and files["started.json"] == file_hash(started)
        and files["clock.json"] == file_hash(clock)
        and files["sealed.json"] == file_hash(seal) == receipt["sealed"]
        and files["receipt.json"] == file_hash(receipt)
        and receipt["files"] == {k: files[k] for k in METADATA}
        and seal["files"] == {k: files[k] for k in PAYLOAD},
        "changed child inventory or private files",
    )


def bind(context, link, intent, name, *, ticket, started, clock, seal, receipt, files):
    """Check one complete directory against the chain. All other directories stay unknown."""
    require(
        type(link) is Link
        and all(type(v) is dict for v in (started, clock, seal, receipt))
        and fingerprint(receipt) == link.receipt,
        "unbound session receipt",
    )
    key = _ticket(context, link.index, name, link.prior, intent, ticket)
    _files(files, ticket, started, clock, seal, receipt)
    require(
        type(receipt["index"]) is int
        and receipt["index"] == link.index
        and receipt["name"] == name
        and receipt["ticket"] == started["ticket"] == seal["ticket"] == key
        and anchor_matches(clock, ticket, receipt, context.parent)
        and all(
            type(started[k]) is type(clock[k]) and started[k] == clock[k]
            for k in ("parent", "pid", "created_ticks", "runtime")
        )
        and seal["complete"] is True
        and seal["cuda_initialized"] is False
        and "failure" not in seal
        and "failure" not in receipt
        and receipt["stop"] == ticket["stop"],
        "different child, interpreter, seal or clock anchor",
    )
    start, end, stop = (utc(receipt[k]) for k in ("start", "end", "stop"))
    require(
        utc(context.first) <= start <= end < stop
        and stop - start <= timedelta(seconds=45),
        "unbounded child UTC interval",
    )
    drained(receipt)
    zero = receipt["initial"]
    t0 = clock["t0"]
    require(
        zero["total"] == zero["active"] == 1
        and zero["user"] == zero["kernel"] == 0
        and type(receipt["t0"]) is int
        and t0 == receipt["t0"]
        and ordered(
            ticket["issued"],
            receipt["directory_at"],
            receipt["ticket_at"],
            receipt["created"],
            receipt["suspended"],
            receipt["assigned"],
            zero["before"],
            zero["after"],
            receipt["resumed"],
            started["at"],
            t0,
            t0 + 10 * S,
            seal["at"],
            receipt["exited"],
            receipt["final"]["before"],
            receipt["final"]["after"],
            receipt["closed_at"],
            receipt["checked"],
            link.at,
        )
        and receipt["final"]["after"] - ticket["issued"] < 40 * S
        and link.at - ticket["issued"] < 45 * S,
        "unbound assignment, endpoint, closure or append",
    )
    cost = cpu(receipt, t0)
    origin = context.opening.origin
    session = Session(
        name,
        intent,
        link.receipt,
        receipt["created"] - origin,
        receipt["resumed"] - origin,
        receipt["exited"] - origin,
        receipt["final"]["after"] - origin,
        receipt["closed_at"] - origin,
        link.at - origin,
    )
    return Bound(
        session,
        receipt["suspended"] - origin,
        cost["cpu"],
        cost["lifetime_cpu"],
        tuple(tuple(row) for row in cost["endpoint_errors"]),
        cost["endpoints_ok"],
    )


@dataclass(frozen=True, slots=True)
class Custody:
    """Directory and chain facts confirmed separately from receiver decisions."""

    closed: tuple[Bound, ...]
    unconfirmed: tuple[str, ...]
    not_launched: tuple[str, ...]
    complete: bool
    initial: InitialReview
    monitor_covered: bool


def series_exit(context, opened, closed, sealed, links, inventories, loop_pin):
    """Body of the private series exit. Hash the file, including its final LF."""
    return {
        "stage": STAGE,
        "booking": context.booking,
        "manifest": context.opening.manifest,
        "receiver_start": opened,
        "receiver_end": closed,
        "initial_loop": loop_pin,
        "evidence": sealed,
        "links": [asdict(k) for k in links],
        "inventories": inventories,
    }


def _coverage(initial, account, evidence, samples, guards):
    """Only evidence up to the stop request can support a completed monitor."""
    stop = evidence.closing.stopping
    if not initial.verified or initial.checks != account.cold_checks:
        return False
    if account.joint_ns is None:
        if initial.reason not in ("remaining", "exhausted"):
            return False
        terminal = initial.decided
    else:
        if initial.reason != "joint" or initial.last_check != account.joint_ns:
            return False
        tail = guards[-1]
        terminal = tail.at if tail.written is None else tail.written
        if account.outcome == "handoff_stop":
            trace = evidence.transcripts[-1]
            wait = account.durations.waits[len(evidence.transcripts) - 1]
            terminal = trace.boundary.at + wait.elapsed_ns
    issue = initial.first_fatal
    if issue is not None:
        if account.outcome == "handoff_stop":
            final = evidence.transcripts[-1].decisions[-1]
            if issue.at != terminal:
                return False
            if issue.channel == "board" and final.event.cursor != issue.serial:
                return False
            if issue.channel == "checks" and guards[-1].serial != issue.serial:
                return False
        elif account.outcome != "first_stop" or issue.at > terminal:
            return False
        if issue.channel == "stopping":
            return False
    maximum = 45 * S if account.outcome == "child_incomplete" else FRESH
    if not 0 <= stop - terminal <= maximum or evidence.closing.ended > 2700 * S:
        return False
    last = samples[initial.visible_at_stop - 1]
    if stop - last.at <= FRESH:
        return True
    # Only an explicit terminal observation of staleness can explain a stale
    # final row. Lost coverage after a clean final guard is never sufficient.
    return issue is not None and terminal - last.at > FRESH and stop - terminal <= FRESH


def custody(
    context,
    evidence,
    board,
    checks,
    *,
    opened,
    closed,
    sealed,
    initial,
    loop_pin,
    links,
    inventories,
    directories,
    worker,
    supervised,
):
    """Match the independent inventories and recompute admission before claiming absence.

    `supervised` is the outer verifier's verdict on natural exit, host records,
    actual inputs and complete monitor coverage. It never comes from the worker.
    For damaged inputs callers may still check single receipts with bind(); that
    operation has no field for an unlaunched tail.
    """
    require(
        type(context) is Context
        and type(evidence) is Evidence
        and type(worker) is WorkerSummary
        and type(supervised) is bool
        and type(links) is tuple
        and len(links) == len(evidence.sessions)
        and all(type(x) is Link for x in links)
        and type(inventories) is type(directories) is dict,
        "unverified inventory or session count",
    )
    account = reconcile(
        context.opening,
        evidence,
        board,
        checks,
        opened=opened,
        closed=closed,
        sealed=sealed,
    )
    samples, guards = restore(
        context.opening, evidence.closing, board, checks, opened=opened, closed=closed
    )
    cold = inspect_initial(
        initial,
        samples,
        guards,
        opened=opened,
        recorded=loop_pin,
        stopping=evidence.closing.stopping,
    )
    covered = _coverage(cold, account, evidence, samples, guards)
    count, attempted = len(links), len(evidence.intents)
    present = set(directories)
    require(
        set(NAMES[:count]) <= present <= set(NAMES[:attempted])
        and present == set(inventories)
        and (account.outcome == "child_incomplete" or len(present) == count)
        and all(
            type(inventories[k]) is type(directories[k]) is dict
            and type(directories[k].get("files")) is dict
            and set(inventories[k]) <= {*METADATA, "receipt.json", "clock.pending"}
            and directories[k]["files"] == inventories[k]
            and all(valid_pin(p) for p in inventories[k].values())
            for k in present
        ),
        "missing, extra or changed session directory",
    )
    previous = context.opening.manifest
    last_end = utc(context.first)
    jobs = []
    identities = set()
    for i, link in enumerate(links):
        name = NAMES[i]
        entry = directories[name]
        require(
            link.index == i
            and link.prior == previous
            and utc(entry["receipt"]["start"]) >= last_end,
            "reordered or overlapping child",
        )
        result = bind(context, link, evidence.intents[i], name, **entry)
        identity = entry["receipt"]["pid"], entry["receipt"]["created_ticks"]
        require(
            identity not in identities and result.session == evidence.sessions[i],
            "receiver and independent process records disagree",
        )
        identities.add(identity)
        last_end = utc(entry["receipt"]["end"])
        previous = link.receipt
        jobs.append(result)
    trusted = (
        supervised
        and covered
        and worker.interpreter_matches
        and worker.exit_matches
        and worker.series_exit
        == file_hash(
            series_exit(context, opened, closed, sealed, links, inventories, loop_pin)
        )
        and (
            worker.passed
            if account.outcome == "finish"
            else worker.failed == ("collect",) and worker.exit_code == 1
        )
    )
    boundary = attempted if trusted else len(NAMES)
    return account, Custody(
        tuple(jobs),
        NAMES[count:boundary],
        NAMES[boundary:],
        trusted and account.outcome == "finish",
        cold,
        covered,
    )
