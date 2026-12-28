"""Read the private receiver and its control journal from independently pinned bytes.

This layer verifies launch decisions only. It cannot establish that a Job was
created, that the process tree drained, or that unobserved positions were safe.
"""

from bisect import bisect_right
from dataclasses import asdict, dataclass
from hashlib import sha256
from json import loads

from .accounting import NAMES, Account, Evidence, Session, reconcile
from .control import Capture
from .initial import Cpu, Initial, InitialReview, Iteration, inspect_initial
from .interval import (
    FAULTS,
    FRESH,
    Boundary,
    Decision,
    Guard,
    Row,
    Transcript,
    nonnegative,
    require,
)
from .review import Intent
from .streams import Closing, Opening, Stamp, line, pin, restore, valid_pin


@dataclass(frozen=True, slots=True)
class Pins:
    """The outer supervisor retains these separately from the worker files."""

    opened: str
    captured: str
    closed: str
    loop: str
    evidence: str
    journal: str
    board: str
    checks: str

    def __post_init__(self):
        require(all(map(valid_pin, asdict(self).values())), "missing external stamp")


@dataclass(frozen=True, slots=True)
class Take:
    index: int
    at: int
    cursor: int
    live: bool
    budget: bool
    released: bool


@dataclass(frozen=True, slots=True)
class Inspection:
    opening: Opening
    capture: Capture
    initial: InitialReview
    account: Account
    takes: tuple[Take, ...]
    late_validation_faults: tuple[str, ...]


def _child(item):
    return Session(**{**item, "intent": Intent(**item["intent"])})


def _decision(item):
    event = item["event"]
    if "register" in event:
        node = Guard(**{**event, "faults": tuple(event["faults"])})
    else:
        node = Row(**event)
    return Decision(**{**item, "event": node, "reasons": tuple(item["reasons"])})


def _trace(item):
    return Transcript(
        Boundary(**item["boundary"]),
        item["old_span"],
        tuple(map(_decision, item["decisions"])),
    )


def _step(item):
    clock = item["sample"]
    return Iteration(**{**item, "sample": Cpu(**clock) if clock is not None else None})


def decode(raw):
    """Explicit constructors only. Re-encoding rejects extra keys and numeric aliases."""
    require(type(raw) is bytes, "expected canonical capture bytes")
    obj = loads(raw)
    try:
        loop = obj["initial"]
        e = obj["evidence"]
        end = e["closing"]
        initial = Initial(
            loop["opening"],
            Cpu(**loop["baseline"]),
            tuple(map(_step, loop["steps"])),
            loop["reason"],
            loop["decided"],
            loop["cursor"],
        )
        closing = Closing(
            **{**end, "board": Stamp(**end["board"]), "checks": Stamp(**end["checks"])}
        )
        evidence = Evidence(
            closing,
            tuple(Intent(**item) for item in e["intents"]),
            tuple(map(_child, e["sessions"])),
            tuple(map(_trace, e["transcripts"])),
        )
        value = Capture(initial, evidence, obj["operations"], obj["journal"])
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("invalid receiver record") from exc
    require(
        nonnegative(value.operations)
        and value.operations > 0
        and valid_pin(value.journal)
        and line(asdict(value)) == raw,
        "ambiguous receiver record or wrong operation count",
    )
    return value


class _Journal:
    def __init__(self, raw, capture):
        self.lines = raw.splitlines(keepends=True)
        self.pos = 0
        require(
            len(self.lines) == capture.operations
            and sha256(raw).hexdigest() == capture.journal,
            "different journal",
        )

    def read(self, expected):
        require(self.pos < len(self.lines), "truncated operation journal")
        raw = self.lines[self.pos]
        self.pos += 1
        event = loads(raw)
        require(
            type(event) is list
            and len(event) == 3
            and event[1] == expected
            and line([self.pos, expected, event[2]]) == raw,
            "wrong operation name, order, or encoding",
        )
        return event[2]

    def next_is(self, expected):
        if self.pos == len(self.lines):
            return False
        event = loads(self.lines[self.pos])
        return type(event) is list and len(event) == 3 and event[1] == expected

    def match(self, kind, value):
        require(line(self.read(kind)) == line(value), "inconsistent " + kind)

    def initial(self, history, checks):
        self.match("opening", history.opening)
        self.match("baseline", asdict(history.baseline))
        for step in history.steps:
            self.match("entry", [step.index, step.at, step.cursor, step.sleep])
            if step.sleep:
                self.match("cpu", asdict(step.sample))
        self.match("decision", [history.reason, history.decided, history.cursor])
        # The terminal check (or the no-sleep entry) and the decision share
        # one lock acquisition. Elapsed time cannot introduce a new row here.
        last = history.steps[-1]
        cursor = checks[last.check - 1].cursor if last.sleep else last.cursor
        require(history.cursor == cursor, "row inside locked initial decision")

    def end(self, closing, visible):
        self.match("stop", [closing.outcome, closing.stopping, visible])
        self.match("close", pin(closing))
        require(self.pos == len(self.lines), "operation after closure")


def _take(log, index, intent, samples, times, entry, stop, fatal):
    """Check the instant of handoff to the launcher, distinct from intent and creation."""
    raw = loads(log.lines[log.pos]) if log.pos < len(log.lines) else None
    require(
        type(raw) is list and len(raw) == 3 and raw[1] in ("take", "withheld"),
        "missing launch disposition",
    )
    row = log.read(raw[1])
    require(type(row) is list and len(row) == 5, "incomplete launch disposition")
    number, at, cursor, live, budget = row
    require(
        nonnegative(number)
        and number == index
        and nonnegative(at)
        and intent.written <= at <= stop
        and nonnegative(cursor)
        and cursor == bisect_right(times, at)
        and cursor >= intent.cursor
        and type(live) is type(budget) is bool,
        "different launch position, time or visible prefix",
    )
    end = samples[cursor - 1]
    allowed = (
        live
        and budget
        and at < entry.before
        and at - end.at <= FRESH
        and (fatal is None or fatal.at > at)
    )
    require(allowed == (raw[1] == "take"), "unjustified launch or refusal")
    return Take(index, at, cursor, live, budget, allowed)


def _late_validation(log, evidence, account, times):
    if not log.next_is("late_validation"):
        return ()
    data = log.read("late_validation")
    require(
        type(data) is list
        and len(data) == 5
        and account.outcome == "handoff_stop"
        and evidence.transcripts,
        "unexpected late validation",
    )
    kind, number, at, cursor, faults = data
    terminal = evidence.transcripts[-1].decisions[-1]
    shadow = account.shadows[-1]
    require(
        type(terminal.event) is Row
        and terminal.state == "stop"
        and nonnegative(number)
        and number == len(evidence.sessions) == shadow.index
        and nonnegative(at)
        and terminal.event.at <= at <= evidence.closing.stopping
        and nonnegative(cursor)
        and cursor == bisect_right(times, at)
        and kind == ("probe" if shadow.probe_delay_ns is None else "register")
        and (kind == "probe" or terminal.first_ready is not None)
        and type(faults) is list
        and faults
        and faults == [k for k in FAULTS if k in faults],
        "different validation after a terminal row",
    )
    return tuple(faults)


def _operations(log, entry, capture, initial, account, samples, checks):
    history, evidence = capture.initial, capture.evidence
    closing = evidence.closing
    log.initial(history, checks)
    times = [s.at for s in samples]
    takes = []
    for i, item in enumerate(evidence.intents):
        log.match("claim", [i, item.previous, item.cursor, item.checked])
        log.match("written", asdict(item))
        allowed = (
            not account.first_stop
            if i == 0
            else account.durations.waits[i - 1].accepted
        )
        if not allowed:
            require(
                i == len(evidence.sessions) == len(evidence.intents) - 1,
                "continued after late write",
            )
            continue
        take = _take(
            log, i, item, samples, times, entry, closing.stopping, initial.first_fatal
        )
        takes.append(take)
        if i < len(evidence.sessions):
            child = evidence.sessions[i]
            require(
                take.released and take.at <= child.created,
                "child created before release or after refusal",
            )
            log.match("linked", [i, child.receipt, child.sealed])
        else:
            require(account.outcome == "child_incomplete", "unclaimed launch")
    if account.outcome == "finish":
        raw = log.read("final_cpu")
        require(type(raw) is dict, "missing final CPU observation")
        final = Cpu(**raw)
        require(
            checks[-2].at <= final.at <= checks[-1].at
            and final.delta(history.steps[-1].sample) == checks[-1].cpu,
            "different active CPU interval",
        )
    late = _late_validation(log, evidence, account, times)
    log.end(closing, initial.visible_at_stop)
    return tuple(takes), late


def inspect_operations(opening, captured, board, checks, journal, *, pins):
    """Replay all input records. The caller still has to verify independent custody."""
    names = ("opened", "captured", "board", "checks", "journal")
    require(
        type(pins) is Pins
        and all(
            type(blob) is bytes and sha256(blob).hexdigest() == getattr(pins, k)
            for k, blob in zip(
                names, (opening, captured, board, checks, journal), strict=True
            )
        ),
        "wrong externally pinned monitor files",
    )
    entry = Opening(**loads(opening))
    value = decode(captured)
    proof = value.evidence
    require(
        line(asdict(entry)) == opening and value.journal == pins.journal,
        "different opening or journal reference",
    )
    samples, guards = restore(
        entry, proof.closing, board, checks, opened=pins.opened, closed=pins.closed
    )
    initial = inspect_initial(
        value.initial,
        samples,
        guards,
        opened=pins.opened,
        recorded=pins.loop,
        stopping=proof.closing.stopping,
    )
    account = reconcile(
        entry,
        proof,
        board,
        checks,
        opened=pins.opened,
        closed=pins.closed,
        sealed=pins.evidence,
    )
    require(
        initial.verified
        and initial.checks == account.cold_checks
        and ((initial.reason == "joint") == (account.joint_ns is not None))
        and (account.joint_ns is None or account.joint_ns == initial.last_check),
        "initial screen lacked continuous independent observations",
    )
    takes, late = _operations(
        _Journal(journal, value), entry, value, initial, account, samples, guards
    )
    return Inspection(entry, value, initial, account, takes, late)


def check_attempts(inspection, directories):
    """Only released positions can own directories, even if issuance later failed.

    `directories` is the host's inventory keyed by session name. Use None for
    an existing directory without a complete ticket. A missing directory has no
    key. The host separately runs custody() on the actual metadata and links.
    """
    require(
        type(inspection) is Inspection and type(directories) is dict,
        "missing release evidence or directory inventory",
    )
    released = {NAMES[t.index]: t for t in inspection.takes if t.released}
    evidence = inspection.capture.evidence
    created = {s.name: s.created for s in evidence.sessions}
    require(
        created.keys() <= directories.keys() <= released.keys(),
        "missing linked directory or directory without release",
    )
    opening = inspection.opening
    for name, ticket in directories.items():
        if ticket is None:
            require(name not in created, "missing ticket for linked child")
            continue
        take = released[name]
        intent = evidence.intents[take.index]
        require(
            type(ticket) is dict
            and ticket.get("name") == name
            and nonnegative(ticket.get("index"))
            and ticket["index"] == take.index
            and ticket.get("study") == opening.study
            and ticket.get("schedule") == opening.schedule
            and ticket.get("manifest") == opening.manifest
            and ticket.get("opening") == pin(opening)
            and ticket.get("prior") == intent.previous
            and ticket.get("intent") == pin(intent)
            and nonnegative(ticket.get("issued"))
            and take.at <= ticket["issued"] - opening.origin < opening.before
            and ticket["issued"] - opening.origin
            <= created.get(name, evidence.closing.stopping),
            "ticket not tied to an available release",
        )
