"""Independent exit checkpoints. Never infer a stop, an unused tail or a task score.

An exit commits only the observations through its own guard. File emission
follows the historical probe. All bytes supplied to a review must first be
authenticated by the outer Job owner.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
from json import loads

from ..check_forward.chain import utc
from .accounting import NAMES, _cold, _first, _guards, _healthy, _screen
from .authorization import SERIES
from .binding import Bound, Context, bind
from .control import ExitMark
from .dispatch_proof import check_directory
from .initial import Cpu, Initial, inspect_initial
from .interval import SECOND, Boundary, nonnegative, require
from .links import timed
from .operations import _child, _Journal, _step, _take, _trace
from .review import Intent, Wait, Witness, review
from .streams import Check, Opening, Sample, Stamp, _read, line, pin, valid_pin


def _digest(data):
    return sha256(data).hexdigest()


class Checkpoints:
    """One record per closed session. A short write ends the stream permanently."""

    def __init__(self, opening, send):
        require(type(opening) is Opening and callable(send), "missing checkpoint sink")
        self._opened = pin(opening)
        self._last = self._opened
        self._next = 0
        self._send = send
        self._damaged = False

    @property
    def count(self):
        require(not self._damaged, "unconfirmed exit checkpoint")
        return self._next

    def emit(self, mark):
        index = self.count
        self._damaged = True
        require(
            type(mark) is ExitMark
            and mark.opened == self._opened
            and index < len(NAMES)
            and mark.session.name == NAMES[index]
            and mark.check.phase == "exit"
            and mark.check.index == index,
            "wrong exit checkpoint",
        )
        raw = line([index, self._last, asdict(mark)])
        written = self._send(raw)
        require(type(written) is int and written == len(raw), "partial checkpoint")
        self._last = _digest(raw)
        self._next += 1
        self._damaged = False
        return True


def _mark(value):
    item = value["initial"]
    loop = None
    if item is not None:
        loop = Initial(
            **{
                **item,
                "baseline": Cpu(**item["baseline"]),
                "steps": tuple(map(_step, item["steps"])),
            }
        )
    guard = value["check"]
    transition = value["handoff"]
    return ExitMark(
        **{
            **value,
            "initial": loop,
            "session": _child(value["session"]),
            "handoff": None if transition is None else _trace(transition),
            "check": Check(**{**guard, "faults": tuple(guard["faults"])}),
        }
    )


def _part(lines, size):
    require(nonnegative(size) and 0 < size <= len(lines), "truncated exit prefix")
    return b"".join(lines[:size])


def read_marks(opening, raw, board, checks, journal):
    """Check the incremental digests directly against the original byte streams."""
    first = previous = pin(opening)
    files = [data.splitlines(keepends=True) for data in (board, checks, journal)]
    starts = [0, 0, 0]
    digests = [sha256() for _ in files]
    marks = []
    for i, buf in enumerate(raw.splitlines(keepends=True)):
        entry = loads(buf)
        require(
            i < len(NAMES) and type(entry) is list and len(entry) == 3,
            "invalid checkpoint framing",
        )
        mark = _mark(entry[2])
        c, session = mark.check, mark.session
        require(
            buf == line([i, previous, asdict(mark)])
            and mark.opened == first
            and (mark.initial is None) == bool(i)
            and (mark.handoff is not None) == bool(i)
            and session.name == NAMES[i]
            and session.intent.index == c.index == i
            and c.phase == "exit"
            and c.previous == session.receipt
            and session.sealed <= c.at
            and all(map(valid_pin, (mark.board, mark.checks, mark.journal))),
            "unbound exit checkpoint",
        )
        sizes = c.cursor, c.serial, mark.operations
        for k, expected in enumerate((mark.board, mark.checks, mark.journal)):
            rows, left, right = files[k], starts[k], sizes[k]
            require(
                nonnegative(right) and left < right <= len(rows),
                "missing or reversed checkpoint bytes",
            )
            for row in rows[left:right]:
                digests[k].update(row)
            require(digests[k].hexdigest() == expected, "changed checkpoint prefix")
            starts[k] = right
        require(
            files[1][c.serial - 1] == line(asdict(c))
            and files[2][mark.operations - 1]
            == line([mark.operations, "linked", [i, session.receipt, session.sealed]]),
            "checkpoint does not end at the recorded exit",
        )
        previous = _digest(buf)
        marks.append(mark)
    return tuple(marks)


def compare_marks(inspection, raw, board, checks, journal):
    """The complete path also requires every checkpoint and an identical history."""
    marks = read_marks(inspection.opening, raw, board, checks, journal)
    evidence = inspection.capture.evidence
    require(
        tuple(m.session for m in marks) == evidence.sessions
        and (not marks or marks[0].initial == inspection.capture.initial)
        and tuple(m.handoff for m in marks[1:])
        == evidence.transcripts[: max(0, len(marks) - 1)],
        "different exit and final histories",
    )


@dataclass(frozen=True, slots=True)
class Prefix:
    """A verified closed prefix only. No field here can authorize an absence claim."""

    through: int
    closed: tuple[Bound, ...]
    accepted: tuple[Wait, ...]
    waiting_ns: int


def _channel(data, size, key, kind):
    lines = data.splitlines(keepends=True)
    raw = _part(lines, size)
    channel = "board" if kind is Sample else "checks"
    stamp = Stamp(
        channel,
        size,
        len(raw),
        loads(lines[0])["at"],
        loads(lines[size - 1])["at"],
        key,
    )
    return _read(raw, stamp, kind)


def _history(opening, marks, board, checks, journal):
    """Review only through the observed exit. Never construct a substitute Closing."""
    last = marks[-1]
    end = last.check.at
    initial = marks[0].initial
    samples = _channel(board, last.check.cursor, last.board, Sample)
    guards = _channel(checks, last.check.serial, last.checks, Check)
    observations, times, spans = _screen(samples, guards)
    pos, joint = _cold(guards, observations, spans)
    loop = inspect_initial(
        initial,
        samples,
        guards,
        opened=pin(opening),
        recorded=pin(initial),
        stopping=end,
    )
    require(
        joint is not None
        and loop.verified
        and loop.first_fatal is None
        and loop.last_check == joint.at
        and loop.checks == pos
        and loop.visible_at_stop == len(samples)
        and pos < len(guards)
        and not _first(opening, joint, guards[pos], observations),
        "unverified initial or interrupted monitor before exit",
    )
    log = _Journal(_part(journal.splitlines(keepends=True), last.operations), last)
    log.initial(initial, guards)
    witnesses, takes = [], []
    prior = opening.manifest
    for i, mark in enumerate(marks):
        session, intent = mark.session, mark.session.intent
        if i:
            previous = marks[i - 1].check
            b = Boundary(i, prior, previous.at, previous.cursor, opening.before)
            pos, probe, steps = _guards(i, guards, pos)
            require(
                probe is not None and steps[-1].register, "missing accepted handoff"
            )
            witnesses.append(Witness(b, steps, intent))
        else:
            pos += 1
        g = guards[pos - 1]
        require(
            pos < len(guards)
            and guards[pos] == mark.check
            and g.written is not None
            and intent == Intent(i, prior, g.cursor, g.at, g.written)
            and _healthy(observations, g, mark.check),
            "different admission, monitoring or exit cursor",
        )
        pos += 1
        log.match("claim", [i, prior, intent.cursor, intent.checked])
        log.match("written", asdict(intent))
        take = _take(log, i, intent, samples, times, opening, end, None)
        require(take.released and take.at <= session.created, "missing child release")
        takes.append(take)
        log.match("linked", [i, session.receipt, session.sealed])
        require(log.pos == mark.operations, "inconsistent operation count at exit")
        prior = session.receipt
    require(pos == len(guards) and log.pos == len(log.lines), "unclaimed monitor event")
    summary = review(
        observations,
        tuple(witnesses),
        tuple(m.handoff for m in marks[1:]),
        start=0,
        end=end,
    )
    reached = summary.waits[: len(marks) - 1]
    require(all(w and w.accepted for w in reached), "continuation after refusal")
    return takes, reached, summary.waiting_ns


def inspect_prefix(
    ctx, count, *, manifest_start, marks, board, checks, journal, links, directories
):
    """Caller pins all inputs and supplies a consecutive prefix, including its receipts.

    This separate path does not use the worker's final decision or closing time.
    Even all 24 exit checkpoints cannot prove a successful series or any score.
    """
    require(
        type(ctx) is Context and nonnegative(count) and 1 <= count <= len(NAMES),
        "missing authenticated session prefix",
    )
    opening = ctx.opening
    records = read_marks(
        opening,
        _part(marks.splitlines(keepends=True), count),
        board,
        checks,
        journal,
    )
    last = records[-1].check
    require(last.at <= SERIES * SECOND, "exit beyond the series limit")
    rows = board.splitlines(keepends=True)
    if last.cursor < len(rows):
        following = rows[last.cursor]
        sample = Sample(**loads(following))
        require(
            line(asdict(sample)) == following
            and sample.serial == last.cursor + 1
            and sample.at > last.at,
            "ambiguous visibility at the last exit",
        )
    takes, waits, waiting = _history(opening, records, board, checks, journal)
    chain = timed(_part(links.splitlines(keepends=True), 2 * count), opening.manifest)
    verified, identities = [], set()
    last_end = utc(manifest_start)
    require(utc(ctx.first) <= last_end < utc(ctx.stop), "unbound series UTC start")
    for mark, (link, stamp), take in zip(records, chain, takes, strict=True):
        item = mark.session
        evidence = directories[item.name]
        bound = bind(ctx, link, item.intent, item.name, **evidence)
        receipt = evidence["receipt"]
        identity = receipt["pid"], receipt["created_ticks"]
        issued = evidence["ticket"]["issued"] - opening.origin
        require(
            bound.session == item
            and take.at <= issued < opening.before
            and identity not in identities,
            "different receipt, process identity or issuance",
        )
        last_end = check_directory(
            ctx, item.intent, evidence, earliest=last_end, linked=stamp
        )
        identities.add(identity)
        verified.append(bound)
    return Prefix(last.at, tuple(verified), waits, waiting)
