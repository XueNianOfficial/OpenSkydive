"""Consume paired Relay journals on the single writer's event loop.

A successful save may update the work bookmark. The input is trusted local
instrumentation, never a transport for actions or a source of scoring labels.
"""

import asyncio
import copy
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from ..relay import APPS, BUTTONS, CLASSES
from . import COMMANDS, Session, visual_command
from .candidate_lane import CandidateLane

# Journal stamps use six decimals in ms. Relay timeline exports three.
ROUNDING_MS = 0.000501

# Existing producer formats, not a new publication wire format. The caller
# explicitly selects a contract; backwards-compatible legacy is None.
ONLINE_PUBLICATION = "openskydive.online.v1"
PAIRED_PUBLICATION = "openskydive.paired-publication.v2"
PUBLICATION_SCHEMAS = (ONLINE_PUBLICATION, PAIRED_PUBLICATION)


class Rejected(ValueError):
    """Insufficient evidence for committing memory."""


def require(test, reason):
    if not test:
        raise Rejected(reason)


def number(value):
    require(type(value) in (int, float) and math.isfinite(value), "number")
    return value


def counter(value):
    require(type(value) is int and value >= 0, "counter")
    return value


def one(items, reason):
    found = list(items)
    require(len(found) == 1, reason)
    return found[0]


@dataclass(frozen=True)
class Ticket:
    run: str
    version: int
    ordinal: int
    goal: str


def _probabilities(values, n):
    require(
        len(values) == n and all(0 <= number(v) <= 1 for v in values), "probabilities"
    )
    return torch.tensor(values, dtype=torch.float32)


def _online_lifecycle(journal):
    """Immutable snapshot of an actual terminal record, if already available."""
    if "producer_end" not in journal:
        return None
    lifecycle = journal["producer_end"]
    fields = {"closing_at", "drained_at", "generation", "latest", "unpublished"}
    require(
        type(lifecycle) is dict and fields == lifecycle.keys(),
        "publication_lifecycle",
    )
    closing_at = number(lifecycle["closing_at"])
    drained_at = number(lifecycle["drained_at"])
    latest, final_generation = lifecycle["latest"], lifecycle["generation"]
    discarded = lifecycle["unpublished"]
    require(
        0 <= closing_at <= drained_at
        and type(latest) is int and latest >= 0
        and type(final_generation) is int and final_generation >= 0
        and type(discarded) is list
        and all(type(s) is int and s > latest for s in discarded)
        and len(set(discarded)) == len(discarded),
        "publication_lifecycle",
    )
    return closing_at, drained_at, final_generation, latest, tuple(discarded)

def _publication_contract(journal, schema):
    """Fail closed for an explicitly selected producer format.

    The online adapter must carry its existing manifest format and both flags
    into live evidence. The paired format already declares its row schema.
    """
    if schema is None:
        return
    require(type(schema) is str and schema in PUBLICATION_SCHEMAS, "publication_schema")
    if schema == ONLINE_PUBLICATION:
        require(
            journal.get("format") == schema
            and journal.get("publication") is True
            and journal.get("publication_lifecycle") is True
            and not {"publication_schema", "publications", "publication_audit",
                     "publication_audit_error"}.intersection(journal),
            "publication_schema",
        )
        return _online_lifecycle(journal)
    else:
        require(
            journal.get("publication_audit") is True
            and journal.get("publication_schema") == schema
            and journal.get("format") != ONLINE_PUBLICATION
            and "publication" not in journal
            and "publication_lifecycle" not in journal
            and "producer_end" not in journal,
            "publication_schema",
        )
        inline_fields = {"published_at", "signal_generation", "signal_closing", "observed_at"}
        require(
            all(not inline_fields.intersection(row) for row in journal["readings"]),
            "publication_schema",
        )
        require("publication_audit_error" not in journal, "publication_unknown")
        require(type(journal.get("publications")) is list, "publication_missing")


def _published(journal, row, generation, deadline, schema, lifecycle):
    """Prove an individual published, non-closing observation by its read deadline."""
    seq, source = counter(row["seq"]), counter(row["source"])
    if schema == ONLINE_PUBLICATION:
        fields = {"published_at", "signal_generation", "signal_closing"}
        require(fields <= row.keys(), "publication_missing")
        stamp = number(row["published_at"])
        current = counter(row["signal_generation"])
        closing = row["signal_closing"]
    else:
        entries = journal["publications"]
        require(all(type(p) is dict for p in entries), "publication_identity")
        pub = one((p for p in entries if p.get("seq") == seq), "publication_missing")
        require(pub.get("status") == "published", "publication_unavailable")
        require(
            set(pub) == {"seq", "source", "generation", "fresh_generation",
                         "closing", "status", "published_at"},
            "publication_identity",
        )
        require(
            counter(pub["seq"]) == seq
            and counter(pub["source"]) == source
            and counter(pub["generation"]) == generation,
            "publication_identity",
        )
        stamp = number(pub["published_at"])
        current = counter(pub["fresh_generation"])
        closing = pub["closing"]
    require(closing is False and current == generation, "publication_state")
    require(number(row["end"]) <= stamp <= deadline, "publication_time")
    if lifecycle is not None:
        closing_at, _, final_generation, latest, discarded = lifecycle
        # A prior read may be older than the last publication; neither it
        # nor a cached source can be newer or explicitly discarded.
        require(seq <= latest and seq not in discarded, "publication_lifecycle")
        require(
            stamp <= closing_at and deadline <= closing_at
            and current <= final_generation,
            "publication_state",
        )
    return seq, source, generation, stamp


def _publication_entry(journal, row, previous, *, identified):
    """Bind the frame at reader entry, which pacing may replace before encode."""
    entry = number(row.get("entry", row["start"]))
    require(entry <= number(row["start"]), "publication_order")
    if not identified:
        # Older journals can contain only timestamps or no entry fields.
        return entry, None
    seq = row.get("entry_seq")
    # A skipped producer result may also have advanced the entry frame floor.
    previous = max(
        (o["seq"] for o in journal["readings"]
         if type(o["seq"]) is int and previous < o["seq"] < row["seq"]),
        default=previous,
    )
    require(
        "entry" in row and type(seq) is int and previous < seq <= row["seq"],
        "publication_entry",
    )
    frame = one(
        (f for f in journal["captures"] if f["seq"] == seq), "publication_entry"
    )
    start, end = number(frame["start"]), number(frame["end"])
    require(
        type(frame["seq"]) is int and 0 <= start <= end <= entry,
        "publication_entry",
    )
    return entry, (seq, start, end)

def _read(
    journal,
    seq,
    previous,
    earliest,
    latest,
    goal,
    min_generation,
    *,
    consumed_after=None,
    publication_schema=None,
    proof=None,
    lifecycle=None,
):
    """Join one consumption to an actual encode, including the cache case."""
    require(counter(seq) > previous, "sequence")
    read = one(
        (v for v in journal["reads"] if v["seq"] == seq and v["min_seq"] == previous),
        "read",
    )
    reading = one((v for v in journal["readings"] if v["seq"] == seq), "reading")
    source = counter(read["source"])
    require(previous < source <= seq and counter(reading["source"]) == source, "source")
    encoded = one((v for v in journal["readings"] if v["seq"] == source), "encoding")
    require(
        counter(encoded["source"]) == source and encoded["reason"] != "cache",
        "encoding",
    )
    require((reading["reason"] == "cache") == (source != seq), "cache")
    gen = counter(read["generation"])
    require(
        gen >= min_generation
        and gen == counter(reading["generation"]) == counter(encoded["generation"]),
        "generation",
    )
    capture = one((v for v in journal["captures"] if v["seq"] == source), "capture")
    frame = one((v for v in journal["captures"] if v["seq"] == seq), "frame")
    start = number(encoded["source_start"])
    require(
        number(capture["start"]) == start == number(reading["source_start"]),
        "source_start",
    )
    require(
        earliest
        <= number(read["after"])
        <= number(read["boundary"])
        <= start
        <= number(frame["start"]),
        "boundary",
    )
    require(
        start
        <= number(capture["end"])
        <= number(encoded["start"])
        <= number(encoded["end"])
        <= number(reading["end"])
        <= number(read["end"])
        <= latest,
        "observation_time",
    )
    require(
        number(frame["start"]) <= number(frame["end"]) <= reading["end"], "frame_time"
    )
    floor = earliest if consumed_after is None else consumed_after
    require(floor - ROUNDING_MS <= number(read["start"]) <= read["end"], "read_time")
    require(
        number(frame["end"]) <= number(reading["start"]) <= reading["end"],
        "encoding_time",
    )
    if publication_schema is not None:
        # Once entry IDs are recorded, missing IDs on a consumed row or its
        # source cannot fall back to the older, timestamp-only representation.
        identified = any("entry_seq" in o for o in journal["readings"])
        source_entry, source_frame = _publication_entry(
            journal, encoded, previous, identified=identified
        )
        reading_entry, reading_frame = source_entry, source_frame
        if source != seq:
            reading_entry, reading_frame = _publication_entry(
                journal, reading, source, identified=identified
            )
        published = _published(
            journal, reading, gen, number(read["end"]), publication_schema, lifecycle
        )
        original = published
        if source != seq:
            original = _published(
                journal, encoded, gen, number(read["end"]), publication_schema, lifecycle
            )
            require(original[3] <= reading_entry, "publication_order")
        if proof:
            previous_publication = proof[-1][0]
            # Sequence numbers must advance, but equal rounded timestamps
            # are possible. A later source may be prefetched before the
            # previous consumer/check finishes, not before its publication.
            require(
                previous_publication[0] < source
                and previous_publication[3] <= source_entry,
                "publication_order",
            )
        # Keep immutable publication/consumption identity for later revalidation.
        proof.append(
            (published, original, read["start"], read["end"],
             reading_entry, reading["start"], reading["end"],
              source_entry, encoded["end"], reading_frame, source_frame)
        )
    scores = _probabilities(encoded["scores"], CLASSES - 1)
    foreground = scores[len(BUTTONS) : len(BUTTONS) + len(APPS)]
    require(
        foreground[APPS.index(goal)] >= 0.5 and int((foreground >= 0.5).sum()) == 1,
        "foreground",
    )
    return scores, read["end"], gen


def validate(journal, ticket, now_ms, *, publication_schema=None):
    """Validate a receipt under the explicitly selected evidence contract."""
    return _validate(journal, ticket, now_ms, publication_schema)[0]


def _validate(journal, ticket, now_ms, publication_schema):
    """Validate the entire WAIT chain, comparison and ownership; retain strict proof."""
    lifecycle = _publication_contract(journal, publication_schema)
    proof = []
    v = ticket.version
    idx = ticket.ordinal
    require(journal["run"] == ticket.run, "run")
    a = journal["actions"][idx]
    require(
        a["kind"] == "save" and a["goal"] == ticket.goal and counter(a["version"]) == v,
        "action",
    )
    require(not a.get("interrupted"), "interrupted")
    require(not a.get("timed_out"), "timed_out")
    req = one((r for r in journal["requests"] if counter(r["version"]) == v), "request")
    require(not req.get("error"), "request_error")
    if req["invalidated_at"] is not None:
        require(now_ms < number(req["invalidated_at"]), "expired")
    for r in journal["requests"]:
        if r["version"] > v:
            require(now_ms < number(r["submitted_at"]), "superseded")
    issue, sent = journal["boundaries"][2 * idx : 2 * idx + 2]
    for b, phase in ((issue, "issue"), (sent, "sent")):
        require(
            b["phase"] == phase
            and counter(b["version"]) == v
            and abs(number(b["at"]) - number(a[phase])) <= ROUNDING_MS,
            "action_time",
        )
    require(
        all(number(b["at"]) > now_ms for b in journal["boundaries"][2 * idx + 2 :]),
        "superseded_action",
    )
    draft_at = number(a["draft_at"])
    require(
        number(req["submitted_at"]) <= issue["at"] < draft_at < sent["at"] <= now_ms,
        "order",
    )
    draft = counter(a["draft_seq"])
    require(draft > counter(a["seq"]), "draft_seq")
    _, _, generation = _read(
        journal,
        draft,
        0,
        issue["at"],
        draft_at + ROUNDING_MS,
        ticket.goal,
        counter(issue["generation"]),
        publication_schema=publication_schema,
        proof=proof,
        lifecycle=lifecycle,
    )
    require(counter(sent["generation"]) >= generation, "sent_generation")
    checks = a["checks"]
    require(checks and checks[-1]["verdict"] == "accept", "not_accepted")
    previous = draft
    floor = sent["at"]
    generation = counter(sent["generation"])
    for i, check in enumerate(checks):
        require(not check.get("interrupted"), "interrupted")
        at = number(check["at"])
        require(floor <= at <= now_ms, "check_time")
        last = i == len(checks) - 1
        require(check["verdict"] == ("accept" if last else "wait"), "terminal")
        probs = _probabilities(check["raw"], 3)
        require(abs(sum(check["raw"]) - 1) < 0.001, "verdict")
        require(probs.argmax().item() == (0 if last else 1), "verdict")
        scores, read_end, generation = _read(
            journal,
            check["seq"],
            previous,
            sent["at"],
            at + ROUNDING_MS,
            ticket.goal,
            generation,
            consumed_after=floor,
            publication_schema=publication_schema,
            proof=proof,
            lifecycle=lifecycle,
        )
        previous = check["seq"]
        floor = at
    require(
        not any(
            number(r["end"]) <= now_ms and counter(r["generation"]) > generation
            for r in journal["reads"]
        ),
        "superseded_read",
    )
    mismatch = number(checks[-1]["mismatch"])
    require(0 <= mismatch < 0.5, "content")
    receipt = one(
        (
            r
            for r in journal["receipts"]
            if read_end <= number(r["start"]) <= number(r["end"]) <= at + ROUNDING_MS
        ),
        "comparison",
    )
    require(number(receipt["mismatch"]) == mismatch, "comparison_value")
    require(number(receipt["end"]) <= now_ms, "comparison_pending")
    return scores, tuple(proof), lifecycle


class VerifiedMemory:
    """One run per instance. All state changes belong to the calling event loop.

    Register each save at dispatch. Register each newer request, including
    stops, immediately. Use a monotonic clock relative to this run in ms.
    Latest-only staging is deliberately lossy for concurrent receipt arrivals.
    If saves are independent and must accumulate, await their consume result
    before dispatching the next action (and before a dependent query). A newer
    action/command can invalidate a valid but uncommitted receipt even when
    the newer action later fails. Never defer genuine user cancellation for this.

    Publication verification is opt-in by an explicit, fixed producer schema;
    legacy callers and archives retain their old contract. The event loop must
    own journal updates; this is not a lock against foreign thread mutation.
    """

    def __init__(
        self, run, model, gate, clock: Callable[[], float], *,
        latest_only=False, publication_schema=None,
    ):
        require(
            publication_schema is None
            or (type(publication_schema) is str and publication_schema in PUBLICATION_SCHEMAS),
            "publication_schema",
        )
        require(isinstance(run, str) and run, "run")
        self.run = run
        self.clock = clock
        self.session = Session(model, readonly_idle=True)
        self.gate = gate
        self._publication_schema = publication_schema
        self.version = 0
        self.ordinal = -1
        self.pending = None
        self.revision = 0
        self._lane = CandidateLane() if latest_only else None

    def _bump(self):
        self.revision += 1
        if self._lane is not None:
            self._lane.invalidate()

    async def close_staging(self):
        """Stop opt-in receipt writes, invalidate queued work and wait for a running job.

        This is an abort fence, not a flush of a valid pending receipt. If a final
        accepted save must publish, await its consume result first, provided that
        it has not been cancelled or superseded. Does not preempt a noncooperative
        model thread or close the default memory.
        """
        if self._lane is not None:
            self._bump()
            await self._lane.close()

    def submit(self, version):
        require(counter(version) > self.version, "old_request")
        self.version = version
        self.pending = None
        self._bump()

    def command(self, scores, message):
        # An explicit command takes precedence over any pending model computation.
        require(message in COMMANDS[1:], "command")
        logits = self.session.advance(scores, message)
        self.pending = None
        self._bump()
        return logits

    def expect(self, version, ordinal, goal):
        require(counter(version) == self.version > 0, "version")
        require(counter(ordinal) > self.ordinal, "old_action")
        require(goal in APPS and len(goal) == 1, "goal")
        self.ordinal = ordinal
        self.pending = Ticket(self.run, version, ordinal, goal)
        self._bump()
        return self.pending

    @torch.inference_mode()
    def _candidate(self, session, scores):
        event = visual_command(self.gate, scores, torch.tensor(0))
        require(event.item() == 1, "visual_gate")
        session.advance(scores, COMMANDS[1])
        return session

    async def consume(self, ticket, journal):
        if self.pending is None or ticket is not self.pending:
            return "obsolete"
        # Only terminal receipts enter this method. A failed, cancelled or duplicate
        # delivery cannot reopen the ticket. A retry is a new action.
        self.pending = None
        revision = self.revision
        schema = self._publication_schema
        try:
            if self._lane is not None and self._lane.closed:
                return "obsolete"
            # Terminal evidence must already be valid on delivery. Waiting must not
            # let an initially truncated journal heal and become an eligible save.
            start = number(self.clock())
            scores, proof, lifecycle = _validate(journal, ticket, start, schema)
            if self._lane is not None and self._lane.busy:
                if not await self._lane.wait_turn() or revision != self.revision:
                    return "obsolete"
                admitted = number(self.clock())
                require(admitted >= start, "clock")
                current, current_proof, current_lifecycle = _validate(
                    journal, ticket, admitted, schema
                )
                require(torch.equal(scores, current), "changed_observation")
                require(proof == current_proof, "changed_publication")
                require(lifecycle is None or lifecycle == current_lifecycle,
                        "changed_lifecycle")
                lifecycle = current_lifecycle
                start = admitted
            # Session.advance creates new hidden tensors. It never mutates its input cache.
            stage = asyncio.to_thread if self._lane is None else self._lane.run
            staged = await stage(self._candidate, copy.copy(self.session), scores)
            if revision != self.revision:
                return "obsolete"
            end = number(self.clock())
            require(end >= start, "clock")
            current, current_proof, current_lifecycle = _validate(
                journal, ticket, end, schema
            )
            require(torch.equal(scores, current), "changed_observation")
            require(proof == current_proof, "changed_publication")
            require(lifecycle is None or lifecycle == current_lifecycle,
                    "changed_lifecycle")
        except Rejected as exc:
            return str(exc)
        except (KeyError, IndexError, TypeError, ValueError, OverflowError):
            return "malformed"
        # No suspension between the final lifetime check and publishing the new state.
        self.session = staged
        self._bump()
        return "committed"
