"""Link artificial launch facts to fresh, single-threaded control histories."""

from dataclasses import asdict, replace
from datetime import timedelta
from hashlib import sha256
from io import BytesIO
from json import loads
from unittest import TestCase

from test_session_wait_job import MS, ORIGIN, START, Device, S, artificial_context, wall

from openskydive.check_forward.store import fingerprint
from openskydive.session_wait.accounting import NAMES
from openskydive.session_wait.binding import bind, file_hash
from openskydive.session_wait.control import Control
from openskydive.session_wait.dispatch_proof import check_directory, release
from openskydive.session_wait.initial import Cpu
from openskydive.session_wait.links import Chain, recover, timed
from openskydive.session_wait.operations import Pins, check_attempts, inspect_operations
from openskydive.session_wait.prefix import (
    Checkpoints,
    compare_marks,
    inspect_prefix,
    read_marks,
)
from openskydive.session_wait.streams import line, pin


def digest(raw):
    return sha256(raw).hexdigest()


def edited(raw, transform):
    rows = [loads(r) for r in raw.splitlines()]
    transform(rows)
    return b"".join(map(line, rows))


def first(raw, n):
    return b"".join(raw.splitlines(keepends=True)[:n])


class Circuit:
    """A one-use sequence with an independent journal, link stream and exit marks."""

    def __init__(self, count=2):
        self.ctx = artificial_context()
        self.entry = self.ctx.opening
        self.t = 0
        self.streams = {
            k: BytesIO() for k in ("board", "checks", "journal", "links", "marks")
        }
        self.directories, self.releases = {}, []
        self.chain = Chain(
            self.entry.manifest,
            send=self.streams["links"].write,
            now=self.absolute,
            wall=lambda: wall(self.absolute()),
        )
        self.marks = Checkpoints(self.entry, self.streams["marks"].write)
        self.control = c = Control(
            self.entry,
            now=lambda: self.t,
            alive=lambda: True,
            budget=lambda: True,
            board=self.streams["board"].write,
            checks=self.streams["checks"].write,
            journal=self.streams["journal"].write,
        )
        self.row(0)
        initial = c.admit(self.cpu, lambda seconds: self.row(seconds * S), self.good)
        assert initial.reason == "joint"
        self.t += 1
        for i in range(count):
            if i:
                for _ in range(31):
                    self.row(S)
            assert c.guard("first" if not i else "register") == "admitted"
            bound = self.simulate(i, c.take())
            mark = c.ended(bound.session)
            if i < 23:
                assert c.guard("probe") == "watch"
            assert self.marks.emit(mark)
        if count == 24:
            self.t += 1
            c.finish(self.cpu)
        else:
            assert c.guard("watch", ("budget",)) == "handoff_stop"
        c.stop()
        self.capture = c.close(reaped=True, joined=True, clean=True)
        self.raw = {k: stream.getvalue() for k, stream in self.streams.items()}
        self.raw["directories"] = self.directories
        self.raw["manifest_start"] = START.isoformat()

    def cpu(self):
        return Cpu(self.t, self.t * 70, self.t * 100)

    def absolute(self):
        return self.entry.origin + self.t

    @staticmethod
    def good(samples):
        return len(samples) >= 15 and all(
            dt == S and 100 * idle >= 65 * total for dt, idle, total in samples[-15:]
        )

    def row(self, ns, busy=10.0):
        self.t += ns
        self.control.receive((busy, 100.0, 24000.0, 75.0, 30.0))

    def simulate(self, i, intent):
        raw = self.streams["journal"].getvalue()
        self.t += MS
        args = (raw, self.entry, self.chain.entries, i, self.absolute())
        self.releases.append(args)
        assert release(*args) == intent
        device = Device(self.ctx, intent, self.t)
        device.supervise()
        entry = device.directory()
        self.directories[device.name] = entry
        while device.t - self.absolute() > S:
            self.row(S, busy=55.0)
        self.row(device.t - self.absolute(), busy=55.0)
        link = self.chain.link(i, intent.previous, fingerprint(entry["receipt"]))
        return bind(self.ctx, link, intent, device.name, **entry)

    def inspect(self, count, **changes):
        return inspect_prefix(self.ctx, count, **{**self.raw, **changes})

    def whole(self):
        e = self.capture.evidence
        b, c, j = (self.raw[k] for k in ("board", "checks", "journal"))
        refs = Pins(
            pin(self.entry),
            pin(self.capture),
            pin(e.closing),
            pin(self.capture.initial),
            pin(e),
            digest(j),
            digest(b),
            digest(c),
        )
        result = inspect_operations(
            line(asdict(self.entry)), line(asdict(self.capture)), b, c, j, pins=refs
        )
        compare_marks(result, self.raw["marks"], b, c, j)
        check_attempts(result, {k: v["ticket"] for k, v in self.directories.items()})
        return result


class Links(TestCase):
    def setUp(self):
        self.root = "0" * 64
        self.file = BytesIO()
        self.time = 100
        self.utc = START
        self.chain = Chain(
            self.root,
            send=self.file.write,
            now=lambda: self.time,
            wall=lambda: self.utc,
        )

    def test_round_trip_with_independent_predecessors(self):
        a = self.chain.link(0, self.root, "1" * 64)
        self.time += 1
        b = self.chain.link(1, a.receipt, "2" * 64)
        self.assertEqual((a, b), recover(self.file.getvalue(), self.root))
        self.assertEqual(self.chain.entries, (a, b))
        self.assertEqual(self.chain.prior, b.receipt)
        self.assertEqual(self.chain.last_wall, START)
        self.assertEqual(timed(self.file.getvalue(), self.root)[1], (b, START))

    def test_reversed_utc_does_not_complete_a_link(self):
        a = self.chain.link(0, self.root, "1" * 64)
        self.time += 1
        self.utc -= timedelta(microseconds=1)
        with self.assertRaisesRegex(ValueError, "missing link UTC"):
            self.chain.link(1, a.receipt, "2" * 64)
        self.assertEqual(self.chain.entries, (a,))
        with self.assertRaisesRegex(ValueError, "missing confirmed"):
            _ = self.chain.last_wall
        with self.assertRaisesRegex(ValueError, "incomplete chain"):
            recover(self.file.getvalue(), self.root)

    def test_recovered_utc_cannot_go_back_or_lose_its_zone(self):
        a = self.chain.link(0, self.root, "1" * 64)
        self.time += 1
        self.chain.link(1, a.receipt, "2" * 64)
        for value in (
            (START - timedelta(microseconds=1)).isoformat(),
            START.replace(tzinfo=None).isoformat(),
            START.isoformat().replace("+00:00", "Z"),
        ):

            def change(rows, stamp=value):
                rows[-1][2] = stamp

            with self.assertRaises(ValueError):
                recover(edited(self.file.getvalue(), change), self.root)

    def test_reversed_clock_poisoning_retains_the_receipt_append(self):
        a = self.chain.link(0, self.root, "1" * 64)
        with self.assertRaisesRegex(ValueError, "reversed receipt clock"):
            self.chain.link(1, a.receipt, "2" * 64)
        self.assertEqual(self.chain.entries, (a,))
        self.assertEqual(len(self.file.getvalue().splitlines()), 3)
        with self.assertRaisesRegex(ValueError, "incomplete chain"):
            recover(self.file.getvalue(), self.root)
        self.time += 1
        with self.assertRaisesRegex(ValueError, "previously damaged"):
            self.chain.link(1, a.receipt, "2" * 64)

    def test_short_first_or_second_append_is_terminal(self):
        for target in ("receipt", "linked"):

            def short(raw, name=target):
                return len(raw) - int(loads(raw)[0] == name)

            chain = Chain(self.root, send=short, now=lambda: 10, wall=lambda: START)
            with self.assertRaisesRegex(ValueError, "incomplete chain"):
                chain.link(0, self.root, "1" * 64)
            self.assertFalse(chain.entries)
            with self.assertRaisesRegex(ValueError, "previously damaged"):
                chain.link(0, self.root, "1" * 64)

    def test_boolean_length_cannot_confirm_a_write(self):
        chain = Chain(
            self.root, send=lambda _: True, now=lambda: 10, wall=lambda: START
        )
        with self.assertRaises(ValueError):
            chain.link(0, self.root, "1" * 64)

    def test_duplicate_receipt_and_reused_manifest(self):
        for repeated in (self.root, "1" * 64):
            chain = Chain(
                self.root, send=self.file.write, now=lambda: 10, wall=lambda: START
            )
            first_link = chain.link(0, self.root, "1" * 64)
            with self.assertRaisesRegex(ValueError, "repeated"):
                chain.link(1, first_link.receipt, repeated)

    def test_reencoded_link_is_rejected(self):
        self.chain.link(0, self.root, "1" * 64)
        raw = self.file.getvalue()
        for buf in (raw[:-1], raw.replace(b",", b", ", 1), raw + b"\n"):
            with self.assertRaises(ValueError):
                recover(buf, self.root)

    def test_recovered_link_times_must_be_strict(self):
        a = self.chain.link(0, self.root, "1" * 64)
        self.time += 1
        self.chain.link(1, a.receipt, "2" * 64)
        raw = edited(self.file.getvalue(), lambda r: r[-1][1].update(at=100))
        with self.assertRaisesRegex(ValueError, "ambiguous chain"):
            recover(raw, self.root)


class Release(TestCase):
    def setUp(self):
        self.c = Circuit()
        self.raw, self.entry, self.links, self.i, self.at = self.c.releases[1]

    def read(self, raw):
        return release(raw, self.entry, self.links, self.i, self.at)

    def test_first_and_second_launch_match_the_independent_tickets(self):
        for args in self.c.releases:
            intent = release(*args)
            entry = self.c.directories[NAMES[intent.index]]
            self.assertEqual(entry["ticket"]["intent"], pin(intent))
            self.assertEqual(entry["ticket"]["issued"], args[-1])

    def test_tail_alone_is_insufficient(self):
        data = b"".join(self.raw.splitlines(keepends=True)[-3:])
        with self.assertRaisesRegex(ValueError, "framing"):
            self.read(data)

    def test_terminal_or_torn_suffix(self):
        with self.assertRaises(ValueError):
            self.read(self.raw[:-1])
        with self.assertRaises(ValueError):
            self.read(self.c.raw["journal"])

    def test_changed_predecessor_despite_unchanged_last_release(self):
        def changed(rows):
            rows[-4][2][1] = "7" * 64

        with self.assertRaisesRegex(ValueError, "unconfirmed predecessor"):
            self.read(edited(self.raw, changed))

    def test_previous_refusal_prohibits_later_release(self):
        def veto(rows):
            rows[-5][1] = "withheld"

        with self.assertRaisesRegex(ValueError, "positive launch"):
            self.read(edited(self.raw, veto))

    def test_renumbering_after_deletion_cannot_repair_a_missing_link(self):
        def remove(rows):
            rows.pop(-4)
            for n, row in enumerate(rows, 1):
                row[0] = n

        with self.assertRaisesRegex(ValueError, "unbound release"):
            self.read(edited(self.raw, remove))

    def test_wrong_origin_or_relative_clock(self):
        with self.assertRaisesRegex(ValueError, "late active"):
            release(self.raw, self.entry, self.links, self.i, self.at - ORIGIN)
        with self.assertRaisesRegex(ValueError, "unbound release"):
            release(
                self.raw,
                replace(self.entry, origin=ORIGIN + 1),
                self.links,
                self.i,
                self.at,
            )

    def test_positive_take_cannot_precede_its_intent_or_follow_issuance(self):
        for stamp in (self.at - ORIGIN - MS - 1, self.at - ORIGIN + 1):

            def changed(rows, t=stamp):
                rows[-1][2][1] = t

            with self.assertRaisesRegex(ValueError, "different intent"):
                self.read(edited(self.raw, changed))

    def test_reject_integer_budget_and_boolean_index(self):
        for key, value in ((0, True), (3, 1), (4, 1), (4, False)):

            def changed(rows, k=key, v=value):
                rows[-1][2][k] = v

            with self.assertRaisesRegex(ValueError, "different intent"):
                self.read(edited(self.raw, changed))

    def test_earlier_initial_decision_must_have_admitted(self):
        def changed(rows):
            next(row for row in rows if row[1] == "decision")[2][0] = "remaining"

        with self.assertRaisesRegex(ValueError, "joint admission"):
            self.read(edited(self.raw, changed))

    def test_invented_joint_marker_cannot_skip_cumulative_cpu_checks(self):
        def changed(rows):
            decision = next(i for i, r in enumerate(rows) if r[1] == "decision")
            del rows[4:decision]
            for n, row in enumerate(rows, 1):
                row[0] = n

        with self.assertRaisesRegex(ValueError, "impossible joint admission"):
            self.read(edited(self.raw, changed))

    def test_ineligible_last_interval_cannot_be_hidden_by_joint_marker(self):
        def changed(rows):
            sample = [r for r in rows if r[1] == "cpu"][-1][2]
            sample["idle"] -= 10 * S

        with self.assertRaisesRegex(ValueError, "terminal CPU intervals"):
            self.read(edited(self.raw, changed))

    def test_contradictory_sleep_marker(self):
        def changed(rows):
            rows[2][2][-1] = 1

        with self.assertRaisesRegex(ValueError, "invalid entry"):
            self.read(edited(self.raw, changed))

    def test_fresh_segment_cannot_start_at_or_before_link(self):
        at = self.links[0].at - ORIGIN + 30 * S

        def changed(rows):
            rows[-3][2][-1] = at
            rows[-2][2].update(checked=at, written=at)
            rows[-1][2][1] = at

        with self.assertRaisesRegex(ValueError, "different intent"):
            self.read(edited(self.raw, changed))

    def test_tied_take_cannot_see_a_new_row(self):
        def changed(rows):
            rows[-1][2][2] += 1

        with self.assertRaisesRegex(ValueError, "different intent"):
            self.read(edited(self.raw, changed))

    def test_claim_short_of_the_minimum_number_of_fresh_rows(self):
        def changed(rows):
            cursor = rows[-5][2][2] + 10
            rows[-3][2][2] = cursor
            rows[-2][2]["cursor"] = cursor
            rows[-1][2][2] = cursor

        with self.assertRaisesRegex(ValueError, "different intent"):
            self.read(edited(self.raw, changed))

    def test_known_empty_directory_has_no_receipt(self):
        c = self.c
        q = c.capture.evidence.intents[0]
        self.assertIsNone(check_directory(c.ctx, q, {"files": {}}, earliest=START))
        with self.assertRaisesRegex(ValueError, "missing ticket"):
            check_directory(
                c.ctx, q, {"files": {"started.json": "1" * 64}}, earliest=START
            )

    def test_unclosed_ticket_requires_the_file_hash_including_lf(self):
        c = self.c
        q = c.capture.evidence.intents[0]
        ticket = c.directories[NAMES[0]]["ticket"]
        item = {"ticket": ticket, "files": {"ticket.json": file_hash(ticket)}}
        self.assertIsNone(check_directory(c.ctx, q, item, earliest=START))
        item["files"]["ticket.json"] = fingerprint(ticket)
        with self.assertRaisesRegex(ValueError, "directory ticket"):
            check_directory(c.ctx, q, item, earliest=START)

    def test_start_one_microsecond_after_the_implied_issue(self):
        c = self.c
        q = c.capture.evidence.intents[0]
        entry = c.directories[NAMES[0]]
        at = wall(entry["ticket"]["issued"])
        entry["receipt"]["start"] = (at + timedelta(microseconds=1)).isoformat()
        with self.assertRaisesRegex(ValueError, "issuance clock"):
            check_directory(c.ctx, q, entry, earliest=START)

    def test_second_ticket_earlier_than_last_bound(self):
        c = self.c
        q = c.capture.evidence.intents[1]
        entry = c.directories[NAMES[1]]
        earliest = wall(entry["ticket"]["issued"]) + timedelta(microseconds=1)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            check_directory(c.ctx, q, entry, earliest=earliest)

    def test_link_demands_an_actual_receipt(self):
        c = self.c
        q = c.capture.evidence.intents[0]
        item = c.directories[NAMES[0]].copy()
        del item["receipt"]
        with self.assertRaisesRegex(ValueError, "linked receipt"):
            check_directory(c.ctx, q, item, earliest=START, linked=START)

    def test_full_directory_cannot_omit_link_utc(self):
        c = self.c
        q = c.capture.evidence.intents[0]
        with self.assertRaisesRegex(ValueError, "UTC drain"):
            check_directory(c.ctx, q, c.directories[NAMES[0]], earliest=START)

    def test_rehashed_receipt_must_bind_both_utc_limits(self):
        c = self.c
        q = c.capture.evidence.intents[0]
        item = c.directories[NAMES[0]]
        issued = wall(item["ticket"]["issued"])
        early = issued - timedelta(microseconds=1)
        final = issued + timedelta(seconds=40)
        for zero, closed, end in (
            (early, issued, issued),
            (issued, early, issued),
            (final, final, final),
            (issued, final, issued),
        ):
            item["receipt"].update(
                drained_utc=zero.isoformat(),
                closed_utc=closed.isoformat(),
                end=end.isoformat(),
            )
            item["files"]["receipt.json"] = file_hash(item["receipt"])
            with self.assertRaisesRegex(ValueError, "UTC drain"):
                check_directory(c.ctx, q, item, earliest=START, linked=final)


class Prefix(TestCase):
    def test_link_utc_must_follow_receipt_and_precede_hard_deadline(self):
        c = Circuit()
        issued = wall(c.releases[0][-1])
        cutoff = issued + timedelta(seconds=45)
        for instant in (issued, cutoff):

            def change(rows, stamp=instant):
                rows[1][2] = stamp.isoformat()

            with self.assertRaisesRegex(ValueError, "UTC drain"):
                c.inspect(1, links=edited(c.raw["links"], change))

    def test_next_issuance_cannot_overlap_the_previous_durable_append(self):
        c = Circuit()
        issued = wall(c.releases[1][-1])

        def change(rows):
            rows[1][2] = (issued + timedelta(microseconds=1)).isoformat()

        with self.assertRaisesRegex(ValueError, "overlapping or early"):
            c.inspect(2, links=edited(c.raw["links"], change))

    def test_first_ticket_cannot_predate_the_manifest(self):
        c = Circuit()
        later = wall(c.releases[0][-1]) + timedelta(microseconds=1)
        with self.assertRaisesRegex(ValueError, "overlapping or early"):
            c.inspect(1, manifest_start=later.isoformat())

    def test_two_closed_sessions_and_one_wait(self):
        c = Circuit()
        result = c.inspect(2)
        self.assertEqual(len(result.closed), 2)
        self.assertEqual(len(result.accepted), 1)
        self.assertEqual(result.waiting_ns, 31 * S)
        self.assertEqual(result.accepted[0].qualifying_span_ns, 30 * S)
        self.assertEqual(result.through, result.closed[-1].session.sealed)
        self.assertEqual(c.whole().account.outcome, "handoff_stop")
        self.assertFalse(hasattr(result, "not_launched"))
        self.assertFalse(hasattr(result, "complete"))

    def test_every_session_is_bound_without_inferring_success_from_prefix(self):
        c = Circuit(24)
        whole = c.whole()
        result = c.inspect(24)
        self.assertEqual(whole.account.outcome, "finish")
        self.assertEqual(tuple(b.session.name for b in result.closed), NAMES)
        self.assertEqual(result.waiting_ns, 23 * 31 * S)
        self.assertEqual(result.accepted, whole.account.durations.waits)
        self.assertEqual(
            tuple(b.session for b in result.closed), c.capture.evidence.sessions
        )
        self.assertFalse(hasattr(result, "complete"))

    def test_unknown_or_zero_length_is_not_a_prefix(self):
        c = Circuit()
        for count in (True, 0, -1, 3, 25):
            with self.assertRaises(ValueError):
                c.inspect(count)

    def test_no_fabricated_stop_or_resume_when_records_end_at_exit(self):
        c = Circuit()
        last = loads(c.raw["marks"].splitlines()[0])[2]
        result = c.inspect(
            1,
            board=first(c.raw["board"], last["check"]["cursor"]),
            checks=first(c.raw["checks"], last["check"]["serial"]),
            journal=first(c.raw["journal"], last["operations"]),
            links=first(c.raw["links"], 2),
            marks=first(c.raw["marks"], 1),
            directories={NAMES[0]: c.directories[NAMES[0]]},
        )
        self.assertEqual(len(result.closed), 1)
        self.assertEqual(result.waiting_ns, 0)
        self.assertFalse(result.accepted)

    def test_later_torn_checkpoint_cannot_destroy_an_earlier_closed_prefix(self):
        c = Circuit()
        torn = c.raw["marks"][:-1]
        self.assertEqual(len(c.inspect(1, marks=torn).closed), 1)
        with self.assertRaises(ValueError):
            c.inspect(2, marks=torn)

    def test_later_torn_receipt_link_does_not_authorize_the_next_position(self):
        c = Circuit()
        damaged = first(c.raw["links"], 3)
        self.assertEqual(len(c.inspect(1, links=damaged).closed), 1)
        with self.assertRaises(ValueError):
            c.inspect(2, links=damaged)

    def test_row_tied_with_last_exit_cannot_be_omitted(self):
        c = Circuit()
        guard = loads(c.raw["marks"].splitlines()[0])[2]["check"]

        def tie(rows):
            rows[guard["cursor"]]["at"] = guard["at"]

        with self.assertRaisesRegex(ValueError, "ambiguous visibility"):
            c.inspect(1, board=edited(c.raw["board"], tie))

    def test_incremental_digests_reject_replacement_in_each_stream(self):
        c = Circuit()
        for kind in ("board", "checks", "journal"):
            with self.assertRaisesRegex(ValueError, "changed checkpoint prefix"):
                c.inspect(2, **{kind: b" " + c.raw[kind]})

    def test_linking_to_an_unrelated_first_checkpoint(self):
        c = Circuit()

        def change(rows):
            rows[1][1] = pin(c.entry)

        with self.assertRaisesRegex(ValueError, "unbound exit"):
            c.inspect(2, marks=edited(c.raw["marks"], change))

    def test_forged_cpu_reading_inside_an_otherwise_valid_first_checkpoint(self):
        c = Circuit()

        def change(rows):
            rows[0][2]["initial"]["steps"][0]["sample"]["idle"] -= 1

        with self.assertRaisesRegex(ValueError, "CPU sample"):
            c.inspect(1, marks=edited(c.raw["marks"], change))

    def test_recomputed_operation_digest_does_not_authorize_an_early_child(self):
        c = Circuit()
        mark = loads(c.raw["marks"].splitlines()[0])
        n = mark[2]["operations"]
        created = mark[2]["session"]["created"]

        def change(rows):
            assert rows[n - 2][1] == "take"
            rows[n - 2][2][1] = created + 1

        journal = edited(c.raw["journal"], change)
        mark[2]["journal"] = digest(first(journal, n))
        with self.assertRaisesRegex(ValueError, "missing child release"):
            c.inspect(1, journal=journal, marks=line(mark))

    def test_first_ready_cursor_is_reconstructed_from_actual_rows(self):
        c = Circuit()

        def change(rows):
            steps = rows[1][2]["handoff"]["decisions"]
            steps[-1]["first_ready"] -= 1

        with self.assertRaisesRegex(ValueError, "different decision"):
            c.inspect(2, marks=edited(c.raw["marks"], change))

    def test_independent_directory_identity_still_required(self):
        c = Circuit()
        c.directories[NAMES[1]]["files"]["events.json"] = "7" * 64
        with self.assertRaisesRegex(ValueError, "changed child inventory"):
            c.inspect(2)
        self.assertEqual(len(c.inspect(1).closed), 1)

    def test_missing_last_checkpoint_fails_complete_comparison(self):
        c = Circuit()
        b, g, j = (c.raw[k] for k in ("board", "checks", "journal"))
        with self.assertRaisesRegex(ValueError, "different exit"):
            compare_marks(c.whole(), first(c.raw["marks"], 1), b, g, j)

    def test_checkpoint_short_write_blocks_every_later_attempt(self):
        c = Circuit()
        marks = read_marks(
            c.entry, *(c.raw[k] for k in ("marks", "board", "checks", "journal"))
        )
        sink = Checkpoints(c.entry, lambda raw: len(raw) - 1)
        with self.assertRaisesRegex(ValueError, "partial checkpoint"):
            sink.emit(marks[0])
        with self.assertRaisesRegex(ValueError, "unconfirmed exit"):
            sink.emit(marks[1])
