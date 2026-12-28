"""Artificial directory, time, process, and series records. No host observations."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from io import BytesIO
from unittest import TestCase

from openskydive.check_forward.store import fingerprint, stable
from openskydive.session_wait.accounting import Evidence
from openskydive.session_wait.binding import (
    Context,
    Link,
    bind,
    custody,
    file_hash,
    series_exit,
)
from openskydive.session_wait.finalize import WorkerSummary
from openskydive.session_wait.initial import Cpu, Initial, Iteration
from openskydive.session_wait.interval import Boundary, Guard, Interval, Row
from openskydive.session_wait.review import Intent
from openskydive.session_wait.streams import (
    PLAN,
    Check,
    Closing,
    Opening,
    Recorder,
    Sample,
    pin,
)

S = 10**9
ORIGIN = 111 * S
ARMS = "FCFCCFFCCFCFFCFCCFFCCFCF"
BASE = datetime(2026, 1, 1, tzinfo=UTC)


def when(seconds):
    return (BASE + timedelta(seconds=seconds)).isoformat()


def digest(data):
    return sha256(data).hexdigest()


def context():
    return Context(
        Opening("a" * 64, ORIGIN, 2600 * S),
        "b" * 64,
        8,
        "c" * 40,
        "d" * 64,
        when(0),
        when(2900),
    )


def point(at, total, active, ticks):
    return {
        "before": at,
        "after": at + 1,
        "total": total,
        "active": active,
        "terminated": 0,
        "user": ticks * 10,
        "kernel": ticks,
        "faults": 9,
    }


class Child:
    """One synthetic raw receipt with its two distinct kinds of digest."""

    def __init__(self, intent=None, t=30):
        self.context = c = context()
        self.intent = q = intent or Intent(
            0, c.opening.manifest, 31, t * S + 1, t * S + 2
        )
        i = q.index
        self.name = name = f"P{i // 2 + 1:02d}{ARMS[i]}"
        a = ORIGIN + t * S
        z = a + 12 * S
        stop = when(t + 45)
        self.ticket = {
            "stage": "wait01.collect.v1",
            "study": "wait01",
            "schedule": PLAN,
            "scope": "owned_headless_relay_cpu",
            "booking": c.booking,
            "manifest": c.opening.manifest,
            "opening": pin(c.opening),
            "revision": c.revision,
            "edge": "159.0.4402.78",
            "runtime": c.runtime,
            "parent": c.parent,
            "prior": q.previous,
            "intent": pin(q),
            "index": i,
            "name": name,
            "issued": a + 3,
            "stop": stop,
        }
        ticket = fingerprint(self.ticket)
        match = {
            "pid": 300 + i,
            "parent": c.parent,
            "created_ticks": 10000 + i,
            "runtime": c.runtime,
            "ticket": ticket,
        }
        self.started = {**match, "at": a + 12}
        self.clock = {**match, "t0": a + 2 * S, "name": name}
        self.seal = {
            "ticket": ticket,
            "complete": True,
            "cuda_initialized": False,
            "at": z + S // 10,
        }
        terminal = point(z + 4 * S // 10, 7, 0, 100)
        self.receipt = {
            "pid": match["pid"],
            "created_ticks": match["created_ticks"],
            "index": i,
            "name": name,
            "ticket": ticket,
            "start": when(t),
            "end": when(t + 12.5),
            "stop": stop,
            "t0": self.clock["t0"],
            "directory_at": a + 4,
            "ticket_at": a + 5,
            "created": a + 6,
            "suspended": a + 7,
            "assigned": a + 8,
            "initial": point(a + 9, 1, 1, 0),
            "resumed": a + 11,
            "exited": z + 2 * S // 10,
            "samples": [point(a + 2 * S, 5, 4, 30), point(z, 7, 3, 90)],
            "drain": [point(z + 3 * S // 10, 7, 1, 99), terminal],
            "final": terminal.copy(),
            "closed_at": z + 45 * S // 100,
            "checked": z + S // 2,
            "status": 0,
            "member": True,
            "limits": 0x2000,
            "forced_exit": False,
            "closed": True,
        }
        self.at = z + 6 * S // 10
        self.refresh()

    def refresh(self):
        files = {
            "clock.json": file_hash(self.clock),
            "events.json": digest(b"example events"),
            "evidence.json": digest(b"example evidence"),
        }
        self.seal["files"] = dict(files)
        files.update(
            {
                "ticket.json": file_hash(self.ticket),
                "console.log": digest(b""),
                "started.json": file_hash(self.started),
                "sealed.json": file_hash(self.seal),
            }
        )
        self.receipt["files"] = dict(files)
        self.receipt["sealed"] = files["sealed.json"]
        files["receipt.json"] = file_hash(self.receipt)
        self.files = files
        self.link = Link(
            self.intent.index, self.intent.previous, fingerprint(self.receipt), self.at
        )

    def parts(self):
        return {
            k: getattr(self, k)
            for k in ("ticket", "started", "clock", "seal", "receipt", "files")
        }

    def inspect(self):
        return bind(self.context, self.link, self.intent, self.name, **self.parts())


class PrivateReceipt(TestCase):
    def test_relative_clock_and_real_accounting_units(self):
        c = Child()
        result = c.inspect()
        s = result.session
        self.assertEqual(s.created, 30 * S + 6)
        self.assertEqual(result.creation_returned, 30 * S + 7)
        self.assertEqual(s.resumed, 30 * S + 11)
        self.assertEqual(s.exited, 42 * S + S // 5)
        self.assertEqual(s.drained, 42 * S + 4 * S // 10 + 1)
        self.assertEqual(s.closed, 42 * S + 45 * S // 100)
        self.assertEqual(s.sealed, 42 * S + 6 * S // 10)
        self.assertEqual(s.receipt, digest(stable(c.receipt)))
        self.assertEqual(c.files["receipt.json"], digest(stable(c.receipt) + b"\n"))
        self.assertNotEqual(c.files["receipt.json"], s.receipt)
        self.assertEqual((result.cpu_ns, result.lifetime_cpu_ns), (66000, 110000))
        self.assertTrue(result.endpoints_ok)
        self.assertEqual(result.endpoint_errors_ns, ((0, 1), (0, 1)))

    def test_endpoint_outside_gate_keeps_process_facts(self):
        for delta in (-5_000_001, -5_000_000, 4_999_999, 5_000_000):
            c = Child()
            sample = c.receipt["samples"][1]
            for k in ("before", "after"):
                sample[k] += delta
            c.refresh()
            result = c.inspect()
            self.assertEqual(result.endpoints_ok, -5_000_000 <= delta <= 4_999_999)
            self.assertEqual(result.session.name, "P01F")

    def test_foreign_ticket_even_if_every_copy_rehashed(self):
        for fields in (
            {"study": "force01"},
            {"stage": "force01.collect.v1"},
            {"schedule": "b" * 64},
            {"revision": "e" * 40},
            {"scope": "other"},
            {"edge": "other"},
            {"runtime": "e" * 64},
            {"parent": True},
            {"prior": "b" * 64},
            {"manifest": "b" * 64},
            {"opening": "e" * 64},
            {"intent": "e" * 64},
            {"booking": "d" * 64},
            {"index": False},
            {"name": "P01C"},
            {"issued": ORIGIN + 30 * S + 1},
            {"unapproved": 0},
        ):
            c = Child()
            c.ticket.update(fields)
            for data in (c.started, c.clock, c.seal, c.receipt):
                data["ticket"] = fingerprint(c.ticket)
            c.refresh()
            with self.assertRaises(ValueError):
                c.inspect()

    def test_identity_and_cuda_mismatch(self):
        for part, fields in (
            ("started", {"parent": 9}),
            ("started", {"pid": 3}),
            ("clock", {"created_ticks": 4}),
            ("clock", {"t0": 3}),
            ("receipt", {"index": False}),
            ("receipt", {"status": False}),
            ("receipt", {"failure": ""}),
            ("seal", {"failure": ""}),
            ("seal", {"complete": 1}),
            ("seal", {"cuda_initialized": True}),
        ):
            c = Child()
            getattr(c, part).update(fields)
            c.refresh()
            with self.assertRaises(ValueError):
                c.inspect()

    def test_job_ownership_and_natural_exit(self):
        for fields in (
            {"member": False},
            {"closed": False},
            {"forced_exit": True},
            {"limits": 0x2001},
            {"status": 1},
            {"drain": []},
        ):
            c = Child()
            c.receipt.update(fields)
            c.refresh()
            with self.assertRaises(ValueError):
                c.inspect()

    def test_false_zero_and_regressed_accounting(self):
        for item, fields in (
            ("initial", {"kernel": 1}),
            ("initial", {"total": 2}),
            ("first", {"active": 0}),
            ("first", {"terminated": 1}),
            ("last", {"total": 4}),
            ("last", {"user": 1}),
            ("last", {"faults": True}),
            ("draining", {"active": 0}),
            ("draining", {"active": 7}),
            ("final", {"active": 1}),
            ("final", {"terminated": 1}),
        ):
            c = Child()
            r = c.receipt
            items = {
                "initial": r["initial"],
                "first": r["samples"][0],
                "last": r["samples"][1],
                "draining": r["drain"][0],
                "final": r["final"],
            }
            items[item].update(fields)
            r["drain"][-1] = dict(r["final"])
            c.refresh()
            with self.assertRaises(ValueError):
                c.inspect()

    def test_directory_receipt_and_close_order(self):
        for key in (
            "directory_at",
            "ticket_at",
            "created",
            "suspended",
            "assigned",
            "resumed",
            "exited",
            "closed_at",
            "checked",
        ):
            c = Child()
            c.receipt[key] = ORIGIN
            c.refresh()
            with self.assertRaises(ValueError):
                c.inspect()
        c = Child()
        c.link = replace(c.link, at=c.receipt["checked"] - 1)
        with self.assertRaises(ValueError):
            c.inspect()

    def test_utc_ties_with_stop_and_reversed_or_lengthened_lifetime(self):
        for fields in (
            {"start": when(29)},
            {"end": when(75)},
            {"end": when(29)},
            {"stop": when(76)},
            {"start": "2026-01-01T00:00:30"},
        ):
            c = Child()
            c.receipt.update(fields)
            c.refresh()
            with self.assertRaises(ValueError):
                c.inspect()

    def test_changed_bytes_extra_or_missing_file(self):
        for key in tuple(Child().files):
            for omit in (False, True):
                c = Child()
                if omit:
                    del c.files[key]
                else:
                    c.files[key] = "e" * 64
                with self.assertRaises(ValueError):
                    c.inspect()
        c = Child()
        c.files["unused"] = "f" * 64
        with self.assertRaises(ValueError):
            c.inspect()

    def test_chain_and_receipt_hashes_are_distinct(self):
        c = Child()
        c.link = replace(c.link, receipt=c.files["receipt.json"])
        with self.assertRaises(ValueError):
            c.inspect()

    def test_deadline_rejects_tied_intent(self):
        c = Child()
        c.context = replace(
            c.context, opening=replace(c.context.opening, before=c.intent.written)
        )
        c.ticket["opening"] = pin(c.context.opening)
        c.refresh()
        with self.assertRaisesRegex(ValueError, "unregistered ticket"):
            c.inspect()

    def test_outer_budget_and_communication_reserve(self):
        c = context()
        for duration in (2699, 2941):
            with self.assertRaises(ValueError):
                replace(c, stop=when(duration))
        with self.assertRaises(ValueError):
            replace(c, opening=replace(c.opening, before=2655 * S + 1))
        child = Child()
        child.link = replace(child.link, at=child.ticket["issued"] + 45 * S)
        with self.assertRaisesRegex(ValueError, "closure or append"):
            child.inspect()

    def test_job_cannot_use_reserved_shutdown_time_for_drain(self):
        c = Child()
        t = c.ticket["issued"] + 40 * S
        zero = c.receipt["final"]
        zero.update(before=t - 1, after=t)
        c.receipt["drain"][-1] = dict(zero)
        c.receipt.update(closed_at=t + 1, checked=t + 2)
        c.at = t + 3
        c.refresh()
        with self.assertRaisesRegex(ValueError, "closure or append"):
            c.inspect()


class Batch:
    """Synthetic sessions interleaved with the actual sequential decision code."""

    def __init__(self, count, stop=None, *, tail=None):
        self.context = context()
        self.opening = self.context.opening
        self.samples, self.checks = BytesIO(), BytesIO()
        self.board = Recorder("board", self.samples.write)
        self.guards = Recorder("checks", self.checks.write)
        self.rows = []
        self.intents, self.sessions, self.traces = [], [], []
        self.links, self.directories = [], {}
        self.row(0)
        entries = []
        for t in range(1, 31):
            current = Cpu(t * S, t * 65, t * 100)
            entries.append(Iteration(t, (t - 1) * S, t, True, current, t))
            self.row(t)
            self.guard(t * S, "cold", t, cpu=(S, 65, 100))
        t = 30
        self.initial = Initial(
            pin(self.opening), Cpu(0, 0, 0), tuple(entries), "joint", t * S, t + 1
        )
        self.guard(
            t * S + 1, "first", 0, written=t * S + 2, old_ns=t * S, old_pass=True
        )
        self.intent(0, self.opening.manifest, t)
        outcome = "child_incomplete"
        for i in range(count):
            c = Child(self.intents[-1], t)
            self.directories[c.name] = c.parts()
            self.sessions.append(c.inspect().session)
            self.links.append(c.link)
            for sec in range(t + 1, t + 14):
                self.row(sec)
            t += 13
            self.guard(
                t * S, "exit", i, old_ns=t * S, old_pass=True, previous=c.link.receipt
            )
            if i == 23:
                self.guard(t * S + 1, "finish", 0, cpu=((t - 30) * S, 7, 10))
                outcome = "finish"
                break
            failed = stop if i + 1 == count else None
            t = self.handoff(i + 1, t, c.link.receipt, failed)
            if failed:
                outcome = "handoff_stop"
        if tail == "late_health":
            self.row(t + 1, healthy=False)
            self.row(t + 2)
            t += 2
        elif tail == "stale":
            t += 4
        elif tail == "gap":
            self.row(t + 4)
            t += 4
        elif tail == "drain":
            self.row(t + 1, healthy=False)
        closing = Closing(
            pin(self.opening),
            self.board.close(),
            self.guards.close(),
            outcome,
            t * S + 10,
            (t + int(tail == "drain")) * S + 20,
            True,
            True,
            True,
            True,
        )
        self.proof = Evidence(
            closing, tuple(self.intents), tuple(self.sessions), tuple(self.traces)
        )
        self.observed = {
            name: dict(parts["files"]) for name, parts in self.directories.items()
        }

    def row(self, t, healthy=True):
        k = len(self.rows) + 1
        self.board.append(
            Sample(k, t * S, 8.0, 1024.0, 22000.0, 50.0 if healthy else 85.0, 8.0)
        )
        self.rows.append(Row(t * S, k, True, True, healthy))
        return self.rows[-1]

    def guard(self, at, phase, index, **fields):
        self.guards.append(
            Check(self.guards.count + 1, at, len(self.rows), phase, index, **fields)
        )

    def intent(self, i, prior, t):
        self.intents.append(Intent(i, prior, len(self.rows), t * S + 1, t * S + 2))

    def handoff(self, i, t, prior, failed):
        b = Boundary(i, prior, t * S, len(self.rows), self.opening.before)
        wait = Interval(b, tuple(self.rows))
        self.guard(t * S + 1, "probe", i, old_ns=t * S, old_pass=True)
        wait.observe(Guard(t * S + 1, len(self.rows)))
        if failed == "health":
            t += 1
            wait.observe(self.row(t, healthy=False))
        else:
            for j in range(1, 32):
                wait.observe(self.row(t + j))
            t += 31
            written = t * S + 2 + (3 * S if failed == "late" else 0)
            self.guard(t * S + 1, "register", i, written=written)
            wait.observe(Guard(t * S + 1, len(self.rows), True, (), written))
            self.intents.append(Intent(i, prior, len(self.rows), t * S + 1, written))
            if failed == "late":
                t += 3
        self.traces.append(wait.finish())
        return t

    def args(self):
        op, end, sealed = pin(self.opening), pin(self.proof.closing), pin(self.proof)
        links = tuple(self.links)
        record = series_exit(
            self.context, op, end, sealed, links, self.observed, pin(self.initial)
        )
        complete = self.proof.closing.outcome == "finish"
        worker = WorkerSummary(
            () if complete else ("collect",),
            True,
            True,
            file_hash(record),
            0 if complete else 1,
        )
        return {
            "opened": op,
            "closed": end,
            "sealed": sealed,
            "initial": self.initial,
            "loop_pin": pin(self.initial),
            "links": links,
            "inventories": self.observed,
            "directories": self.directories,
            "worker": worker,
            "supervised": True,
        }

    def result(self, **changes):
        return custody(
            self.context,
            self.proof,
            self.samples.getvalue(),
            self.checks.getvalue(),
            **(self.args() | changes),
        )


class NoChild(Batch):
    """An uninterrupted row stream does not imply continuous initial checks."""

    def __init__(self, count, decision):
        self.context = context()
        self.opening = self.context.opening
        self.samples, self.checks = BytesIO(), BytesIO()
        self.board = Recorder("board", self.samples.write)
        self.guards = Recorder("checks", self.checks.write)
        self.rows, self.links = [], []
        self.observed, self.directories = {}, {}
        self.row(0)
        steps = []
        for t in range(1, decision // S + 1):
            self.row(t)
            if t <= count:
                steps.append(
                    Iteration(t, (t - 1) * S, t, True, Cpu(t * S, 64 * t, 100 * t), t)
                )
                self.guard(t * S, "cold", t, cpu=(S, 64, 100))
        if count != 180:
            steps.append(
                Iteration(count + 1, decision, len(self.rows), False, None, None)
            )
        self.initial = Initial(
            pin(self.opening),
            Cpu(0, 0, 0),
            tuple(steps),
            "remaining" if count != 180 else "exhausted",
            decision,
            len(self.rows),
        )
        close = Closing(
            pin(self.opening),
            self.board.close(),
            self.guards.close(),
            "cold_limit",
            decision + 10,
            decision + 20,
            True,
            True,
            True,
            True,
        )
        self.proof = Evidence(close, (), (), ())


class SeriesCustody(TestCase):
    def test_all_receipts_fixed_and_lifetime_cpu_remain_separate(self):
        account, evidence = Batch(24).result()
        self.assertTrue(evidence.complete)
        self.assertEqual(len(evidence.closed), 24)
        self.assertFalse(evidence.not_launched or evidence.unconfirmed)
        self.assertEqual(sum(r.cpu_ns for r in evidence.closed), 24 * 66000)
        self.assertEqual(sum(r.lifetime_cpu_ns for r in evidence.closed), 24 * 110000)
        self.assertEqual(account.durations.waiting_ns, 23 * (31 * S + 2))
        self.assertEqual(account.durations.elapsed_ns, 1055 * S + 20)
        self.assertEqual([s.to_create_ns for s in account.starts], [4] * 24)

    def test_missing_first_child_remains_unknown_despite_empty_inventory(self):
        account, status = Batch(0).result()
        self.assertEqual(account.outcome, "child_incomplete")
        self.assertEqual(status.unconfirmed, ("P01F",))
        self.assertEqual(len(status.not_launched), 23)
        self.assertFalse(status.complete or status.closed)

    def test_partial_directory_is_not_a_complete_child(self):
        b = Batch(1)
        b.observed["P01C"] = {"ticket.json": "c" * 64}
        b.directories["P01C"] = {"files": dict(b.observed["P01C"])}
        _, status = b.result()
        self.assertEqual(len(status.closed), 1)
        self.assertEqual(status.unconfirmed, ("P01C",))
        self.assertEqual(len(status.not_launched), 22)
        self.assertFalse(status.complete)

    def test_stop_before_registration_and_after_append_have_different_tails(self):
        for stop, unknown, absent in (("health", (), 23), ("late", ("P01C",), 22)):
            account, status = Batch(1, stop).result()
            self.assertEqual(account.outcome, "handoff_stop")
            self.assertEqual(status.unconfirmed, unknown)
            self.assertEqual(len(status.not_launched), absent)
            self.assertFalse(status.complete)

    def test_late_registration_forbids_even_an_empty_directory(self):
        b = Batch(1, "late")
        b.observed["P01C"] = {}
        b.directories["P01C"] = {"files": {}}
        with self.assertRaisesRegex(ValueError, "session directory"):
            b.result()

    def test_untrusted_exit_never_proves_absence(self):
        b = Batch(1, "health")
        worker = b.args()["worker"]
        for fields in (
            {"exit_code": None},
            {"exit_code": 0},
            {"exit_code": 2},
            {"failed": ("collect", "seal")},
            {"interpreter_matches": False},
            {"exit_matches": False},
            {"series_exit": "d" * 64},
        ):
            _, status = b.result(worker=replace(worker, **fields))
            self.assertFalse(status.not_launched or status.complete)
            self.assertEqual(len(status.unconfirmed), 23)
        _, status = b.result(supervised=False)
        self.assertFalse(status.not_launched or status.complete)
        self.assertEqual(len(status.unconfirmed), 23)

    def test_untrusted_complete_series_stays_ineligible(self):
        b = Batch(24)
        _, status = b.result(supervised=False)
        self.assertEqual(len(status.closed), 24)
        self.assertFalse(status.complete)

    def test_inventory_loss_and_unplanned_directories_are_rejected(self):
        for which in ("missing", "extra", "changed"):
            b = Batch(1)
            if which == "missing":
                del b.directories["P01F"]
            if which == "extra":
                b.directories["P02F"] = {"files": {}}
                b.observed["P02F"] = {}
            if which == "changed":
                b.observed["P01F"]["clock.json"] = "d" * 64
            with self.assertRaisesRegex(ValueError, "session directory"):
                b.result()

    def test_reordered_or_broken_chain_leaves_earlier_receipt_checkable(self):
        b = Batch(2)
        for links in (
            tuple(reversed(b.links)),
            (b.links[0], replace(b.links[1], prior="b" * 64)),
            (b.links[0],),
        ):
            with self.assertRaises(ValueError):
                b.result(links=links)
        early = bind(
            b.context, b.links[0], b.intents[0], "P01F", **b.directories["P01F"]
        )
        self.assertEqual(early.session, b.sessions[0])
        self.assertFalse(hasattr(early, "not_launched"))

    def test_resealed_receiver_time_disagrees_with_earlier_job(self):
        b = Batch(1)
        old = b.sessions[0]
        b.proof = replace(b.proof, sessions=(replace(old, created=old.created + 1),))
        with self.assertRaisesRegex(ValueError, "independent process"):
            b.result()

    def test_modified_opening_or_ledger_digest(self):
        b = Batch(1)
        for k in ("opened", "closed", "sealed", "loop_pin"):
            with self.assertRaises(ValueError):
                b.result(**{k: "e" * 64})

    def test_real_loop_evidence_for_both_initial_limit_paths(self):
        for count, at in ((179, 179 * S + 1), (180, 180 * S)):
            account, facts = NoChild(count, at).result()
            self.assertEqual(account.outcome, "cold_limit")
            self.assertEqual(facts.initial.checks, count)
            self.assertTrue(facts.monitor_covered)
            self.assertEqual(len(facts.not_launched), 24)
            self.assertFalse(facts.complete or facts.closed or facts.unconfirmed)

    def test_delayed_stop_alone_cannot_prove_initial_timeout(self):
        account, facts = NoChild(30, 180 * S).result()
        self.assertEqual(account.outcome, "cold_limit")
        self.assertEqual(facts.initial.max_check_gap, 150 * S)
        self.assertFalse(facts.monitor_covered or facts.not_launched or facts.complete)
        self.assertEqual(len(facts.unconfirmed), 24)

    def test_last_failure_does_not_erase_closed_receipts(self):
        for tail in ("late_health", "stale", "gap"):
            account, facts = Batch(24, tail=tail).result()
            self.assertEqual(account.outcome, "finish")
            self.assertEqual(len(facts.closed), 24)
            self.assertIsNotNone(facts.initial.first_fatal)
            self.assertFalse(facts.monitor_covered or facts.complete)

    def test_gap_while_pending_child_removes_proof_of_absence(self):
        for tail in ("late_health", "stale", "gap"):
            _, facts = Batch(1, tail=tail).result()
            self.assertFalse(facts.monitor_covered or facts.not_launched)
            self.assertEqual(len(facts.unconfirmed), 23)

    def test_final_drain_does_not_enter_earlier_decisions(self):
        _, facts = Batch(24, tail="drain").result()
        self.assertTrue(facts.complete and facts.monitor_covered)
        self.assertIsNone(facts.initial.first_fatal)
        self.assertEqual(facts.initial.received, facts.initial.visible_at_stop + 1)

    def test_undeclared_partial_file_does_not_prove_unlaunched_tail(self):
        b = Batch(0)
        b.observed["P01F"] = {"unlisted": "c" * 64}
        b.directories["P01F"] = {"files": dict(b.observed["P01F"])}
        with self.assertRaisesRegex(ValueError, "session directory"):
            b.result()
