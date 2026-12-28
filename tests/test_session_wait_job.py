"""Artificial Job adapter, exact clocks and in-memory receipts. No OS calls."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
from unittest import TestCase

from openskydive.check_forward.chain import drained
from openskydive.check_forward.cost import cpu
from openskydive.check_forward.store import fingerprint
from openskydive.session_wait.accounting import NAMES
from openskydive.session_wait.authorization import BEFORE, issue
from openskydive.session_wait.binding import Context, Link, bind, file_hash
from openskydive.session_wait.review import Intent
from openskydive.session_wait.session_job import run_owned
from openskydive.session_wait.streams import Opening

S = 10**9
MS = S // 1000
ORIGIN = 700 * S
START = datetime(2001, 1, 1, tzinfo=UTC)


def wall(at):
    return START + timedelta(microseconds=(at - ORIGIN) // 1000)


def artificial_context():
    return Context(
        Opening("a" * 64, ORIGIN, BEFORE),
        "b" * 64,
        80,
        "c" * 40,
        "d" * 64,
        START.isoformat(),
        (START + timedelta(seconds=2940)).isoformat(),
    )


class Device:
    """A synthetic root, one child and one later descendant, all on integer time."""

    def __init__(self, ctx=None, intent=None, at=31 * S):
        self.ctx = ctx or artificial_context()
        self.intent = q = intent or Intent(0, self.ctx.opening.manifest, 31, at, at)
        self.name = NAMES[q.index]
        self.a = a = self.ctx.opening.origin + at
        self.ticket = issue(self.ctx, q, self.name, a, wall(a))
        self.receipt = {
            "name": self.name,
            "index": q.index,
            "directory_at": a + 1,
            "ticket_at": a + 2,
            "start": wall(a).isoformat(),
            "stop": self.ticket["stop"],
            "ticket": fingerprint(self.ticket),
        }
        self.t = a + 3
        self.t0 = a + 2 * S
        self.published = a + S // 2
        self.exited = a + 12 * S + 250 * MS
        self.zero = self.exited + 20 * MS
        self.health_end = a + 60 * S
        self.root_id = 100 + q.index
        self.ticks = 10_000 + q.index
        self.code = 0
        self.resumes = 1
        self.delay = self.close_delay = self.oversleep = 0
        self.shift = timedelta()
        self.has_process = self.attached = self.resumed = self.killed = False
        self.changes = {}
        self.events = []
        self.fail = set()

    def event(self, key):
        self.events.append(key)
        if key in self.fail:
            raise OSError(key)

    def now(self):
        return self.t

    def wall(self):
        return wall(self.t) + self.shift

    def healthy(self):
        return self.t < self.health_end

    def start(self):
        self.event("open")
        self.t += self.delay

    def create(self):
        self.event("create")
        self.has_process = True
        self.t += 2 * MS
        return self.root_id

    def attach(self):
        self.event("attach")
        self.attached = True
        self.t += MS

    def creation_ticks(self):
        self.event("ticks")
        return self.ticks

    def resume(self):
        assert self.attached and not self.resumed
        self.event("resume")
        self.resumed = True
        self.t += MS
        return self.resumes

    def identity(self):
        return {
            "ticket": fingerprint(self.ticket),
            "parent": self.ctx.parent,
            "pid": self.root_id,
            "created_ticks": self.ticks,
            "runtime": self.ctx.runtime,
        }

    def anchor(self):
        self.event("anchor")
        if self.t < self.published:
            return None
        return {**self.identity(), "name": self.name, "t0": self.t0, **self.changes}

    def account(self):
        assert self.attached
        self.event("account")
        if not self.resumed:
            total, active, used = 1, 1, 0
        elif self.t < self.exited:
            total, active, used = 3, 3, (self.t - self.a) // MS
        else:
            total, active, used = 3, int(self.t < self.zero), (self.t - self.a) // MS
        return {
            "before": self.t,
            "after": self.t,
            "active": 0 if self.killed else active,
            "total": total,
            "terminated": int(self.killed),
            "user": 2 * used,
            "kernel": used,
            "faults": 4,
        }

    def wait(self, milliseconds):
        self.event("poll" if not milliseconds else "wait")
        if self.killed or self.t >= self.exited:
            return True
        self.t = min(self.exited, self.t + milliseconds * MS)
        return self.t >= self.exited

    def pause(self, ns):
        assert 0 < ns <= 200 * MS
        self.t += ns
        if self.t == self.t0:
            self.t += self.oversleep

    def status(self):
        self.event("status")
        return 124 if self.killed else self.code

    def terminate_job(self):
        assert self.has_process and self.attached
        self.event("kill_job")
        self.killed = True

    def terminate_suspended(self):
        assert self.has_process and not self.attached and not self.resumed
        self.event("kill_root")
        self.killed = True

    def close(self, kind):
        self.event("close_" + kind)
        if kind == "process":
            self.t += self.close_delay
            self.has_process = False

    def supervise(self):
        run_owned(self, self.ticket, self.receipt, self.healthy)

    def directory(self):
        """Synthetic metadata bound to the adapter clock, with no payload access."""
        r = self.receipt
        started = {**self.identity(), "at": r["resumed"] + 1}
        anchor = self.anchor()
        payload = {
            "clock.json": file_hash(anchor),
            "events.json": "e" * 64,
            "evidence.json": "f" * 64,
        }
        seal = {
            "ticket": r["ticket"],
            "files": payload,
            "at": self.t0 + 10 * S + MS,
            "complete": True,
            "cuda_initialized": False,
        }
        r["sealed"] = file_hash(seal)
        r["files"] = {
            **payload,
            "console.log": sha256(b"").hexdigest(),
            "started.json": file_hash(started),
            "ticket.json": file_hash(self.ticket),
            "sealed.json": r["sealed"],
        }
        r.update(checked=self.t, end=wall(self.t).isoformat())
        return {
            "files": {**r["files"], "receipt.json": file_hash(r)},
            "ticket": self.ticket,
            "started": started,
            "clock": anchor,
            "seal": seal,
            "receipt": r,
        }


class Job(TestCase):
    def setUp(self):
        self.d = Device()
        self.r = self.d.receipt

    def check_failure(self, text, error=ValueError):
        with self.assertRaisesRegex(error, text):
            self.d.supervise()
        self.assertEqual(self.r["job_errors"][0][0], "session")
        self.assertEqual(
            self.d.events[-3:], ["close_job", "close_thread", "close_process"]
        )

    def test_clock_anchor_and_both_cpu_endpoints(self):
        self.d.supervise()
        info = self.d.directory()
        drained(self.r)
        cost = cpu(self.r, self.d.t0)
        self.assertEqual(cost["endpoint_errors"], [[0, 0], [0, 0]])
        self.assertEqual(cost["cpu"], 3_000_000)
        self.assertEqual(cost["lifetime_cpu"], 3_681_000)
        item = self.d.intent
        link = Link(0, item.previous, fingerprint(self.r), self.d.t)
        result = bind(self.d.ctx, link, item, self.d.name, **info)
        self.assertTrue(result.endpoints_ok)
        self.assertEqual(result.session.created, 31 * S + 3)
        self.assertEqual(result.creation_returned, 31 * S + 3 + 2 * MS)
        self.assertEqual(result.session.drained, self.d.zero - ORIGIN)
        self.assertTrue(self.r["closed"])
        self.assertEqual(self.d.events.count("resume"), 1)
        self.assertFalse(self.r["forced_exit"])

    def test_active_descendants_are_observed_until_zero(self):
        self.d.supervise()
        self.assertEqual([v["active"] for v in self.r["drain"]], [1, 1, 0])
        self.assertEqual(self.r["exited"], self.d.exited)
        self.assertEqual(self.r["final"]["after"], self.d.zero)
        self.assertEqual(self.r["closed_at"], self.d.zero)
        self.assertEqual(self.r["drained_utc"], wall(self.d.zero).isoformat())
        self.assertEqual(self.r["closed_utc"], wall(self.d.zero).isoformat())
        self.assertNotIn("kill_job", self.d.events)

    def test_endpoint_error_is_retained_without_changing_observations(self):
        for delay, ok in ((5 * MS, True), (5 * MS + 1, False)):
            d = Device()
            d.oversleep = delay
            d.supervise()
            result = cpu(d.receipt, d.t0)
            self.assertIs(result["endpoints_ok"], ok)
            self.assertEqual(result["endpoint_errors"][0], [delay, delay])

    def test_job_start_failure_attempts_all_closes(self):
        self.d.fail.add("open")
        self.check_failure("open", OSError)
        self.assertNotIn("created", self.r)
        self.assertNotIn("kill_job", self.d.events)

    def test_foreign_or_early_receipt_cannot_open_a_job(self):
        for key, value in (
            ("ticket", "9" * 64),
            ("start", wall(self.d.a + 1000).isoformat()),
            ("name", NAMES[1]),
            ("index", False),
            ("directory_at", self.d.a - 1),
            ("ticket_at", self.d.a),
            ("failure", []),
        ):
            d = Device()
            d.receipt[key] = value
            with self.assertRaisesRegex(ValueError, "unbound ticket"):
                d.supervise()
            self.assertFalse(d.events)

    def test_creation_clock_cannot_precede_ticket_completion(self):
        self.r["ticket_at"] = self.d.t + 1
        self.check_failure("reversed child clock")
        self.assertNotIn("open", self.d.events)

    def test_creation_suspends_until_health_is_rechecked(self):
        self.d.health_end = self.d.t + 2 * MS
        self.check_failure("suspended root")
        self.assertIn("suspended", self.r)
        self.assertTrue(self.r["member"])
        self.assertTrue(self.r["forced_exit"])
        self.assertNotIn("resume", self.d.events)

    def test_endpoint_totals_cannot_skip_a_counter_regression(self):
        account = self.d.account

        def regression():
            point = account()
            if self.d.t == self.d.t0 + 10 * S:
                point["kernel"] = 1
            return point

        self.d.account = regression
        self.check_failure("regressed Job accounting")
        self.assertEqual([v["kernel"] for v in self.r["samples"]], [2000, 1])
        self.assertTrue(self.r["forced_exit"])

    def test_false_active_is_not_a_zero_measurement(self):
        account = self.d.account

        def malformed():
            point = account()
            if self.d.t >= self.d.exited and not self.d.killed:
                point["active"] = False
            return point

        self.d.account = malformed
        self.check_failure("invalid Job counters")
        self.assertIs(self.r["drain"][0]["active"], False)
        self.assertIn("kill_job", self.d.events)
        self.assertEqual(self.r["final"]["terminated"], 1)

    def test_preexisting_forced_exit_in_first_drain_reading(self):
        account = self.d.account

        def terminated():
            point = account()
            if self.d.t >= self.d.exited:
                point["terminated"] = 1
            return point

        self.d.account = terminated
        self.check_failure("unexpected Job termination")
        self.assertEqual(self.r["drain"][0]["terminated"], 1)
        self.assertTrue(self.r["forced_exit"])

    def test_budget_lost_between_open_and_create(self):
        self.d.delay = 25 * S
        self.check_failure("before creation")
        self.assertNotIn("create", self.d.events)

    def test_lost_health_between_open_and_create(self):
        self.d.delay = 1
        self.d.health_end = self.d.t + 1
        self.check_failure("before creation")
        self.assertNotIn("create", self.d.events)

    def test_create_failure_retains_call_without_a_return(self):
        self.d.fail.add("create")
        self.check_failure("create", OSError)
        self.assertIn("created", self.r)
        self.assertNotIn("suspended", self.r)
        self.assertFalse(self.r["forced_exit"])

    def test_failed_assignment_stops_only_the_suspended_root(self):
        self.d.fail.add("attach")
        self.check_failure("attach", OSError)
        self.assertNotIn("resume", self.d.events)
        self.assertNotIn("kill_job", self.d.events)
        self.assertIn("kill_root", self.d.events)
        self.assertFalse(self.r["member"])
        self.assertTrue(self.r["forced_exit"])

    def test_failed_poll_does_not_skip_suspended_root_cleanup(self):
        self.d.fail.update(("attach", "poll"))
        self.check_failure("attach", OSError)
        self.assertIn("kill_root", self.d.events)
        self.assertEqual([k for k, _ in self.r["job_errors"]], ["session", "poll_root"])

    def test_nonzero_suspended_cpu_denies_resume(self):
        account = self.d.account
        self.d.account = lambda: {**account(), "user": 1}
        self.check_failure("suspended root")
        self.assertNotIn("resume", self.d.events)
        self.assertTrue(self.r["member"])
        self.assertIn("kill_job", self.d.events)
        self.assertNotIn("kill_root", self.d.events)

    def test_invalid_identity_before_resume(self):
        for key, value in (("ticks", 0), ("root_id", 80), ("ticks", True)):
            d = Device()
            setattr(d, key, value)
            with self.assertRaisesRegex(ValueError, "suspended root"):
                d.supervise()
            self.assertNotIn("resume", d.events)

    def test_unexpected_resume_result(self):
        for count in (0, 2, True):
            d = Device()
            d.resumes = count
            with self.assertRaisesRegex(ValueError, "primary thread"):
                d.supervise()
            self.assertEqual(d.events.count("resume"), 1)
            self.assertTrue(d.killed)
            self.assertNotIn("resumed", d.receipt)

    def test_child_exited_before_anchor(self):
        self.d.exited = self.d.a + 20 * MS
        self.d.zero = self.d.exited
        self.check_failure("during setup")
        self.assertFalse(self.r["forced_exit"])
        self.assertEqual(self.r["status"], 0)
        self.assertFalse(self.r["samples"])

    def test_late_anchor_cannot_rebase_targets(self):
        self.d.published = self.d.t0
        self.check_failure("unreachable CPU anchor")
        self.assertEqual(self.r["t0"], self.d.t0)
        self.assertTrue(self.r["forced_exit"])
        self.assertFalse(self.r["samples"])

    def test_anchor_must_match_owned_process(self):
        for field in ("ticket", "name", "pid", "parent", "created_ticks", "runtime"):
            d = Device()
            d.changes[field] = "foreign"
            with self.assertRaisesRegex(ValueError, "mismatched"):
                d.supervise()
            self.assertFalse(d.receipt["samples"])
            self.assertTrue(d.killed)

    def test_anchor_must_leave_time_on_both_clocks(self):
        self.d.t0 = self.d.a + 29 * S
        self.d.shift = timedelta(seconds=1, microseconds=1)
        self.check_failure("unreachable CPU anchor")
        self.assertFalse(self.r["samples"])

    def test_reversed_utc_before_creation(self):
        self.d.shift = -timedelta(microseconds=1)
        self.check_failure("reversed or unzoned")
        self.assertNotIn("create", self.d.events)

    def test_reversed_monotonic_before_creation(self):
        self.d.now = lambda: self.d.a - 1
        self.check_failure("reversed child clock")
        self.assertNotIn("create", self.d.events)

    def test_job_sample_from_the_future(self):
        account = self.d.account
        self.d.account = lambda: {**account(), "after": self.d.t + 1}
        self.check_failure("future Job sample")
        self.assertNotIn("resume", self.d.events)
        self.assertIn("cleanup_drain", [k for k, _ in self.r["job_errors"]])

    def test_early_root_exit_with_active_descendant_at_endpoint(self):
        self.d.exited = self.d.t0 + 10 * S
        self.check_failure("left the Job")
        self.assertEqual(self.r["samples"][-1]["active"], 1)
        self.assertTrue(self.r["forced_exit"])

    def test_root_alone_is_not_a_complete_endpoint(self):
        account = self.d.account

        def root_only():
            point = account()
            if self.d.resumed and not self.d.killed:
                point.update(active=1, total=1)
            return point

        self.d.account = root_only
        self.check_failure("left the Job")
        self.assertEqual(len(self.r["samples"]), 1)
        self.assertTrue(self.d.killed)

    def test_health_lost_between_endpoints(self):
        self.d.health_end = self.d.t0 + S
        self.check_failure("lost supervision during")
        self.assertEqual(len(self.r["samples"]), 1)
        self.assertTrue(self.d.killed)

    def test_health_lost_during_natural_drain(self):
        self.d.health_end = self.d.exited
        self.check_failure("lost monitor during drain")
        self.assertTrue(self.r["forced_exit"])
        self.assertEqual(self.r["drain"][0]["active"], 1)

    def test_nonzero_root_is_not_a_successful_session(self):
        self.d.code = 1
        self.check_failure("unsuccessful")
        self.assertEqual(self.r["status"], 1)
        self.assertFalse(self.r["forced_exit"])
        self.assertEqual(self.r["final"]["active"], 0)

    def test_natural_zero_at_the_cutoff_is_late(self):
        self.d.exited = self.d.a + 40 * S - 10 * MS
        self.d.zero = self.d.exited + 10 * MS
        self.check_failure("late or unverified child exit")
        self.assertEqual(self.r["final"]["after"], self.d.a + 40 * S)
        self.assertFalse(self.d.killed)

    def test_utc_zero_at_cutoff_even_with_monotonic_time_remaining(self):
        d = self.d
        late = wall(d.a + 40 * S)
        d.wall = lambda: late if d.t >= d.zero else wall(d.t)
        self.check_failure("late or unverified child exit")
        self.assertEqual(self.r["drained_utc"], late.isoformat())
        self.assertEqual(self.r["final"]["after"], d.zero)
        self.assertLess(d.zero, d.a + 40 * S)
        self.assertFalse(d.killed)

    def test_utc_close_at_limit_even_with_monotonic_time_remaining(self):
        d = self.d
        d.close_delay = MS
        late = wall(d.a + 45 * S)
        d.wall = lambda: late if d.t > d.zero else wall(d.t)
        with self.assertRaisesRegex(ValueError, "hard limit"):
            d.supervise()
        self.assertEqual(self.r["closed_utc"], late.isoformat())
        self.assertEqual(self.r["drained_utc"], wall(d.zero).isoformat())
        self.assertEqual(self.r["closed_at"], d.zero + MS)
        self.assertTrue(self.r["closed"])

    def test_overdue_descendant_requires_cleanup(self):
        self.d.exited = self.d.a + 40 * S - 10 * MS
        self.d.zero = self.d.a + 41 * S
        self.check_failure("descendants remain active")
        self.assertTrue(self.r["forced_exit"])
        self.assertEqual(self.r["status"], 0)
        self.assertEqual(self.r["final"]["terminated"], 1)

    def test_late_handle_close_keeps_the_actual_time(self):
        self.d.close_delay = self.d.a + 45 * S - self.d.zero
        with self.assertRaisesRegex(ValueError, "hard limit"):
            self.d.supervise()
        self.assertTrue(self.r["closed"])
        self.assertEqual(self.r["closed_at"], self.d.a + 45 * S)
        self.assertEqual(self.r["job_errors"][0][0], "closed_at")

    def test_multiple_failed_closes_preserve_the_main_exception(self):
        self.d.fail.update(("ticks", "close_job", "close_thread", "close_process"))
        self.check_failure("ticks", OSError)
        self.assertFalse(self.r["closed"])
        self.assertNotIn("closed_at", self.r)
        self.assertEqual(
            [k for k, _ in self.r["job_errors"]],
            ["session", "close_job", "close_thread", "close_process"],
        )

    def test_failed_accounting_still_attempts_cleanup_and_close(self):
        self.d.fail.add("account")
        self.check_failure("account", OSError)
        self.assertIn("kill_job", self.d.events)
        self.assertEqual(
            [k for k, _ in self.r["job_errors"]],
            ["session", "cleanup_sample", "cleanup_drain"],
        )
        self.assertTrue(self.r["closed"])
        self.assertNotIn("final", self.r)

    def test_reusing_a_receipt_is_forbidden(self):
        self.d.supervise()
        events = self.d.events.copy()
        with self.assertRaisesRegex(ValueError, "previously used"):
            self.d.supervise()
        self.assertEqual(self.d.events, events)
