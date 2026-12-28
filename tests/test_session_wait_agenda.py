"""Public schedules and artificial bookings only. No experiment observations."""

from collections import Counter
from datetime import timedelta, timezone
from unittest import TestCase

from test_session_wait_job import ORIGIN, START, Device, S, artificial_context, wall

from openskydive.check_forward.store import fingerprint
from openskydive.session_wait.accounting import NAMES
from openskydive.session_wait.assignments import (
    BASE,
    DESIGN,
    PROTOCOL_TREE,
    TASKS,
    Design,
    paired,
    position,
    read_design,
)
from openskydive.session_wait.authorization import (
    BEFORE,
    EVENTS,
    RECEIPTS,
    appointment,
    child_identity,
    context,
    issuance,
    issue,
    manifest,
)
from openskydive.session_wait.binding import EDGE, SCOPE, STAGE
from openskydive.session_wait.review import Intent
from openskydive.session_wait.streams import PLAN, Opening


def artificial_booking(design):
    inputs = {
        "study": "wait01",
        "base": BASE,
        "protocol_tree": PROTOCOL_TREE,
        "schedule": PLAN,
        "edge": EDGE,
        "revision": "c" * 40,
        "runtime": "d" * 64,
    }
    record = {
        "study": "wait01",
        "stage": STAGE,
        "scope": SCOPE,
        "open": START.isoformat(),
        "stop": (START + timedelta(seconds=2940)).isoformat(),
        "schedule": PLAN,
        "spec": fingerprint(design.spec()),
        "design": DESIGN,
        "revision": inputs["revision"],
        "sources": fingerprint(inputs),
        "single_use": True,
        "idle_monitor": True,
        "resume": False,
        "replacement": False,
        "events": [
            [
                name,
                i + 1,
                fingerprint(["artificial_fixture", name]),
                (START + timedelta(seconds=i - 1)).isoformat(),
            ]
            for i, name in enumerate(EVENTS)
        ],
        **{k: fingerprint(["artificial_fixture", k]) for k in (*RECEIPTS, "permit")},
    }
    discussion(record)
    return inputs, record


def discussion(record):
    record["discussion"] = fingerprint(
        {"issue": 2, "events": record["events"], "permit": record["permit"]}
    )


class Agenda(TestCase):
    def test_fixed_order_and_reversed_second_wave(self):
        design = read_design()
        seq = tuple(design.session(i, name) for i, name in enumerate(NAMES))
        self.assertEqual(len(seq), 24)
        self.assertEqual(tuple(row[0] + row[3] for row in seq), NAMES)
        self.assertEqual(
            [(k[2], k[3]) for k in seq[:12]], [(k[2], k[3]) for k in seq[12:][::-1]]
        )
        self.assertEqual("".join(k[3] for k in seq), "FCFCCFFCCFCFFCFCCFFCCFCF")

    def test_both_expansions_and_all_480_positions(self):
        rows = read_design().rows()
        self.assertEqual(len(set(map(position, rows))), 480)
        self.assertEqual(set(Counter(map(paired, rows)).values()), {2})
        for arm in ("C", "F"):
            items = [r for r in rows if r["arm"] == arm]
            self.assertEqual(len(items), 240)
            self.assertEqual(
                Counter(r["code"] for r in items),
                dict(D=48, K=24, X=24, R=72, U=24, A=12, B=12, O=12, V=12),
            )
            self.assertEqual(
                Counter(r["page_change"] for r in items),
                {None: 96, False: 72, True: 72},
            )

    def test_no_blending_of_batch_or_arm(self):
        row = {"study": "wait01", "pair": "P01", "arm": "C", "request": 0}
        other = {**row, "arm": "F"}
        self.assertEqual(paired(row), paired(other))
        self.assertNotEqual(position(row), position(other))
        for k, v in (
            ("study", "force01"),
            ("pair", "P13"),
            ("arm", "H"),
            ("request", 20),
            ("request", True),
        ):
            with self.assertRaises(ValueError):
                paired({**row, k: v})

    def test_invalid_session_name_or_ordinal(self):
        design = read_design()
        for i, name in ((-1, "P12F"), (True, "P01C"), (0, "P01C"), (24, "P01F")):
            with self.assertRaises(ValueError):
                design.session(i, name)

    def test_reject_even_whitespace_in_either_schedule(self):
        design = read_design()
        for a, b in ((b" ", b""), (b"", b"\n")):
            with self.assertRaisesRegex(ValueError, "changed schedule"):
                Design(design.plan + a, design.commands + b)

    def test_new_spec_cannot_reuse_mutated_objects(self):
        design = read_design()
        spec = design.spec()
        self.assertEqual(spec["study"], "wait01")
        self.assertEqual(spec["source"], TASKS)
        self.assertEqual(spec["design"], DESIGN)
        spec["pairs"][0][0] = "unused"
        self.assertEqual(design.session(0, "P01F")[0], "P01")


class Reservation(TestCase):
    def setUp(self):
        self.design = read_design()
        self.sources, self.record = artificial_booking(self.design)

    def confirm(self):
        return appointment(
            self.record, fingerprint(self.record), self.sources, self.design
        )

    def test_bound_manifest_matches_the_supplied_facts(self):
        ref = fingerprint(self.record)
        stamp = (START + timedelta(seconds=3)).isoformat()
        result = manifest(self.record, ref, self.sources, self.design, 80, stamp)
        self.assertEqual(len(result["planned"]), 480)
        self.assertEqual(tuple(result["names"]), NAMES)
        c = context(
            result,
            Opening(fingerprint(result), ORIGIN, BEFORE),
            expected=ref,
            sources=self.sources,
            design=self.design,
            parent=80,
        )
        self.assertEqual(c.booking, ref)
        self.assertEqual(c.opening.manifest, fingerprint(result))

    def test_replacing_a_task_and_rehashing_the_manifest(self):
        ref = fingerprint(self.record)
        stamp = (START + timedelta(seconds=5)).isoformat()
        result = manifest(self.record, ref, self.sources, self.design, 80, stamp)
        result["planned"][3]["target"] = "substituted"
        with self.assertRaisesRegex(ValueError, "different opening"):
            context(
                result,
                Opening(fingerprint(result), ORIGIN, BEFORE),
                expected=ref,
                sources=self.sources,
                design=self.design,
                parent=80,
            )

    def test_external_reference_is_required(self):
        with self.assertRaises(ValueError):
            appointment(self.record, "e" * 64, self.sources, self.design)

    def test_noninterchangeable_receipts(self):
        self.record["synthetic_receipt"] = self.record["preflight_receipt"]
        with self.assertRaisesRegex(ValueError, "independent"):
            self.confirm()

    def test_schedule_or_reuse_flag_rejected_despite_fresh_digest(self):
        for k, wrong in (
            ("study", "force01"),
            ("schedule", DESIGN),
            ("spec", TASKS),
            ("stage", "force01.collect.v1"),
            ("idle_monitor", 1),
            ("resume", True),
            ("replacement", True),
            ("single_use", False),
        ):
            original = self.record[k]
            self.record[k] = wrong
            with self.assertRaises(ValueError):
                self.confirm()
            self.record[k] = original

    def test_reordered_or_substituted_discussion(self):
        for i, v in ((0, "proposal"), (1, 1), (1, True), (2, "invalid"), (3, None)):
            _, self.record = artificial_booking(self.design)
            self.record["events"][1][i] = v if v is not None else START.isoformat()
            if i == 3:
                self.record["events"][0][3] = (START + timedelta(seconds=1)).isoformat()
            discussion(self.record)
            with self.assertRaises(ValueError):
                self.confirm()

    def test_duplicate_discussion_digest_with_new_numbers(self):
        events = self.record["events"]
        events[2][2] = events[1][2]
        discussion(self.record)
        with self.assertRaises(ValueError):
            self.confirm()

    def test_confirmation_must_be_inside_the_window(self):
        for sec in (-1, 2940):
            self.record["events"][2][3] = (START + timedelta(seconds=sec)).isoformat()
            discussion(self.record)
            with self.assertRaises(ValueError):
                self.confirm()

    def test_budget_edges(self):
        for seconds in (2790, 2941):
            self.record["stop"] = (START + timedelta(seconds=seconds)).isoformat()
            with self.assertRaises(ValueError):
                self.confirm()
        self.record["stop"] = (START + timedelta(seconds=2791)).isoformat()
        self.assertEqual(self.confirm()[0], START)

    def test_start_before_confirmation_or_without_full_series_time(self):
        for seconds in (0, 240):
            with self.assertRaisesRegex(ValueError, "series window"):
                manifest(
                    self.record,
                    fingerprint(self.record),
                    self.sources,
                    self.design,
                    80,
                    (START + timedelta(seconds=seconds)).isoformat(),
                )

    def test_old_revision_or_different_interpreter(self):
        self.sources["runtime"] = "1" * 64
        with self.assertRaises(ValueError):
            self.confirm()
        self.sources["revision"] = BASE
        self.record["sources"] = fingerprint(self.sources)
        self.record["revision"] = BASE
        with self.assertRaises(ValueError):
            self.confirm()


class Ticket(TestCase):
    def setUp(self):
        self.d = Device()

    def enter(self, **changes):
        d = self.d
        values = {
            "key": fingerprint(d.ticket),
            "prior": d.intent.previous,
            "intent": d.intent,
            "at": d.a + S,
            "wall": wall(d.a + S),
            "earliest": START,
        }
        child_identity(d.ctx, d.name, d.ticket, **{**values, **changes})

    def test_independent_identity_and_exact_utc_anchor(self):
        self.enter()
        d = self.d
        self.assertEqual(
            issuance(d.ctx, d.intent, d.ticket, earliest=wall(d.a)), wall(d.a)
        )

    def test_strict_monotonic_cutoff_in_child(self):
        a = self.d.a
        self.enter(at=a + 40 * S - 1)
        for at in (a - 1, a + 40 * S, True):
            with self.assertRaises(ValueError):
                self.enter(at=at)

    def test_ticket_must_postdate_manifest_and_last_child_exit(self):
        self.enter(earliest=wall(self.d.a))
        with self.assertRaisesRegex(ValueError, "overlapping or early"):
            self.enter(earliest=wall(self.d.a + 1000))

    def test_strict_wall_cutoff_in_child(self):
        a = self.d.a
        self.enter(wall=wall(a + 40 * S - 1000))
        for stamp in (wall(a - 1000), wall(a + 40 * S)):
            with self.assertRaises(ValueError):
                self.enter(wall=stamp)

    def test_utc_required_for_issuance_and_entry(self):
        d = self.d
        stamp = wall(d.a).astimezone(timezone(timedelta(hours=1)))
        with self.assertRaises(ValueError):
            issue(d.ctx, d.intent, d.name, d.a, stamp)
        with self.assertRaises(ValueError):
            self.enter(wall=stamp)

    def test_exact_reserve_is_not_enough(self):
        d = self.d
        with self.assertRaisesRegex(ValueError, "insufficient"):
            issue(d.ctx, d.intent, d.name, d.a, START + timedelta(seconds=2885))
        issue(
            d.ctx,
            d.intent,
            d.name,
            d.a,
            START + timedelta(seconds=2885, microseconds=-1),
        )

    def test_intent_must_have_been_written_before_issuance(self):
        c = artificial_context()
        q = Intent(0, c.opening.manifest, 31, 30 * S, 31 * S)
        with self.assertRaisesRegex(ValueError, "unregistered"):
            issue(c, q, NAMES[0], ORIGIN + 31 * S - 1, START)
        with self.assertRaisesRegex(ValueError, "insufficient"):
            issue(c, q, NAMES[0], ORIGIN + BEFORE, START)

    def test_no_child_from_another_ticket_or_predecessor(self):
        for key in ("key", "prior"):
            with self.assertRaises(ValueError):
                self.enter(**{key: "6" * 64})
        self.d.ticket["study"] = "force01"
        with self.assertRaises(ValueError):
            self.enter()

    def test_wrong_arm_on_the_same_pair(self):
        self.d.name = NAMES[1]
        with self.assertRaises(ValueError):
            self.enter()
