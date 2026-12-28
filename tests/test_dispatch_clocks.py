"""Artificial timelines only. Exercise exact integer boundaries and component counts."""

from unittest import TestCase

from openskydive.dispatch_study.clocks import (
    LIMIT,
    PATH,
    differences,
    distribution,
    offset,
    paths,
    phase,
    progress,
    stages,
)
from openskydive.dispatch_study.writer import at_cutoff, grants, partition, writer


def clocks():
    return {
        "d": 0,
        "wake": 2,
        "arrival": 3,
        "notify": 6,
        "notify_end": 7,
        "receive": 4,
        "register_start": 8,
        "submit": 9,
        "registered": 10,
        "register_end": 11,
        "work": 20,
        "read": LIMIT - 1,
        "proposal": LIMIT,
        "issue": LIMIT + 2,
        "planned_until": 2 * LIMIT,
        "actual_until": 2 * LIMIT + 3,
        "until": 2 * LIMIT + 3,
        "invalidated": 2 * LIMIT + 5,
        "close": 3 * LIMIT,
    }


def request():
    return {
        "status": "withdrawn",
        "times": clocks(),
        "Y": 0,
        "deadline": 4 * LIMIT,
        "T_a": 0,
        "T_d": 0,
        "first30_a": 0,
        "first30_d": 0,
    }


class Clocks(TestCase):
    def test_insertion_and_due_give_different_cuts(self):
        analysis = paths(clocks(), {})
        self.assertEqual(analysis["cuts"]["d"]["phase"], "proposal")
        self.assertEqual(analysis["cuts"]["a"]["phase"], "under30")
        self.assertEqual(sum(analysis["spans"].values()), LIMIT + 2)

    def test_all_phases_with_equal_successors(self):
        # Each iteration places one threshold in a different phase. All
        # following endpoints tie the right edge; only the first can win.
        for i, name in enumerate(PATH):
            t = clocks()
            keys = list(PATH.values())
            for k in keys[i:]:
                t[k] = LIMIT
            if i == 0:
                t.update(notify=LIMIT, notify_end=LIMIT)
            if i <= 1:
                t.update(register_start=LIMIT, submit=LIMIT, registered=LIMIT)
            if i == 6:
                t["proposal"] = LIMIT - 1
            self.assertEqual(paths(t, {})["cuts"]["d"]["phase"], name)

    def test_exact_and_adjacent_nanoseconds(self):
        for delta in (-1, 0, 1):
            t = clocks()
            t["issue"] = t["arrival"] + LIMIT + delta
            self.assertEqual(
                paths(t, {})["cuts"]["a"]["phase"],
                "under30" if delta < 0 else "dispatch",
            )

    def test_same_cut_inside_component(self):
        t = clocks()
        t["read"] = t["proposal"] = LIMIT + 1
        detail = {"vision": {"capture": LIMIT, "reader": LIMIT + 1}}
        self.assertEqual(paths(t, detail)["cuts"]["d"]["detail"], "capture")

    def test_component_must_reach_parent_end(self):
        with self.assertRaisesRegex(ValueError, "subinterval"):
            paths(clocks(), {"vision": {"capture": LIMIT - 2}})

    def test_nonintegral_or_boolean_clock(self):
        for bad in (1.0, False, True, "1"):
            with self.assertRaises(ValueError):
                differences(0, {"part": bad})

    def test_receipt_can_precede_notification(self):
        self.assertEqual(paths(clocks(), {})["spans"]["receive"], 1)

    def test_reversed_subclock(self):
        t = clocks()
        t["registered"] = 8
        with self.assertRaises(ValueError):
            paths(t, {})

    def test_no_dispatch_preserves_individual_spans(self):
        t = clocks()
        del t["issue"]
        p = paths(t, {})
        self.assertEqual(p["cuts"]["d"]["phase"], "no_dispatch")
        self.assertIsNone(p["spans"]["dispatch"])
        self.assertEqual(p["spans"]["proposal"], 1)

    def test_missing_valid_read_does_not_bridge_gap(self):
        t = clocks()
        del t["read"]
        p = paths(t, {})
        self.assertIsNone(p["spans"]["vision"])
        self.assertIsNone(p["spans"]["proposal"])
        self.assertEqual(p["cuts"]["a"]["phase"], "incomplete")
        self.assertEqual(p["cuts"]["a"]["elapsed"], LIMIT - 1)

    def test_reversal_across_gap(self):
        with self.assertRaises(ValueError):
            differences(10, {"missing": None, "late": 9})

    def test_valid_fast_endpoint_without_credit(self):
        row = request()
        self.assertTrue(stages(row, "a")["issue"]["authorized_under30"])
        self.assertFalse(stages(row, "d")["issue"]["authorized_under30"])
        self.assertEqual(row["first30_a"], 0)

    def test_score_requires_correctness(self):
        row = request()
        row["first30_a"] = 1
        with self.assertRaisesRegex(ValueError, "first-dispatch"):
            stages(row, "a")

    def test_inconsistent_completion(self):
        row = request()
        row["times"]["completion"] = LIMIT + 10
        with self.assertRaisesRegex(ValueError, "completion"):
            stages(row, "a")

    def test_stage_limit_equality(self):
        row = request()
        row["deadline"] = LIMIT - 1
        issue = stages(row, "a")["issue"]
        self.assertTrue(issue["allowed"])
        self.assertFalse(issue["timely"])
        self.assertFalse(issue["authorized_under30"])

    def test_strict_actual_edge(self):
        row = request()
        for gap in (0, 1, 2):
            row["times"]["until"] = LIMIT + 2 + gap
            self.assertEqual(stages(row, "a")["issue"]["allowed"], gap == 2)

    def test_sender_late_does_not_extend_planned_authority(self):
        row = request()
        t = row["times"]
        t["planned_until"] = t["issue"] + 1
        self.assertTrue(stages(row, "a")["issue"]["allowed"])
        self.assertFalse(stages(row, "d")["issue"]["allowed"])
        self.assertEqual(phase(t, t["issue"]), "sender_late")

    def test_cut_state_can_be_expired_and_not_yet_reached(self):
        row = request()
        row["times"].update(until=LIMIT, actual_until=LIMIT, planned_until=LIMIT)
        p = progress(row, "d", verified=True)
        self.assertEqual(p["phase"], "queued")
        self.assertEqual(p["stages"]["issue"], "not_yet")
        self.assertEqual(p["stages"]["proposal"], "at_limit")
        self.assertEqual(p["stages"]["read"], "before")
        self.assertEqual(p["stages"]["completion"], "never")

    def test_unverified_never_counts_as_known_absence(self):
        row = request()
        row["status"] = "missing_session"
        p = progress(row, "a", verified=False)
        self.assertIsNone(p["phase"])
        self.assertEqual(set(p["stages"].values()), {"missing"})

    def test_known_unlaunched_separate(self):
        p = progress({"status": "not_launched"}, "a", verified=False)
        self.assertEqual(set(p["stages"].values()), {"not_launched"})

    def test_unknown_effect_is_missing(self):
        row = request()
        row["status"] = "unknown"
        p = progress(row, "a", verified=True)
        self.assertEqual(p["stages"]["mutation"], "missing")
        self.assertEqual(p["stages"]["commit"], "never")

    def test_expired_phases(self):
        t = clocks()
        for field, label in (
            ("planned_until", "sender_late"),
            ("actual_until", "queued"),
            ("invalidated", "registered"),
            ("close", "closed"),
        ):
            self.assertEqual(phase(t, t[field] - 1), label)
        self.assertEqual(phase(t, 0), "early")
        self.assertEqual(phase(t, 3), "live")

    def test_signed_quantiles_no_rounding(self):
        values = distribution([None, -4, 5])
        self.assertEqual((values["p50_x100"], values["p95_x100"]), (50, 455))
        self.assertEqual((values["missing"], values["observed"]), (1, 2))
        self.assertEqual(offset(1, 3), -2)

    def test_all_missing_quantiles(self):
        report = distribution([None, None])
        self.assertIsNone(report["p50_x100"])
        self.assertIsNone(report["max"])
        self.assertEqual(report["missing"], 2)


def owner(i, shift=0):
    return {
        "request": i,
        "times": {
            "work": shift + 10,
            "handled": shift + 30,
            "settle_start": shift + 32,
            "settle_end": shift + 42,
            "release": shift + 43,
        },
    }


class Writer(TestCase):
    def test_many_owners_partial_overlap(self):
        p = partition(25, 84, [owner(0), owner(1, 40)])
        self.assertEqual(
            p["parts"], {"processing": 25, "drain": 20, "handoff": 6, "other": 8}
        )
        self.assertEqual(p["settle_blocks"], [[0, 10], [1, 10]])
        self.assertEqual(at_cutoff(p, 30), [0, "processing"])
        self.assertEqual(at_cutoff(p, 32), [0, "handoff"])
        self.assertEqual(at_cutoff(p, 42), [0, "drain"])
        self.assertEqual(at_cutoff(p, 44), [None, "other"])
        self.assertEqual(at_cutoff(p, 81), [1, "drain"])
        self.assertIsNone(at_cutoff(p, 25))

    def test_truncated_drain(self):
        p = partition(36, 40, [owner(0)])
        self.assertEqual(p["settle_blocks"], [[0, 4]])
        self.assertEqual(p["parts"]["other"], 0)

    def test_zero_length_wait_inside_drain(self):
        p = partition(36, 36, [owner(0)])
        self.assertEqual(p["pieces"], [])
        self.assertEqual(p["settle_blocks"], [[0, 0]])

    def test_no_previous_writer(self):
        p = partition(30, 31, [{"times": {}}])
        self.assertEqual(p["parts"]["other"], 1)
        self.assertEqual(p["settle_blocks"], [])

    def test_touching_intervals_do_not_overlap(self):
        p = partition(42, 43, [owner(0)])
        self.assertEqual(p["parts"]["handoff"], 1)
        self.assertEqual(p["settle_blocks"], [])

    def test_overlapping_writers_fail_outside_wait(self):
        with self.assertRaises(ValueError):
            partition(100, 110, [owner(0), owner(1, 32)])

    def test_reversed_owner(self):
        old = owner(0)
        old["times"]["settle_start"] = 29
        with self.assertRaises(ValueError):
            partition(0, 100, [old])

    def test_unstarted_wait_stops_at_expiry(self):
        r = {
            "times": {"arrival": 20, "register_end": 30, "until": 34, "wait_end": 34},
            "writer_wait": 4,
            "settle_blocks": [[0, 2]],
        }
        wait = writer(r, [{"kind": "unstarted", "at": 50}], [owner(0)])
        self.assertEqual(wait["before"]["parts"]["processing"], 10)
        self.assertEqual(wait["parts"]["drain"], 2)
        self.assertEqual(wait["after_wait"], 16)

    def test_registration_finishes_after_loss(self):
        r = {
            "times": {"arrival": 20, "register_end": 30, "until": 29, "wait_end": 30},
            "writer_wait": 0,
            "settle_blocks": [],
        }
        w = writer(r, [{"kind": "unstarted", "at": 40}], [])
        self.assertEqual((w["wait"], w["after_wait"]), (0, 10))

    def test_unready_event_before_expiry(self):
        r = {
            "times": {"arrival": 20, "register_end": 30, "until": 60, "wait_end": 32},
            "writer_wait": 2,
            "settle_blocks": [],
        }
        w = writer(r, [{"kind": "setup_failed", "at": 32}], [])
        self.assertEqual((w["wait"], w["after_wait"]), (2, 0))

    def test_missing_writer_outcome(self):
        with self.assertRaisesRegex(ValueError, "outcome"):
            writer({"times": {}}, [], [])

    def test_denial_is_not_always_a_block(self):
        t = {"first_denial": 5, "blocked": 9}
        events = [
            {
                "kind": "guard",
                "point": point,
                "id": i,
                "permission": {"at": at, "latest": 1, "reasons": ["superseded"]},
            }
            for i, (point, at) in enumerate(
                (("reuse", 5), ("handoff", 6), ("return", 9))
            )
        ]
        self.assertEqual(len(grants(t, events)["denials"]), 3)
        with self.assertRaisesRegex(ValueError, "denial"):
            grants({**t, "blocked": 5}, events)

    def test_commit_crossing_close_is_preserved(self):
        t = clocks()
        t["commit"] = t["close"]
        p = {"at": 5, "finished": t["close"], "reasons": []}
        e = {"kind": "guard", "point": "commit", "id": 0, "permission": p}
        action = grants(t, [e])["exchanges"][0]
        self.assertEqual(action["phases"], ["live", "closed"])
