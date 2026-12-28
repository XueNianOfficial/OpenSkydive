"""Independent contradictions with recomputed outer hashes, all in memory."""

from dataclasses import asdict, replace
from json import loads
from unittest import TestCase

from test_session_wait_control import Lab, S, digest

from openskydive.session_wait.operations import (
    check_attempts,
    decode,
    inspect_operations,
)
from openskydive.session_wait.streams import line, pin


def documents():
    lab = Lab()
    lab.boundary()
    lab.rows(31)
    lab.control.guard("register")
    lab.t += 1
    lab.control.take()
    return lab.blobs(lab.close(drain=1))


def altered(data, change):
    """Reseal the journal and outer capture to exercise semantic checks."""
    events = [loads(b) for b in data["journal"].splitlines()]
    count = len(events)
    change(events)
    if len(events) != count:
        for serial, item in enumerate(events, 1):
            item[0] = serial
    raw = b"".join(line(row) for row in events)
    capture = replace(
        decode(data["captured"]), operations=len(events), journal=digest(raw)
    )
    refs = replace(data["pins"], journal=digest(raw), captured=pin(capture))
    return {**data, "captured": line(asdict(capture)), "journal": raw, "pins": refs}


def event(rows, name):
    return next(row for row in rows if row[1] == name)


def ticket(report, i):
    opening = report.opening
    q = report.capture.evidence.intents[i]
    return {
        "name": ("P01F", "P01C")[i],
        "study": "wait01",
        "index": i,
        "schedule": opening.schedule,
        "opening": pin(opening),
        "manifest": opening.manifest,
        "prior": q.previous,
        "intent": pin(q),
        "issued": opening.origin + report.takes[i].at,
    }


class Journal(TestCase):
    def reject(self, change):
        data = altered(documents(), change)
        with self.assertRaises(ValueError):
            inspect_operations(**data)

    def test_canonical_round_trip(self):
        data = documents()
        result = inspect_operations(**data)
        self.assertEqual(data["captured"], line(asdict(result.capture)))
        self.assertEqual(len(result.takes), 2)
        self.assertEqual(len(result.account.starts), 1)
        self.assertEqual(result.takes[1].at, 73 * S + 2)
        self.assertEqual(result.initial.visible_at_stop, 74)
        self.assertEqual(result.initial.received, 75)

    def test_every_file_has_an_external_pin(self):
        data = documents()
        for key in ("opening", "captured", "board", "checks", "journal"):
            with self.assertRaisesRegex(ValueError, "externally pinned"):
                inspect_operations(**{**data, key: data[key] + b" "})

    def test_all_eight_pins_matched_separately(self):
        data = documents()
        for field in asdict(data["pins"]):
            changed = replace(data["pins"], **{field: "7" * 64})
            with self.assertRaises(ValueError):
                inspect_operations(**{**data, "pins": changed})

    def test_reject_capture_with_spare_field(self):
        data = documents()
        raw = line({**loads(data["captured"]), "extra": True})
        with self.assertRaises(ValueError):
            decode(raw)

    def test_truncated_record_is_not_a_capture(self):
        raw = documents()["captured"]
        with self.assertRaises(ValueError):
            decode(raw[:-1])
        with self.assertRaises(ValueError):
            decode(raw[:-2])

    def test_reencoded_sequence_number(self):
        self.reject(lambda rows: rows[0].__setitem__(0, True))

    def test_entry_cursor_is_not_later_check_cursor(self):
        def change(rows):
            event(rows, "entry")[2][2] += 1

        self.reject(change)

    def test_cpu_anchor_substitution(self):
        def change(rows):
            event(rows, "cpu")[2]["idle"] += 1

        self.reject(change)

    def test_different_initial_reason(self):
        def change(rows):
            event(rows, "decision")[2][0] = "remaining"

        self.reject(change)

    def test_initial_decision_cannot_include_a_newer_row(self):
        lab = Lab()
        lab.admit()
        lab.row()
        later = lab.t
        lab.t += 1
        lab.control.guard("first")
        lab.control.take()
        data = lab.blobs(lab.close())

        def change(rows):
            event(rows, "decision")[2] = ["joint", later, 32]

        data = altered(data, change)
        value = decode(data["captured"])
        history = replace(value.initial, cursor=32, decided=later)
        edited = replace(value, initial=history)
        data["captured"] = line(asdict(edited))
        data["pins"] = replace(data["pins"], loop=pin(history), captured=pin(edited))
        with self.assertRaisesRegex(ValueError, "locked initial decision"):
            inspect_operations(**data)

    def test_claim_before_write_record(self):
        def change(rows):
            first, second = event(rows, "claim"), event(rows, "written")
            first[1:], second[1:] = second[1:], first[1:]

        self.reject(change)

    def test_missing_take(self):
        def change(rows):
            rows.remove(event(rows, "take"))

        with self.assertRaisesRegex(ValueError, "missing launch disposition"):
            inspect_operations(**altered(documents(), change))

    def test_duplicate_release_after_full_renumbering(self):
        def change(rows):
            take = event(rows, "take")
            rows.insert(rows.index(take), take.copy())

        with self.assertRaisesRegex(ValueError, "wrong operation"):
            inspect_operations(**altered(documents(), change))

    def test_false_release_budget(self):
        def change(rows):
            event(rows, "take")[2][4] = False

        self.reject(change)

    def test_integer_instead_of_live_flag(self):
        def change(rows):
            event(rows, "take")[2][3] = 1

        self.reject(change)

    def test_cannot_withhold_a_linked_child(self):
        def change(rows):
            take = event(rows, "take")
            take[1], take[2][4] = "withheld", False

        self.reject(change)

    def test_take_after_creation(self):
        def change(rows):
            event(rows, "take")[2][1] += 1

        self.reject(change)

    def test_take_before_write(self):
        def change(rows):
            event(rows, "take")[2][1] -= 1

        self.reject(change)

    def test_take_with_unseen_sample(self):
        def change(rows):
            event(rows, "take")[2][2] += 1

        self.reject(change)

    def test_cannot_link_a_different_chain(self):
        def change(rows):
            event(rows, "linked")[2][1] = "3" * 64

        self.reject(change)

    def test_late_validation_must_follow_the_winning_row(self):
        lab = Lab()
        lab.boundary(probe=False)
        lab.row(temperature=85.0)
        lab.control.guard("probe", ("identity",))
        data = lab.blobs(lab.close())
        for k, v in enumerate(("register", 2, lab.t - 1, 0, ["unknown"])):
            with self.subTest(field=k):

                def change(rows, index=k, value=v):
                    event(rows, "late_validation")[2][index] = value

                with self.assertRaisesRegex(ValueError, "validation"):
                    inspect_operations(**altered(data, change))

    def test_drained_row_excluded_at_stop(self):
        def change(rows):
            event(rows, "stop")[2][2] += 1

        self.reject(change)

    def test_final_cpu_delta_checked_against_joint(self):
        lab = Lab()
        lab.drive()
        data = lab.blobs(lab.close())

        def change(rows):
            event(rows, "final_cpu")[2]["total"] += 1

        with self.assertRaisesRegex(ValueError, "active CPU interval"):
            inspect_operations(**altered(data, change))

    def test_no_operation_after_close(self):
        data = documents()
        raw = data["journal"]
        value = decode(data["captured"])
        raw += line([value.operations + 1, "take", [3, 4, 5, True, True]])
        value = replace(value, operations=value.operations + 1, journal=digest(raw))
        refs = replace(data["pins"], captured=pin(value), journal=digest(raw))
        with self.assertRaisesRegex(ValueError, "operation after closure"):
            inspect_operations(
                **{
                    **data,
                    "journal": raw,
                    "captured": line(asdict(value)),
                    "pins": refs,
                }
            )


class Directories(TestCase):
    def test_partial_directory_without_ticket_stays_unconfirmed(self):
        result = inspect_operations(**documents())
        first = ticket(result, 0)
        for inventory in (
            {"P01F": first},
            {"P01F": first, "P01C": None},
            {"P01F": first, "P01C": ticket(result, 1)},
        ):
            check_attempts(result, inventory)
        self.assertEqual(result.account.outcome, "child_incomplete")

    def test_unknown_directory_or_missing_linked_ticket(self):
        result = inspect_operations(**documents())
        first = ticket(result, 0)
        for inventory in ({}, {"P01F": None}, {"P01F": first, "P02F": None}):
            with self.assertRaises(ValueError):
                check_attempts(result, inventory)

    def test_no_directory_after_withheld(self):
        lab = Lab()
        lab.first()
        lab.enough = False
        self.assertIsNone(lab.control.take())
        result = lab.review()
        check_attempts(result, {})
        with self.assertRaises(ValueError):
            check_attempts(result, {"P01F": None})

    def test_no_directory_after_late_intent(self):
        lab = Lab(before=31 * S)
        lab.delay = S
        lab.first()
        result = lab.review()
        self.assertEqual(len(result.capture.evidence.intents), 1)
        with self.assertRaises(ValueError):
            check_attempts(result, {"P01F": None})

    def test_issued_after_intent_but_before_release(self):
        result = inspect_operations(**documents())
        second = ticket(result, 1)
        second["issued"] -= 1
        with self.assertRaises(ValueError):
            check_attempts(result, {"P01F": ticket(result, 0), "P01C": second})

    def test_issued_after_creation_of_a_linked_child(self):
        result = inspect_operations(**documents())
        first = ticket(result, 0)
        created = result.capture.evidence.sessions[0].created
        self.assertEqual(first["issued"], result.opening.origin + created)
        first["issued"] += 1
        with self.assertRaisesRegex(ValueError, "ticket not tied"):
            check_attempts(result, {"P01F": first})

    def test_wrong_batch_in_an_unfinished_directory(self):
        result = inspect_operations(**documents())
        first, second = (ticket(result, i) for i in range(2))
        for key in ("study", "manifest", "intent", "opening", "schedule", "prior"):
            with self.assertRaises(ValueError):
                check_attempts(result, {"P01F": first, "P01C": {**second, key: "old"}})
