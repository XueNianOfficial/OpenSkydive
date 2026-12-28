"""Handwritten, model-free cases for source selection and late return disposition."""

from unittest import TestCase

from openskydive.dispatch_study.sources import Sources, acquisition


def frame(seq, start, end):
    return {
        "seq": seq,
        "start_ns": start,
        "frame_start": start,
        "start": start + 1,
        "cdp_end": start + 5,
        "decode_start": start + 6,
        "decode_end": start + 7,
        "returned": start + 8,
        "end_ns": end,
        "frame_end": end,
        "entry": None,
        "output": None,
        "source_read": None,
    }


def encode(start, seq, source, key=None):
    key = seq if key is None else key
    entry = {
        "entry_seq": key,
        "at": start,
        "result": seq,
        "source": source,
    }
    output = {
        "seq": seq,
        "entry_seq": key,
        "source": source,
        "source_start": 21 if source == 2 else 32,
        "entry": start,
        "start": start + 1,
        "end": start + 4,
        "generation": 0,
        "published_at": start + 5,
        "signal_generation": 0,
        "signal_closing": False,
        "reason": "normal" if seq == source else "cache",
    }
    if seq == source:
        output["worker"] = {"start": start + 2, "end": start + 3}
    return entry, output


class Visual(TestCase):
    def setUp(self):
        self.s = {
            "journal_offset": -50,
            "producer_end": {"closing_at": 200},
            "frames": [frame(1, 4, 20), frame(2, 21, 31)],
            "generations": [],
        }
        self.f = self.s["frames"][1]
        self.f["entry"], self.f["output"] = encode(32, 2, 2)
        self.f["source_read"] = 3
        self.t = {
            "arrival": 1,
            "work": 6,
            "read_entry": 13,
            "first_capture": 31,
            "first_signal": 37,
            "until": 90,
            "handled": 130,
        }
        self.row = {"request": 0, "version": 4, "times": self.t, "actions": [7]}
        self.raw = {
            "start": 13,
            "after": 10,
            "min_seq": 0,
            "boundary": 10,
            "generation": 0,
        }
        self.q = {
            "id": 3,
            "version": 4,
            "request": 0,
            "action": None,
            "check": None,
            "purpose": "initial",
            "minimum": 0,
            "error": None,
            "raw": self.raw,
            "read": 3,
            "start": 13,
            "after": 10,
            "first": 2,
            "first_after": 2,
            "first_real": 2,
            "use": "available",
            "valid": True,
            "rejections": [],
        }
        self.p = {"reasons": []}
        self.g = {"point": "return", "call": 3, "permission": self.p}
        self.finish(40, 2, 2)

    def finish(self, at, seq, source):
        self.q.update(
            frame=seq,
            source=source,
            used=source,
            effective=at,
            effective_source=source,
            strict=seq == source,
            exit=at,
            returned=at + 1,
            classified=at + 5,
        )
        self.t["read"] = at
        self.p.update(at=at + 2, finished=at + 3)
        self.raw.update(end=at, seq=seq, source=source)

    def inspect(self):
        return Sources(self.s).inspect(self.row, self.q, [self.g])

    def add_next(self, *, cached):
        f = frame(3, 32, 43)
        source = 2 if cached else 3
        f["entry"], f["output"] = encode(44, 3, source)
        if not cached:
            self.f["source_read"] = None
            f["source_read"] = 3
        self.s["frames"].append(f)
        self.finish(52, 3, source)
        return f

    def invalidate(self, purpose, use, reasons):
        self.q.update(
            purpose=purpose,
            valid=False,
            strict=False,
            effective=None,
            effective_source=None,
            use=use,
        )
        if purpose in ("verify", "draft"):
            self.q["action"] = 7
        del self.t["read"]
        self.p["reasons"] = reasons
        self.t["until"] = self.q["classified"]

    def abort(self, exit_at):
        for k in ("source", "frame", "read", "classified", "returned"):
            del self.q[k]
        self.q.update(
            raw=None,
            used=None,
            effective=None,
            effective_source=None,
            strict=False,
            valid=False,
            use="aborted",
            error="TimeoutError",
            exit=exit_at,
        )
        del self.t["read"]
        self.f["source_read"] = None
        self.g = {"point": "start_read"}

    def test_straddling_capture_is_not_the_source(self):
        data = self.inspect()
        self.assertEqual(data["straddler"], 1)
        self.assertEqual(data["await_parts"], {"remaining": 10, "next_start": 1})
        self.assertEqual(
            list(data["ends"].values()), [10, 21, 21, 31, 34, 35, 37, 37, 40]
        )
        self.assertTrue(data["strict"])

    def test_capture_may_start_before_call_entry(self):
        self.q["start"] = self.raw["start"] = self.t["read_entry"] = 25
        self.assertEqual(self.inspect()["first_after"], 2)

    def test_capture_may_return_before_call_entry(self):
        self.q["start"] = self.raw["start"] = self.t["read_entry"] = 38
        self.q["first_after"] = None
        d = self.inspect()
        self.assertEqual(d["first"], 2)
        self.assertLess(d["first_signal"], d["entry"])

    def test_capture_at_boundary_is_eligible(self):
        self.q["after"] = self.raw["after"] = self.raw["boundary"] = 21
        self.q["start"] = self.raw["start"] = self.t["read_entry"] = 22
        self.assertIsNone(self.inspect()["straddler"])

    def test_capture_may_not_start_before_after(self):
        self.q["after"] = self.raw["after"] = self.raw["boundary"] = 22
        self.q["start"] = self.raw["start"] = self.t["read_entry"] = 23
        with self.assertRaisesRegex(ValueError, "candidate"):
            self.inspect()

    def test_cannot_reuse_pre_acquisition_frame(self):
        self.t["work"] = 11
        with self.assertRaises(ValueError):
            self.inspect()

    def test_delivery_can_use_earlier_source(self):
        self.add_next(cached=True)
        d = self.inspect()
        self.assertEqual((d["source"], d["frame"]), (2, 3))
        self.assertEqual((d["ends"]["publish"], d["ends"]["to_delivery"]), (37, 49))
        self.assertFalse(d["strict"])
        self.assertTrue(d["reused"])

    def test_unused_first_publication_is_separate(self):
        self.add_next(cached=False)
        d = self.inspect()
        self.assertEqual((d["first"], d["first_real"], d["source"]), (2, 2, 3))
        self.assertTrue(d["first_real_unused"])
        self.assertEqual(d["unused_publications"], [2])

    def test_actual_source_can_be_an_encoder_replacement(self):
        f = self.add_next(cached=False)
        f["entry"] = self.f["output"] = None
        self.f["entry"]["result"] = self.f["entry"]["source"] = 3
        f["output"].update(entry_seq=2, entry=32)
        self.q["first_real"], self.t["first_signal"] = 3, 49
        d = self.inspect()
        self.assertEqual((d["entry_seq"], d["source"]), (2, 3))
        self.assertTrue(d["first_unencoded"] and d["replaced"])
        self.assertEqual(d["encoder_entry"], 32)

    def test_cannot_recover_entry_from_result_index(self):
        self.f["entry"]["entry_seq"] = 1
        with self.assertRaisesRegex(ValueError, "original entry"):
            self.inspect()

    def test_newer_signal_prevents_old_delivery(self):
        self.add_next(cached=True)
        self.finish(52, 2, 2)
        with self.assertRaisesRegex(ValueError, "nonlatest"):
            self.inspect()

    def test_equal_publication_and_exit_is_visible(self):
        self.finish(37, 2, 2)
        self.assertEqual(self.inspect()["exit"], 37)

    def test_closing_at_read_is_exclusive(self):
        self.s["producer_end"]["closing_at"] = 40
        with self.assertRaisesRegex(ValueError, "nonlatest"):
            self.inspect()

    def test_published_generation_changes_before_read(self):
        self.s["generations"] = [{"number": 1, "start": 38, "end": 39, "boundary": 10}]
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.inspect()

    def test_generation_effective_at_publication(self):
        self.s["generations"] = [{"number": 1, "start": 14, "end": 15, "boundary": 11}]
        self.raw.update(generation=1, boundary=11)
        self.f["output"].update(generation=1, signal_generation=1)
        self.assertTrue(self.inspect()["valid"])

    def test_wrong_freshness_floor(self):
        self.raw["boundary"] = 9
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.inspect()

    def test_old_generation_at_entry_rejected(self):
        self.q["start"] = self.raw["start"] = self.t["read_entry"] = 39
        self.q["first_after"] = None
        self.s["generations"] = [{"number": 1, "start": 38, "end": 39, "boundary": 10}]
        with self.assertRaisesRegex(ValueError, "candidate"):
            self.inspect()

    def test_first_capture_requires_host_endpoint(self):
        self.f["end_ns"] += 1
        with self.assertRaisesRegex(ValueError, "initial endpoint"):
            self.inspect()
        self.t["first_capture"] += 1
        data = self.inspect()
        self.assertEqual(data["host_minus_journal"], [0, 1])
        self.assertEqual(sum(data["host_spans"].values()), 11)
        self.assertEqual(data["ends"]["capture"], 31)

    def test_two_sided_one_ns_calibration(self):
        self.f.update(start_ns=20, end_ns=32)
        self.assertEqual(acquisition(self.f)["host_minus_journal"], [-1, 1])

    def test_two_ns_disagreement(self):
        self.f["frame_start"] += 2
        with self.assertRaisesRegex(ValueError, "calibration"):
            acquisition(self.f)

    def test_decode_cannot_precede_cdp(self):
        self.f["decode_start"] = self.f["cdp_end"] - 1
        with self.assertRaises(ValueError):
            acquisition(self.f)

    def test_missing_decode_not_zero(self):
        self.f["decode_start"] = None
        with self.assertRaisesRegex(ValueError, "acquisition"):
            acquisition(self.f)

    def test_invalid_worker_time(self):
        self.f["output"]["worker"]["start"] = 30
        with self.assertRaises(ValueError):
            self.inspect()

    def test_call_ownership_and_version(self):
        for name in ("request", "version"):
            self.q[name] += 1
            with self.assertRaisesRegex(ValueError, "owner"):
                self.inspect()
            self.q[name] -= 1

    def test_result_owned_by_another_call(self):
        self.f["source_read"] = 4
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.inspect()

    def test_nonzero_initial_floor(self):
        self.q["minimum"] = self.raw["min_seq"] = 1
        with self.assertRaisesRegex(ValueError, "command read"):
            self.inspect()

    def test_lost_authority_after_grant(self):
        self.invalidate("initial", "available", [])
        data = self.inspect()
        self.assertEqual(data["use"], "expired_after_grant")
        self.assertEqual(data["source"], 2)
        self.assertFalse(data["valid"])

    def test_initial_discard(self):
        self.invalidate("initial", "discard", ["superseded"])
        self.assertEqual(self.inspect()["use"], "discard")

    def test_reread_discard(self):
        self.invalidate("reread", "discard", ["obsolete"])
        self.assertEqual(self.inspect()["use"], "discard")

    def test_issued_action_cleanup(self):
        self.invalidate("verify", "cleanup", ["superseded"])
        self.q.update(check=1, minimum=1)
        self.raw["min_seq"] = 1
        self.assertEqual(self.inspect()["use"], "cleanup")

    def test_draft_cleanup(self):
        self.invalidate("draft", "cleanup", ["closed"])
        self.assertEqual(self.inspect()["use"], "cleanup")

    def test_command_cannot_use_cleanup(self):
        self.invalidate("initial", "cleanup", ["obsolete"])
        with self.assertRaisesRegex(ValueError, "disposition"):
            self.inspect()

    def test_missing_return_guard(self):
        self.g["call"] = 99
        with self.assertRaisesRegex(ValueError, "permission"):
            self.inspect()

    def test_timeout_before_any_candidate(self):
        self.abort(29)
        self.q.update(first=None, first_after=None, first_real=None)
        del self.t["first_capture"], self.t["first_signal"]
        data = self.inspect()
        self.assertEqual(data["use"], "aborted")
        self.assertIsNone(data["first_capture"])
        self.assertIsNone(data["first_real_unused"])

    def test_published_but_never_returned(self):
        self.abort(38)
        d = self.inspect()
        self.assertTrue(d["first_real_unused"])
        self.assertIsNone(d["source"])
        self.assertNotIn("ends", d)

    def test_return_permission_on_aborted_call(self):
        self.abort(38)
        self.g = {"point": "return", "call": 3}
        with self.assertRaisesRegex(ValueError, "unwitnessed"):
            self.inspect()

    def with_rejection(self):
        f = self.add_next(cached=True)
        self.f["source_read"] = None
        f["entry"].update(cache={"changed": False}, call=3)
        f["rejected"] = 3
        refused = dict(
            self.raw, end=50, min_seq=2, marked_call=3, result=4, entry_to_reject=6
        )
        self.s["generations"] = [{"number": 1, "start": 51, "end": 53, "boundary": 10}]
        g = frame(4, 55, 65)
        g["entry"], g["output"] = encode(66, 4, 4)
        g["output"].update(source_start=55, generation=1, signal_generation=1)
        g["source_read"] = 3
        self.s["frames"].append(g)
        self.q.update(
            minimum=2,
            purpose="verify",
            first=3,
            first_after=3,
            first_real=4,
            action=7,
            check=1,
            rejections=[refused],
        )
        self.raw.update(min_seq=2, generation=1)
        self.finish(72, 4, 4)
        return refused

    def test_rejected_old_source_before_valid_read(self):
        self.with_rejection()
        data = self.inspect()
        self.assertEqual(data["first_real"], 4)
        (r,) = data["rejections"]
        self.assertEqual((r["frame"], r["source"]), (3, 2))
        self.assertEqual(r["to_valid_return"], 22)
        self.assertTrue(r["same_call"])

    def test_prior_mark_is_not_same_call(self):
        r = self.with_rejection()
        r["marked_call"] = self.s["frames"][2]["entry"]["call"] = 2
        self.assertFalse(self.inspect()["rejections"][0]["same_call"])

    def test_rejected_then_cleanup(self):
        self.with_rejection()
        self.invalidate("verify", "cleanup", ["obsolete"])
        (r,) = self.inspect()["rejections"]
        self.assertEqual(r["to_raw_return"], 22)
        self.assertIsNone(r["to_valid_return"])

    def test_duplicate_rejection(self):
        self.with_rejection()
        self.q["rejections"] *= 2
        with self.assertRaisesRegex(ValueError, "rejected reuse"):
            self.inspect()

    def test_rejection_after_generation_advance(self):
        self.with_rejection()["end"] = 54
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.inspect()

    def test_rejecting_fresh_source_fails(self):
        self.with_rejection()
        self.q["minimum"] = self.raw["min_seq"] = 1
        self.q.update(first=2, first_after=2, first_real=2)
        with self.assertRaisesRegex(ValueError, "stale source"):
            self.inspect()

    def test_rejected_unmatched_call(self):
        self.with_rejection()
        self.s["frames"][2]["rejected"] = 4
        with self.assertRaisesRegex(ValueError, "rejected reuse"):
            self.inspect()
