"""Offline fixtures only: never imports the native runtime or opens a GUI."""
import unittest
from tools.duplex_trace_audit import audit, audit_trial, dist


def ev(at, kind, **extra):
    return {"at": at, "type": kind, "count": 1, **extra}


def row():
    return {"case": 42, "mode": "fixture", "success": True, "strict": False,
            "input_telemetry": "accepted_native_batches",
            "requests": [{"version": 1, "start": 0, "end": 20, "invalidated": 20,
                          "language": [0, 15]},
                         {"version": 2, "start": 21, "end": 50, "language": [25, 32]}],
            "preempt_at": 19, "vision_spans": [[5, 12], [27, 31]],
            "actions": [
                {"version": 1, "issue": 1, "sent": 23, "dispatched": False,
                 "input_events": [ev(3, "mouse_move"), ev(6, "mouse_down"),
                                  ev(12, "mouse_up"), ev(19, "mouse_move"),
                                  ev(22, "cleanup_mouse_up", cleanup=True)], "checks": []},
                {"version": 2, "issue": 24, "sent": 35, "dispatched": True,
                 "input_events": [ev(29, "key_down"), ev(30, "key_up"),
                                  ev(33, "unicode_down", count=0)],
                 "checks": [{"frame_start": 36, "at": 42, "seq": 5,
                             "prediction_source_start": 36, "prediction_source_seq": 5}]}]}


class TestTraceAudit(unittest.TestCase):
    def test_timestamp_and_partial_input_survive_cancel(self):
        r = audit_trial(row())
        self.assertEqual(r["gaps"], [])
        self.assertEqual(r["first_semantic_input_ms"], 6)
        self.assertEqual(r["accepted_batches"], 6)
        self.assertEqual(r["cleanup_batches_excluded"], 1)
        self.assertEqual(r["batches_in_vision_and_language"], 3)
        self.assertEqual(r["semantic_batches_in_vision_and_language"], 2)
        self.assertEqual(r["stale_batches_at_or_after_interrupt"], 1)
        self.assertEqual(r["stale_batches_tied_at_print_precision"], 1)
        self.assertEqual(r["captured_after_dispatch_ms"], [1])
        self.assertEqual(r["checked_after_dispatch_ms"], [7])

    def test_partial_missing_telemetry_does_not_invent_zero(self):
        data = row()
        del data["actions"][0]["input_events"]
        r = audit_trial(data)
        for k in ("first_semantic_input_ms", "accepted_batches", "batches_in_vision_and_language",
                  "stale_batches_at_or_after_interrupt"):
            self.assertIsNone(r[k])
        self.assertIn("no complete accepted-native event stream", r["gaps"])

    def test_input_span_intersects_but_receipts_do_not(self):
        d = row()
        d["actions"] = [{"version": 1, "issue": 1, "sent": 39, "dispatched": True,
                         "input_events": [ev(1, "mouse_down"), ev(39, "mouse_up")], "checks": []}]
        self.assertEqual(audit_trial(d)["batches_in_vision_and_language"], 0)

    def test_stale_frame_and_unknown_kind_report_gaps(self):
        d = row()
        d["actions"][1]["checks"][0]["frame_start"] = 34
        d["actions"][1]["safety_blocked"] = True
        d["actions"][0]["input_events"].append(ev(8, "new_backend_event"))
        r = audit_trial(d)
        self.assertEqual(r["stale_or_unordered_verification_checks"], 1)
        self.assertEqual(r["blocked_command_checks"], 1)
        self.assertIsNone(r["first_semantic_input_ms"])
        self.assertIn("unknown input kind: new_backend_event", r["gaps"])
        self.assertEqual(r["captured_after_dispatch_ms"], [])

    def test_no_actions_is_distinct_from_no_measurement(self):
        d = row()
        d["actions"] = []
        self.assertEqual(audit_trial(d)["accepted_batches"], 0)
        del d["input_telemetry"]
        self.assertIsNone(audit_trial(d)["accepted_batches"])

    def test_missing_compute_span_and_no_cutoff(self):
        d = row()
        d["preempt_at"] = None
        d["requests"][0]["invalidated"] = None
        del d["vision_spans"]
        r = audit_trial(d)
        self.assertIsNone(r["stale_batches_at_or_after_interrupt"])
        self.assertIsNone(r["batches_in_vision_and_language"])
        self.assertIsNotNone(r["first_semantic_input_ms"])

    def test_aggregate_denominators_and_quantiles(self):
        a, b = row(), row()
        b["case"] = 43
        b["requests"][-1]["end"] = 70
        b["success"] = False
        r = audit({"stage": 15, "trials": [a, b]})["summary"]["fixture"]
        self.assertEqual(r["eventual"], {"measured_trials": 2, "total": 1})
        self.assertEqual(r["strict"], {"measured_trials": 2, "total": 0})
        self.assertEqual(r["end_to_end_all"], {"n": 2, "p50_ms": 60.0, "p95_ms": 69.0})
        self.assertEqual(r["end_to_end_success"]["n"], 1)
        self.assertEqual(dist([]), {"n": 0, "p50_ms": None, "p95_ms": None})

    def test_feedback_language_span_is_a_real_host_interval(self):
        d = row()
        d["requests"][1]["language"] = []
        self.assertEqual(audit_trial(d)["batches_in_vision_and_language"], 1)
        d["requests"][1]["feedback"] = [{"start": 27, "end": 31, "tokens": 1}]
        self.assertEqual(audit_trial(d)["batches_in_vision_and_language"], 3)
        d["requests"][1]["feedback"][0].update(inference_start=30, inference_end=31)
        self.assertEqual(audit_trial(d)["batches_in_vision_and_language"], 2)
        self.assertEqual(audit_trial(d)["semantic_batches_in_vision_and_language"], 1)

    def test_send_brackets_are_not_whole_action_envelopes(self):
        d = row()
        self.assertIsNone(audit_trial(d)["accepted_host_send_bracket_overlap_ms"])
        d["actions"] = [{"version": 1, "issue": 1, "sent": 39, "dispatched": True,
                         "input_events": [ev(6, "mouse_down", issued_at=4),
                                          ev(13, "mouse_up", issued_at=11),
                                          ev(30, "key_down", issued_at=27),
                                          ev(31, "key_up", issued_at=29)], "checks": []}]
        # V+L windows are [5,12) and [27,31), accepted brackets intersect
        # for 1+1 ms and the union of [27,30] + [29,31], i.e. 4 ms.
        r = audit_trial(d)
        self.assertEqual(r["accepted_host_send_bracket_overlap_ms"], 6.0)
        self.assertEqual(r["batches_in_vision_and_language"], 2)

    def test_fresh_screenshot_does_not_make_stale_prediction_fresh(self):
        d = row()
        check = d["actions"][1]["checks"][0]
        check["prediction_source_start"] = 33
        r = audit_trial(d)
        self.assertEqual(r["stale_or_unordered_verification_checks"], 0)
        self.assertEqual(r["stale_prediction_source_checks"], 1)
        self.assertIn("stale/out-of-order visual prediction source", r["gaps"])
        del check["prediction_source_start"]
        r = audit_trial(d)
        self.assertEqual(r["unknown_prediction_source_checks"], 1)
        self.assertIn("missing visual prediction provenance", r["gaps"])

    def test_paired_mode_metrics_do_not_hide_unpaired_duplicate_or_failed_trials(self):
        a, b, missing, dup1, dup2 = row(), row(), row(), row(), row()
        a.update(mode="duplex_full", case=1, seed=11, success=False)
        b.update(mode="serial_ondemand", case=1, seed=11, success=True, strict=True)
        b["requests"][-1]["end"] = 60
        missing.update(mode="duplex_full", case=1, seed=99)
        dup1.update(mode="duplex_full", case=2, seed=22)
        dup2.update(mode="duplex_full", case=2, seed=22)
        result = audit({"stage": 15, "trials": [a, b, missing, dup1, dup2]})
        pair = result["paired_mode_comparisons"][0]
        self.assertEqual(pair["paired_case_seeds"], 1)
        self.assertEqual(pair["eventual"]["baseline_only"], 1)
        self.assertEqual(pair["strict"]["baseline_only"], 1)
        self.assertEqual(pair["all_pair_e2e_delta"]["p50_ms"], -10)
        self.assertEqual(pair["both_success_e2e_delta"]["n"], 0)
        self.assertEqual({p["reason"] for p in pair["incomplete_or_duplicate_pairs"]},
                         {"missing mode", "duplicate"})
        self.assertEqual(result["summary"]["duplex_full"]["n_trials"], 4)

    def test_no_other_stage_accepted(self):
        with self.assertRaises(ValueError):
            audit({"stage": 14, "trials": []})
