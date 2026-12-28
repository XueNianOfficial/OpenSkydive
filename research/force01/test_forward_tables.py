"""Artificial formatting checks only. Rendered strings never leave memory."""

from unittest import TestCase

import forward_tables as t
import uptake as u
from test_uptake import population


def work_sample():
    """Small invented values for CPU, service and integer-count formatting."""
    s, report = population()
    for row in s:
        row["stage"] = "verified" if row["verified"] else "missing"
        if not row["verified"]:
            continue
        row["cost"] = {
            "startup": 150_000_000,
            "shutdown": 90_000_000,
            "lifetime": 10_240_000_000,
            "cpu": 14_000,
            "cpu_parts": [11_000, 3_000],
            "lifetime_cpu": 16_000,
            "lifetime_parts": [12_000, 4_000],
            "endpoint_errors": [[-300_000, 0], [20_000, 5_000_000]],
            "endpoints_ok": True,
            "paint_changes": 2,
            "uncovered": 0,
            "checks": 3,
            "changed_checks": 2,
            "unpublished": 0,
            "published_not_used": 0,
            "cleanup": 0,
            "effective": 3,
            "strict": 2,
            "capture": 5,
            "reader": 4,
        }
        row["offline"] = {
            "counts": {
                "captures": 5,
                "paints": 3,
                "gates": 3,
                "reader": 4,
                "effect": 3,
                "receipt": 1,
                "gate": 1,
                "delta": 1,
            },
            "errors": {
                "pooled": 0.0,
                "effect_logits": 1e-6,
                "effect_probability": 2e-8,
                "mismatch": 3e-8,
            },
        }
        w = row["work"]
        for key in ("reader", "effect", "gate", "delta", "receipt", "capture"):
            total = row["offline"]["counts"][key if key != "capture" else "captures"]
            w[key] = {"count": total, "all": total, "segments": [0, total] + [0] * 19}
            if key != "capture":
                w[key].update(sum=total * 1000, union=total * 1000)
        w["all_model_intervals"] = {"sum": 10_000, "union": 9_000}
    return s, u.tables_for(s, report)


def artificial_counts():
    counts = {
        "n": 240,
        "C": 0,
        "F": 0,
        "net": 0,
        "C_only": 0,
        "F_only": 0,
        "both": 0,
        "neither": 240,
        "net_pp": 0.0,
    }
    return {k: counts.copy() for k in t.METRICS}


def missing_report():
    """All scores are zero. No synthetic evidence for a timing or safety claim."""
    cells = artificial_counts()
    unknown = {
        "n": 240,
        "observed": 0,
        "missing": 240,
        "p50": None,
        "p95": None,
        "max": None,
        "min": None,
    }
    times = {
        "C": unknown,
        "F": unknown,
        "delta": unknown,
        "C_only": 0,
        "F_only": 0,
        "neither": 240,
    }
    result = {
        "planned": 240,
        "curve": {str(n): 0 for n in (30, 100, 160, 180, 250, 320, 400)},
        "service": 0,
        "full_p50": None,
        "full_p95": None,
        "available": unknown,
    }
    arm = {
        "status": {"unknown": 240},
        "safety": {"unknown": 240},
        "wrong_proposals": 0,
        "harm": {"events": 0, "requests": 0, "pairs": 0, "identities": []},
        "completion": {"a": result, "d": result},
    }
    detail = {
        "sessions": 0,
        "coverage": {"observed": 0, "missing": 240},
        "actions": {"all": {"issue_observe": unknown}},
        "waits": {"wait_read": unknown},
        "rejections": {"entry_to_reject": unknown},
        "revisions": {},
    }
    for name, n in (("all", 120), ("U", 24), ("V", 12), ("U:180", 12), ("U:220", 12)):
        empty = {**unknown, "n": n, "missing": n}
        detail["revisions"][name] = {
            "planned": n,
            "observed": 0,
            "missing": n,
            "in_flight": 0,
            "intercepted": 0,
            "interruption": {},
            "writer_wait": empty,
            "drain": empty,
            "intervals": {str(i): empty for i in range(39)},
        }
    labels = ("clear", "harm", "unknown")
    matrix = {c: {f: 240 if c == f == "unknown" else 0 for f in labels} for c in labels}
    costs = ("capture", "reader", "cpu", "lifetime_cpu", "uncovered", "unpublished")
    return {
        "cells": cells,
        "planned": 240,
        "arms": {"C": arm, "F": arm},
        "eligible_for_review": False,
        "default_changed": False,
        "strata": {
            k: {"all": cells}
            for k in (
                "pair",
                "layout",
                "wave",
                "order",
                "operation",
                "route",
                "code",
                "slot",
                "first",
            )
        },
        "gates": {"cost_" + k: False for k in costs},
        "failed": sorted("cost_" + k for k in costs),
        "bounds": {
            k: {"layouts": [0] * 6, "net": 0, "interval": [0, 0], "delete": [0] * 6}
            for k in t.METRICS[:3]
        },
        "harm_pairs": {"C_by_F": matrix},
        "costs": None,
        "no_extra_work": None,
        "detail": {
            "arms": {"C": detail, "F": detail},
            "revision_to_issue": {"U": times, "V": times},
        },
        "clocks": {"arrival": {"issue": times}, "d": {"issue": times}},
        "release": times,
        "max_pair_release_difference": None,
    }


class Tables(TestCase):
    def test_missing_and_precision(self):
        self.assertEqual(t.ms(None), "—")
        self.assertEqual(t.ms(0), "0")
        self.assertEqual(t.ms(0.05), "0.00000005")
        self.assertEqual(t.ms(-29_999_999), "-29.999999")
        self.assertEqual(t.cell(False), "0")
        self.assertEqual(t.cell(True), "1")

    def test_unsafe_or_malformed_cells(self):
        for value in ("a|b", "b\nc", r"private\thing", "<tag>", "`code`", [], {}):
            with self.assertRaises(ValueError):
                t.cell(value)
        with self.assertRaisesRegex(ValueError, "columns"):
            t.table("a|b", [[1]])
        with self.assertRaises(ValueError):
            t.ms(float("inf"))

    def test_score_cells(self):
        s = artificial_counts()
        self.assertEqual(len(t.paired_cells([("all", s)]).splitlines()), 7)
        s["Y"]["net"] = 1
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            t.paired_cells([("all", s)])

    def test_all_positions_and_force_identities(self):
        s, r = population()
        result = u.tables_for(s, r)
        cases = t.cases(result)
        signals = t.attribution(result)
        self.assertEqual(cases.count("## P"), 12)
        self.assertEqual(
            sum(
                line.startswith("|") and line[1].isdigit()
                for line in cases.splitlines()
            ),
            480,
        )
        self.assertIn("0:D×2", signals)
        self.assertEqual(len(list(t.signals(result["pairs"]))), 2)
        result["pairs"][0]["F"]["forced"][1]["seq"] = 3
        with self.assertRaisesRegex(ValueError, "repeated"):
            t.attribution(result)

    def test_absent_audit(self):
        report = missing_report()
        primary = t.main_tables({"artificial_fixture": True, "report": report})
        self.assertIn("|unknown|0|0|240|", primary)
        self.assertIn("|cpu|—|—|—|—|0|", primary)
        self.assertNotIn("None", primary)
        report["harm_pairs"]["C_by_F"]["unknown"]["unknown"] -= 1
        with self.assertRaisesRegex(ValueError, "safety matrix"):
            t.main_tables({"artificial_fixture": True, "report": report})

    def test_revision_intervals(self):
        report = missing_report()
        s, r = population()
        groups = u.tables_for(s, r)["groups"]
        doc = t.clocks(report, groups)
        self.assertIn("|U:180|C|38|0|12|—|—|", doc)
        self.assertIn("|U:220|F|drain|0|12|—|—|", doc)
        del report["detail"]["arms"]["C"]["revisions"]["V"]["intervals"]["0"]
        with self.assertRaisesRegex(ValueError, "revision interval"):
            t.clocks(report, groups)

    def test_segments_and_lifetime(self):
        s, result = work_sample()
        rows = list(t.segment_rows(result))
        self.assertEqual(len(rows), 252)
        self.assertEqual(rows[1], ("P01", 1, "0:D", "160", "560", 4, 4, 2, -2, 0))
        self.assertEqual(rows[-1][-5:], (None,) * 5)
        self.assertEqual(result["session_pairs"]["P01"]["net_ordinary_all"], -2)
        doc = t.work_tables(s, result)
        self.assertIn("|P01C|150|90|10240|0.014|0.016|-0.3 / 0|0.02 / 5|1|", doc)
        self.assertIn("|P01F|5|3|3|4|3|1|1|1|0.0|1e-06|2e-08|3e-08|", doc)
        s[0]["cost"]["endpoint_errors"][1][1] += 1
        with self.assertRaisesRegex(ValueError, "accounting"):
            t.work_tables(s, result)

    def test_offline_coverage(self):
        s, result = work_sample()
        s[1]["offline"]["counts"]["effect"] -= 1
        with self.assertRaisesRegex(ValueError, "replay coverage"):
            t.work_tables(s, result)
        result["session_pairs"]["P01"]["F"]["forced_segments"][1] = 1
        with self.assertRaisesRegex(ValueError, "unbalanced Reader segment"):
            list(t.segment_rows(result))

    def test_changing_observation_and_budget(self):
        _, result = work_sample()
        groups = result["groups"]
        rows = list(t.deadline_counts(groups))
        row = next(r for r in rows if r[0] == "save" and r[2] == "completion")
        self.assertEqual(row[3:], ("1 / 95 / 0 / 0",) * 2 + ("1 / 95 / 1 / 0",) * 2)
        evidence = list(t.save_steps(result["pairs"]))
        self.assertEqual(len(evidence), 192)
        self.assertEqual(evidence[1][4:9], ("1 / 1 / 1",) * 3 + ("1 / 1", "1 / 1 / 1"))
        self.assertEqual(evidence[-1][4:9], (None,) * 5)
        groups["D"]["timings"]["a"]["issue"]["F"]["authorized_under30"] = 2
        with self.assertRaisesRegex(ValueError, "stage count"):
            list(t.deadline_counts(groups))

    def test_artificial_rows_cannot_render_as_formal(self):
        sessions, result = work_sample()
        with self.assertRaisesRegex(ValueError, "different study"):
            t.render(
                {
                    "source": "owned_headless_relay_cpu",
                    "study": "force01",
                    "format": "openskydive.check_forward.public.v1",
                    "unit": "ns",
                    "sessions": sessions,
                    "report": missing_report(),
                },
                result,
            )

    def test_marked_calls_by_capture_phase(self):
        _, result = work_sample()
        g = result["groups"]
        rows = list(t.phase_rows(g))
        d = [r for r in rows if r[0] == "D"]
        self.assertEqual([r[2] for r in d], ["all", "busy", "saved"])
        self.assertEqual(d[0][1:4], (4, "all", 2))
        self.assertEqual(d[0][5:8], ("2 / 0 / 1", "1 / 1 / 0", "1 / 1 / 0 / 0"))
        self.assertEqual(d[1][8:], ("1 / 1 / 1", "0 / 0"))
        self.assertEqual(d[2][8:], ("1 / 0 / 0", "1 / 1"))
        g["D"]["F"]["phases"]["all"]["committed"] = 0
        with self.assertRaisesRegex(ValueError, "capture phases"):
            list(t.phase_rows(g))

    def test_no_observed_forwards_is_distinct_from_no_audit(self):
        _, result = work_sample()
        g = result["groups"]
        rows = list(t.phase_rows(g))
        k = [r for r in rows if r[0] == "K"]
        self.assertEqual(len(k), 1)
        self.assertEqual(k[0][:4], ("K", 2, "all", 0))
        g["K"]["F"]["verified"] = 0
        self.assertFalse(any(r[0] == "K" for r in t.phase_rows(g)))
        self.assertIn("|K|24|0|—|—|—|—|—|—|—|—|", t.attribution(result))
