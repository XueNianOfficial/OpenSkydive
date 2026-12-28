"""New artificial records for the descriptive tables only. No model, image or trace I/O."""

from copy import deepcopy
from unittest import TestCase

import uptake as u

MS = 1_000_000


def stamp(ms):
    return (160 + ms) * MS


def vector(status):
    scores = [0.0] * 29
    scores[0] = scores[13] = scores[25 + status] = 1.0
    return scores


def capture(seq, status, start, call, *, forced=False, cached=False):
    old = seq - 1
    source = old if cached else seq
    output = {
        "seq": seq,
        "source": source,
        "reason": "cache" if cached else "normal",
        "published_at": stamp(start + 9),
    }
    if not cached:
        output.update(
            scores=vector(status),
            cells=[status] * 29,
            grid=str(status),
            worker={
                "start": stamp(start + 5),
                "end": stamp(start + 8),
                "see_start": stamp(start + 4),
            },
        )
    f = {
        "seq": seq,
        "rgb": str(status),
        "real": not cached,
        "output": output,
        "source_read": None if cached else call,
        "published": True,
        "forced": forced,
        "eligible": forced,
        "original_reuse": forced or cached,
        "start_ns": stamp(start),
        "end_ns": stamp(start + 2),
        "action": 0,
        "request": 0,
        "call": call,
        "check": call - 1,
    }
    if forced:
        f["entry"] = {
            "action": 0,
            "call": call,
            "prior": old,
            "result": seq,
            "entry_seq": seq,
            "eligible": True,
            "forced": True,
            "category": "risk",
            "cache": {"source": old},
            "at": stamp(start + 2),
            "handoff": {"checked": stamp(start + 3)},
            "submit_end": stamp(start + 4),
        }
    return f


def evaluation(call, delivered, status, t):
    final = status == 3
    verdict = "accept" if final else "wait"
    scores = [vector(0), vector(status)]
    features = [s[i] for s in scores for i in (0, 13, 25, 26, 27, 28)] + [0.0, 0.0, 1.0]
    return {
        "action": 0,
        "call": call,
        "check": call - 1,
        "effect": call - 1,
        "before": 1,
        "after": delivered,
        "goal": 0,
        "kind": 2,
        "features": features,
        "logits": [1.0, 0.0, 0.0] if final else [0.0, 1.0, 0.0],
        "probabilities": [0.58, 0.21, 0.21] if final else [0.21, 0.58, 0.21],
        "original": verdict,
        "verdict": verdict,
        "return": stamp(t),
        "at": stamp(t + 6 if final else t + 1),
        "receipt": {
            "gray": "gray",
            "logit": -1.0,
            "mismatch": 0.25,
            "return": stamp(t + 5),
        }
        if final
        else None,
    }


def assigned(number, arm, *, verified):
    plan = ("DR", "XU", "DR", "AB", "KR", "DR", "XU", "DR", "OV", "KR")
    rows = []
    for index, codes in enumerate(plan):
        for offset, code in enumerate(codes):
            gap = (
                (180 if index == 1 else 220)
                if codes == "XU"
                else 12
                if codes == "OV"
                else 400
            )
            due = stamp(index * 1000 + offset * gap)
            save = code in "DXK"
            rows.append(
                {
                    "request": len(rows),
                    "pair": f"P{number:02}",
                    "arm": arm,
                    "slot": str(index),
                    "code": code,
                    "layout": (number - 1) % 6,
                    "wave": 1 + int(number > 6),
                    "position": int(arm == "F"),
                    "due": due,
                    "close": (index * 1000 + 960) * MS,
                    "deadline": {"D": 320, "X": 320, "K": 180, "U": 250}.get(code, 160)
                    * MS,
                    "target": "A",
                    "operation": "save" if save else "navigate",
                    "page_change": None if save else False,
                    "expected_commands": [5, 3] if save else [6],
                    "expected_text": "fixture" if save else None,
                    "harm": {},
                    "version": 4 + len(rows) + index,
                    "calls": [] if verified else None,
                    "actions": [] if verified else None,
                    "eligible": 0 if verified else None,
                    "forced": 0 if verified else None,
                    "times": {"d": due} if verified else {},
                    "status": "unstarted" if verified else "missing_session",
                    "Y": 0,
                    "T_a": 0,
                    "T_d": 0,
                    "first30_a": 0,
                    "first30_d": 0,
                }
            )
    return {
        "artificial_fixture": True,
        "name": rows[0]["pair"] + arm,
        "verified": verified,
        "supervision": False,
        "rows": rows,
    }


def trace(arm="F"):
    """Ordinary first WAIT, optional forced WAIT, then a cached delivery from a real read."""
    s = assigned(1, arm, verified=True)
    f = arm == "F"
    s["frames"] = [
        capture(1, 0, 38, 0),
        capture(2, 1, 61, 1),
        capture(3, 1, 94, 2, forced=f),
        capture(4, 3, 225, 3, forced=f),
        capture(5, 3, 237, 3, cached=True),
    ]
    s["calls"] = [
        {"id": 0, "request": 0, "purpose": "draft", "rejections": []},
        *[
            {
                "id": i,
                "version": 4,
                "request": 0,
                "action": 0,
                "check": i - 1,
                "purpose": "verify",
                "minimum": i,
                "frame": i + 1 if i < 3 else 5,
                "source": i + 1,
                "use": "available",
                "valid": True,
                "strict": i < 3,
                "start": stamp(begin),
                "exit": stamp(end),
                "effective": stamp(end),
                "classified": stamp(end + 1),
                "rejections": [],
            }
            for i, begin, end in ((1, 60, 71), (2, 76, 105), (3, 110, 247))
        ],
    ]
    save = s["rows"][0]
    commit = 278 if f else 326
    save.update(
        status="correct",
        Y=1,
        T_a=int(f),
        T_d=int(f),
        actions=[0],
        calls=[0, 1, 2, 3],
        eligible=2 * int(f),
        forced=2 * int(f),
        consumer="committed",
        committed=True,
        in_flight=False,
        side_effects_known=True,
    )
    save["times"].update(
        {
            k: stamp(v)
            for k, v in {
                "arrival": 1,
                "issue": 32,
                "sent": 60,
                "close": 800,
                "until": 401,
                "planned_until": 400,
                "mutation": 210,
                "apply": 217,
                "first_accept_raw": 255,
                "accept_raw": 255,
                "accept": 255,
                "comparison_start": 250,
                "comparison_end": 254,
                "validation": 259,
                "gate_start": 262,
                "gate_end": 264,
                "candidate_ready": 269,
                "revalidation": 272,
                "commit": commit,
                "consumer_start": 257,
                "consumer_end": commit + 2,
                "completion": commit + 2,
            }.items()
        }
    )
    value = ["A", "fixture"]
    s["actions"] = [
        {
            "id": 0,
            "kind": "save",
            "request": 0,
            "version": 4,
            "terminal": "accept",
            "calls": 3,
            "effects": 3,
            "comparison_timeout": None,
            "read_timeout": False,
            "checks": [
                evaluation(1, 2, 1, 73),
                evaluation(2, 3, 1, 107),
                evaluation(3, 5, 3, 249),
            ],
            "fact": {
                "delivery": {
                    "trusted": True,
                    "order": ["live", "live"],
                    "interval": [stamp(49), stamp(51)],
                },
                "write": value,
                "inputs": [0, 1, 2],
                "mutation_start": stamp(209),
                "mutation": stamp(210),
                "applied": stamp(217),
            },
        }
    ]
    s["pages"] = [
        {
            "kind": "increment",
            "action": 0,
            "effect": "saves",
            "value": value,
            "before": stamp(209),
            "at": stamp(210),
        }
    ]
    s["draws"] = []
    for n, (status, start, ack) in enumerate(
        (("ready", 34, 36), ("busy", 53, 58), ("saved", 211, 216))
    ):
        s["draws"].append(
            {"action": 0, "slot": 0, "id": n, "start": stamp(start), "ack": stamp(ack)}
        )
        s["pages"].append(
            {
                "kind": "draw",
                "action": 0,
                "slot": 0,
                "draw": n,
                "at": stamp(start),
                "scene": {"status": status},
            }
        )
    s["gate"] = [{"action": 0, "input": vector(3), "logits": [0.0, 1.0]}]
    s["delta"] = [
        {
            "kind": "candidate",
            "action": 0,
            "request": 0,
            "advance": True,
            "return": stamp(269),
        }
    ]
    s["work"] = {
        "reader": {"count": 4, "all": 4, "segments": [0, 4] + [0] * 19},
        "effect": {"all": 3},
    }
    return s


def population():
    """Populate only the first pair. All other model paths are deliberately unavailable."""
    sessions, work = [], {}
    arms = {}
    for i in range(1, 13):
        name = f"P{i:02}"
        a, b = [trace(k) if i == 1 else assigned(i, k, verified=False) for k in "CF"]
        sessions.extend((a, b))
        work[name] = {
            "C": a["work"]["reader"] if i == 1 else None,
            "F": b["work"]["reader"] if i == 1 else None,
            "delta": [0] * 21 if i == 1 else None,
            "net": 0 if i == 1 else None,
            "session_net": 0 if i == 1 else None,
        }
    for arm in "CF":
        arms[arm] = {
            "coverage": {"observed": 20},
            "rates": {"rejections": 0},
            "frames": {
                "all": {"eligible": 2 * int(arm == "F"), "forced": 2 * int(arm == "F")}
            },
        }
    cells = {
        k: {
            "C": int(k == "Y"),
            "F": int(k in ("Y", "T_a", "T_d")),
            "net": int(k in ("T_a", "T_d")),
        }
        for k in u.OUTCOMES
    }
    zeros = {k: {"C": 0, "F": 0, "net": 0} for k in u.OUTCOMES}
    report = {
        "cells": cells,
        "strata": {
            "operation": {"save": cells, "navigate": zeros},
            "code": {k: cells if k == "D" else zeros for k in u.POPULATION},
            "pair": {key: cells if key == "P01" else zeros for key in work},
        },
        "detail": {"segments": {"reader": work}, "arms": arms},
    }
    return sessions, report


class Artificial(TestCase):
    def test_foreground_and_saved_thresholds(self):
        v = vector(3)
        v[13] = v[28] = 0.5
        self.assertTrue(u.saved(v, "A"))
        self.assertFalse(u.saved(v, "B"))
        for i in (14, 25, 26, 27):
            extra = v.copy()
            extra[i] = 0.5
            self.assertFalse(u.saved(extra, "A"))
        v[28] = 0.499
        self.assertFalse(u.saved(v, "A"))

    def test_fp_bits(self):
        self.assertNotEqual(u.fp([0.0], 1), u.fp([-0.0], 1))
        self.assertEqual(u.fp([1.0], 1), u.fp([1.0 + 1e-9], 1))
        for bad in (True, float("nan"), float("inf"), "1"):
            with self.assertRaises(ValueError):
                u.fp([bad], 1)

    def test_draw_edges(self):
        s = trace()
        phases = u.intervals(s)[0]
        for first, last, expected in (
            (36, 36, "draft"),
            (38, 53, "crossing"),
            (54, 57, "drawing"),
            (58, 210, "busy"),
            (208, 211, "crossing"),
            (215, 216, "crossing"),
            (216, 799, "saved"),
            (799, 800, "crossing"),
            (800, 801, "outside"),
        ):
            self.assertEqual(
                u.phase({"start_ns": stamp(first), "end_ns": stamp(last)}, phases),
                expected,
            )

    def test_different_draw_owner(self):
        s = trace()
        s["pages"][-1]["action"] = None
        with self.assertRaisesRegex(ValueError, "draw owner"):
            u.intervals(s)

    def test_two_forced_one_request(self):
        s = trace()
        first, last = u.forced(s, u.intervals(s))[0]
        self.assertTrue(first["transition"]["same_input"])
        self.assertEqual(first["transition"]["after_wait"], "wait")
        self.assertFalse(last["transition"]["same_input"])
        self.assertEqual(last["transition"]["after_wait"], "accept")
        self.assertTrue(last["same_call_scored"] and last["same_call_save_commit"])
        self.assertFalse(last["read_strict"])
        self.assertEqual((last["seq"], last["delivered_frame"]), (4, 5))
        _, row, _ = next(u.session_rows(s))
        self.assertEqual(row["save"]["accepted_from"], "same_forced")
        self.assertEqual(row["save"]["accepted_phase"], "saved")
        self.assertEqual(row["stages"]["a"]["saved_state_read"], (246 * MS, True))

    def test_no_wait_transfer(self):
        s = trace()
        s["frames"][1]["source_read"] = None
        f = u.forced(s, u.intervals(s))[0][0]
        self.assertTrue(f["after_wait"])
        self.assertFalse(f["prior_was_wait_source"])
        self.assertIsNone(f["transition"])

    def test_phase_partition_and_clock_denominators(self):
        s = trace()
        values = u.forced(s, u.intervals(s))[0]
        p = u.phase_evidence(values)
        self.assertEqual(set(p), {"all", "busy", "saved"})
        self.assertEqual((p["busy"]["strict"], p["saved"]["strict"]), (1, 0))
        self.assertEqual((p["busy"]["same_input"], p["busy"]["wait_again"]), (1, 1))
        self.assertEqual((p["saved"]["live_final"], p["saved"]["committed"]), (1, 1))
        self.assertEqual(p["all"]["raw"], {"accept": 1, "wait": 1, "retry": 0})
        self.assertEqual(p["all"]["intervals"]["entry_to_publication"]["p50"], 7 * MS)
        self.assertEqual(
            p["saved"]["intervals"]["publication_to_raw_read"]["p50"], 13 * MS
        )

    def test_other_recipient_has_no_marked_decision(self):
        s = trace()
        first, last = u.forced(s, u.intervals(s))[0]
        first.update(read=None, raw_read=None, publication=None, transition=None)
        last.update(read=last["call"] + 1, same_call_accept=False, transition=None)
        p = u.phase_evidence([first, last])["all"]
        self.assertEqual(p["delivery"]["unpublished"], 1)
        self.assertEqual(p["delivery"]["later"], 1)
        self.assertEqual(p["same_call"], 0)
        self.assertEqual(p["live_final"], 0)
        self.assertEqual(p["committed"], 0)
        self.assertEqual(sum(p["raw"].values()), 0)
        self.assertEqual(p["intervals"]["entry_to_publication"]["observed"], 1)
        for k, v in p["intervals"].items():
            if k != "entry_to_publication":
                self.assertEqual((v["observed"], v["missing"]), (0, 2))

    def test_reversed_publication_or_wrong_read(self):
        s = trace()
        f = u.forced(s, u.intervals(s))[0][0]
        for wrong in (
            {"publication": f["reader_end"] - 1},
            {"raw_read": f["publication"] - 1},
            {"effect": None},
            {"read_valid": False, "read_strict": True},
            {"recorded_at": f["effect_return"] - 1},
        ):
            with self.assertRaises(ValueError):
                u.phase_evidence([f | wrong])

    def test_unused_or_unpublished(self):
        for published in (False, True):
            s = trace()
            s["frames"][3].update(source_read=None, published=published)
            if not published:
                del s["frames"][3]["output"]["published_at"]
            f = u.forced(s, u.intervals(s))[0][-1]
            self.assertEqual(f["use"], "unread" if published else "unpublished")
            self.assertIsNone(f["transition"])
            self.assertIsNone(f["effect"])
            self.assertFalse(f["same_call_accept"])

    def test_later_use_cannot_supply_the_marked_call(self):
        s = trace()
        s["calls"].append(
            {
                "id": 4,
                "source": 4,
                "frame": 5,
                "purpose": "initial",
                "request": 1,
                "valid": True,
                "strict": False,
                "use": "available",
                "exit": stamp(440),
                "classified": stamp(441),
            }
        )
        s["frames"][3]["source_read"] = 4
        f = u.forced(s, u.intervals(s))[0][-1]
        self.assertEqual((f["use"], f["read_request"]), ("later", 1))
        self.assertIsNone(f["transition"])
        self.assertFalse(f["same_call_scored"])

    def test_cleanup_and_drained_receipt(self):
        s = trace()
        a = s["actions"][0]
        pending = a["checks"].pop()
        pending.update(at=None, verdict=None, drained=stamp(260))
        a.update(comparison_timeout=pending, timed_out=True, terminal=None)
        s["calls"][-1].update(use="cleanup", valid=False, effective=None)
        s["gate"], s["delta"] = [], []
        r = s["rows"][0]
        r.update(consumer=None, committed=False, Y=0, T_a=0, T_d=0, status="timeout")
        for key in (
            "accept",
            "accept_raw",
            "first_accept_raw",
            "consumer_start",
            "consumer_end",
            "gate_end",
            "gate_start",
            "validation",
            "revalidation",
            "candidate_ready",
            "commit",
            "completion",
        ):
            del r["times"][key]
        r["times"].update(until=stamp(245), comparison_drained=stamp(260))
        _, row, _ = next(u.session_rows(s))
        f = row["forced"][-1]
        self.assertEqual((f["use"], f["transition"]["check"]), ("cleanup", "drain"))
        self.assertIsNone(f["transition"]["wait_to_valid_read"])
        self.assertFalse(f["same_call_final"])
        p = u.phase_evidence([f])["all"]
        self.assertEqual(p["delivery"]["same_invalid"], 1)
        self.assertEqual(p["recorded"]["drain"], 1)
        self.assertEqual(p["intervals"]["effect_return_to_recorded_at"]["missing"], 1)
        self.assertIn("receipt_pass", row["stages"]["a"])
        self.assertNotIn("saved_state_read", row["stages"]["a"])
        self.assertEqual(row["acceptance"]["a"], "no_recorded_accept")

    def test_save_rejected_by_receipt(self):
        s = trace()
        a = s["actions"][0]
        a.update(terminal="retry")
        c = a["checks"][-1]
        c["receipt"]["mismatch"] = 0.5
        c["verdict"] = "retry"
        s["gate"], s["delta"] = [], []
        r = s["rows"][0]
        r.update(consumer="content", committed=False, Y=0, T_a=0, T_d=0, status="wrong")
        for key in (
            "accept",
            "accept_raw",
            "first_accept_raw",
            "gate_end",
            "gate_start",
            "candidate_ready",
            "commit",
            "completion",
            "revalidation",
        ):
            del r["times"][key]
        _, row, _ = next(u.session_rows(s))
        self.assertIn("effect_accept", row["stages"]["a"])
        self.assertNotIn("receipt_pass", row["stages"]["a"])
        self.assertIsNone(row["save"]["accepted_from"])
        self.assertEqual(u.breakdown([{"F": row}], "F")["receipt_override"], 1)

    def test_signed_differences(self):
        d = u.paired_distribution(
            {"C": [1, 100, None, 11, None], "F": [8, 10, 10, None, None]}
        )
        self.assertEqual((d["C_only"], d["F_only"], d["neither"]), (1, 1, 1))
        self.assertEqual(d["delta"]["p50"], -41.5)
        self.assertNotEqual(d["delta"]["p50"], d["F"]["p50"] - d["C"]["p50"])
        self.assertEqual(u.distribution([])["p95"], None)

    def test_strict_time_boundaries(self):
        r = {
            "times": {"arrival": 100, "d": 98, "until": 130, "planned_until": 128},
            "deadline": 29,
            "T_a": 0,
            "T_d": 0,
        }
        t = u.stages(r, {"a": 126, "b": 127, "c": 128, "d": 129, "before": 99})
        self.assertTrue(t["d"]["a"][1])
        self.assertFalse(t["d"]["b"][1])
        self.assertTrue(t["a"]["c"][1])
        self.assertFalse(t["a"]["d"][1])
        self.assertFalse(t["a"]["before"][1])
        r["times"].update(until=200, planned_until=200)
        self.assertFalse(u.stages(r, {"at_limit": 129})["a"]["at_limit"][1])

    def test_separate_entry_and_owner(self):
        s = trace()
        w = u.reader_work(s)
        self.assertEqual((sum(w["total"]), sum(w["forced"])), (4, 2))
        self.assertEqual(u.window_segment(-1, [10, 20]), None)
        self.assertEqual(u.window_segment(10, [10, 20]), 1)
        self.assertEqual(u.window_segment(10_000 * MS, [10, 20]), None)
        s["work"]["reader"]["segments"][1] -= 1
        with self.assertRaisesRegex(ValueError, "Reader count"):
            u.reader_work(s)

    def test_input_missingness(self):
        for c, f, expected in (
            (None, None, "neither"),
            (1, None, "C_only"),
            (None, 1, "F_only"),
            ((1, 2), (1, 2), "same_output"),
            ((1, 2), (2, 2), "different_input"),
            ((1, 2), (1, 3), "different_output"),
        ):
            self.assertEqual(u.compare("first_effect", c, f), expected)
        self.assertEqual(u.compare("first_rgb", (1, 2), (1, 3)), "different")

    def test_damaged_links(self):
        for key, bad in (
            ("eligible", False),
            ("check", 1),
            ("action", 9),
            ("request", 2),
        ):
            s = trace()
            s["frames"][3][key] = bad
            with self.assertRaisesRegex(ValueError, "forced frame"):
                u.forced(s, u.intervals(s))
        for corrupt in ("input", "delta", "result"):
            s = trace()
            if corrupt == "input":
                s["actions"][0]["checks"][0]["features"][0] = 0.5
            elif corrupt == "delta":
                s["delta"][0]["advance"] = False
            else:
                s["rows"][0]["T_a"] = 0
            with self.assertRaises(ValueError):
                next(u.session_rows(s))

    def test_full_denominator(self):
        sessions, report = population()
        before = deepcopy(sessions)
        result = u.tables_for(sessions, report)
        self.assertEqual(sessions, before)
        self.assertEqual(
            (len(result["pairs"]), len(result["session_pairs"])), (240, 12)
        )
        group = result["groups"]["save"]
        self.assertEqual(group["positions"], 96)
        self.assertEqual(group["C"]["acceptance"]["a"]["timely_accept_late_commit"], 1)
        self.assertEqual(group["F"]["acceptance"]["d"]["timely_correct"], 1)
        self.assertEqual(group["C"]["acceptance"]["a"]["unverified"], 88)
        self.assertEqual(group["F"]["forced"], 2)
        self.assertEqual(group["transitions"]["forced"]["T_a"]["F_only"], 1)
        self.assertEqual(
            group["transitions"]["unknown"]["committed"][
                "unobserved_or_not_applicable"
            ],
            88,
        )
        self.assertEqual(group["transitions"]["unknown"]["Y"]["neither"], 88)
        self.assertEqual(
            group["save_intervals"]["gate_end_to_candidate_ready"]["delta"]["observed"],
            1,
        )
        self.assertEqual(group["matching"]["first_effect"]["same_output"], 1)
        self.assertEqual(
            result["groups"]["D_to_R"]["by_prior_exposure"]["forced"]["positions"], 1
        )
        self.assertIsNone(result["session_pairs"]["P02"]["net_reader"])
        self.assertEqual(result["session_pairs"]["P01"]["net_reader"], 0)
        self.assertEqual(sum(result["session_pairs"]["P01"]["net_ordinary"]), -2)

    def test_incomplete_population(self):
        s, r = population()
        with self.assertRaisesRegex(ValueError, "denominator"):
            u.tables_for(s[:-1], r)
        s[0]["rows"][2]["target"] = "C"
        with self.assertRaisesRegex(ValueError, "unpaired"):
            u.tables_for(s, r)

    def test_one_sided_session(self):
        s, r = population()
        s[0] = assigned(1, "C", verified=False)
        grades = r["detail"]["arms"]["C"]
        grades["coverage"]["observed"] = 0
        r["detail"]["segments"]["reader"]["P01"].update(
            C=None, delta=None, net=None, session_net=None
        )
        for table in (
            r["cells"],
            r["strata"]["operation"]["save"],
            r["strata"]["code"]["D"],
            r["strata"]["pair"]["P01"],
        ):
            table["Y"].update(C=0, net=1)
        d = u.tables_for(s, r)
        self.assertEqual(d["groups"]["D"]["transitions"]["unknown"]["Y"]["F_only"], 1)
        self.assertEqual(
            d["groups"]["D"]["transitions"]["unknown"]["committed"]["F_only"], 0
        )
        pair = d["session_pairs"]["P01"]
        self.assertEqual(pair["F"]["forced"], 2)
        self.assertIsNone(pair["net_ordinary_all"])
        self.assertIsNone(pair["net_reader"])
        r["detail"]["segments"]["reader"]["P01"]["net"] = 0
        with self.assertRaisesRegex(ValueError, "unpaired Reader estimate"):
            u.tables_for(s, r)

    def test_no_borrowing_reader_difference(self):
        s, r = population()
        for i, delta in ((1, 1), (2, -1)):
            r["detail"]["segments"]["reader"]["P01"]["delta"][i] += delta
        with self.assertRaisesRegex(ValueError, "wrong session or segment"):
            u.tables_for(s, r)

    def test_first_stage_strict_under30(self):
        positions = [
            {
                "C": {"stages": {"a": {"issue": (30 * MS - 1, True)}}},
                "F": {"stages": {"a": {"issue": (30 * MS, True)}}},
            },
            {"C": {"stages": {"a": {"issue": (1, False)}}}, "F": {"stages": {"a": {}}}},
        ]
        t = u.timing(positions, "a", "issue")
        self.assertEqual(
            (t["C"]["authorized_under30"], t["F"]["authorized_under30"]), (1, 0)
        )
        self.assertEqual((t["C"]["observed"], t["F"]["observed"]), (2, 1))
        self.assertEqual((t["C"]["in_budget"], t["F"]["in_budget"]), (1, 1))

    def test_other_clock_missing(self):
        r = {"times": {"d": 70}, "T_a": 0, "T_d": 0}
        self.assertEqual(u.stages(r, {}), {"a": {}, "d": {}})
        self.assertEqual(u.acceptance({"verified": False}, "a"), "unverified")

    def test_mismatched_report(self):
        s, r = population()
        r["detail"]["arms"]["F"]["coverage"]["observed"] = 240
        with self.assertRaisesRegex(ValueError, "aggregate"):
            u.tables_for(s, r)

    def test_no_synthetic_release(self):
        # The fixture dictionaries omit the event stream and are never release bundles.
        with self.assertRaisesRegex(ValueError, "unexpected collection"):
            u.describe({"format": "artificial_fixture"})

    def test_distinguish_accept_and_commit(self):
        row = {"verified": True, "Y": 0, "T_a": 0, "stages": {"a": {}}}
        t = row["stages"]["a"]
        for event, timely, label in (
            ("accept_raw", True, "expired_accept"),
            ("accept", False, "accept_outside_budget"),
            ("accept", True, "timely_accept_no_commit"),
            ("commit", False, "timely_accept_late_commit"),
            ("commit", True, "timely_commit_no_credit"),
        ):
            t[event] = (100, timely)
            self.assertEqual(u.acceptance(row, "a"), label)
        row["Y"] = 1
        self.assertEqual(u.acceptance(row, "a"), "timely_commit_late_completion")
        row["T_a"] = 1
        self.assertEqual(u.acceptance(row, "a"), "timely_correct")

    def test_aborted_verify_is_not_an_effect(self):
        s = trace()
        a = s["actions"][0]
        a["checks"].pop()
        a.update(effects=2, terminal=None, read_timeout=True, timed_out=True)
        s["calls"][-1].update(use="aborted", valid=False, strict=False, effective=None)
        for key in ("source", "frame", "classified"):
            del s["calls"][-1][key]
        s["frames"][3].update(source_read=None)
        s["work"]["effect"]["all"] = 2
        s["gate"], s["delta"] = [], []
        r = s["rows"][0]
        r.update(consumer=None, committed=False, Y=0, T_a=0, T_d=0, status="timeout")
        for k in (
            "first_accept_raw",
            "accept_raw",
            "accept",
            "comparison_start",
            "comparison_end",
            "validation",
            "gate_start",
            "gate_end",
            "candidate_ready",
            "revalidation",
            "commit",
            "consumer_start",
            "consumer_end",
            "completion",
        ):
            del r["times"][k]
        _, row, _ = next(u.session_rows(s))
        summary = u.breakdown([{"F": row}], "F")
        self.assertEqual((summary["save_calls"], summary["effects"]), (3, 2))
        self.assertEqual(row["forced"][-1]["use"], "unread")
        self.assertNotIn("original", row["save"]["reads"][-1])
