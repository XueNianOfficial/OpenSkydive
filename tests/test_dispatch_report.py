"""Reduced artificial projections. No images, measurements, control loop or model."""

from dataclasses import asdict
from json import loads
from pathlib import Path
from unittest import TestCase

from openskydive.check_forward.plan import schedule, sessions
from openskydive.dispatch_study.actions import (
    commands,
    delivery,
    dispatches,
    interruption,
)
from openskydive.dispatch_study.report import (
    FIXTURE,
    SCORES,
    diagnose,
    header,
    locate_capture,
)
from openskydive.dispatch_study.writer import authority

PLAN = Path(__file__).resolve().parents[1] / "research" / "CHECK_FORWARD_PLAN.json"
MS = 1_000_000
US = 1_000


def bundle(data, verified=("P01F",), *, writer_ms=1):
    spec = loads(data)
    series = []
    for assignment in sessions(spec):
        name = assignment[0] + assignment[3]
        releases, tasks = schedule(spec, assignment)
        messages = [m.value for m in releases if m.kind == "request"]
        rows = [
            {
                **asdict(task),
                "expected_commands": list(msg.commands),
                "status": "not_launched",
                "times": {},
                **dict.fromkeys(SCORES, 0),
            }
            for task, msg in zip(tasks, messages, strict=True)
        ]
        s = {
            "name": name,
            "verified": name in verified,
            "artificial_fixture": True,
            "rows": rows,
        }
        if s["verified"]:
            trace(s, writer_ms)
        series.append(s)
    return {
        "format": "openskydive.dispatch_study.fixture.v1",
        "source": FIXTURE,
        "study": FIXTURE,
        "artificial_fixture": True,
        "unit": "ns",
        "origin": "T0",
        "sessions": series,
    }


def trace(s, writer_ms):
    """Create only the fields used by the diagnostics. Two requests exercise actions."""
    s.update(
        events=[],
        releases=[],
        versions=[{"version": n} for n in (1, 2, 3)],
        journal_offset=-MS,
        producer_end={"closing_at": 11_000 * MS},
        frames=[],
        generations=[],
        calls=[],
        actions=[],
        pages=[],
        trusted=[],
        commands=[],
        delta=[],
    )
    rows = s["rows"]
    for i, row in enumerate(rows):
        v = len(s["versions"]) + 1
        a, close = row["due"] + 500 * US, row["close"]
        planned = rows[i + 1]["due"] if i % 2 == 0 else close
        until = planned + 500 * US if i % 2 == 0 else close
        row.update(
            version=v,
            status="setup_failed",
            calls=[],
            actions=[],
            commands=[],
            command_prefix=[],
            raw_proposals=[],
            proposals=[],
            harm={},
            prefix_complete=False,
            settle_blocks=[],
            writer_wait=220 * US,
        )
        t = row["times"]
        t.update(
            d=row["due"],
            wake=a - 5 * US,
            arrival=a,
            notify=a + 50 * US,
            notify_end=a + 70 * US,
            receive=a + 100 * US,
            register_start=a + 120 * US,
            submit=a + 140 * US,
            registered=a + 160 * US,
            register_end=a + 180 * US,
            wait_end=a + 400 * US,
            invalidated=until + 140 * US,
            actual_until=until,
            planned_until=planned,
            until=until,
            close=close,
        )
        s["releases"].append(
            dict(
                serial=i,
                kind="request",
                slot=i // 2,
                due=t["d"],
                inserted=a,
                wake=t["wake"],
                notified=t["notify"],
                notify_end=t["notify_end"],
            )
        )
        s["versions"].append(
            dict(
                purpose="external",
                version=v,
                submitted_at=t["submit"],
                registered_at=t["registered"],
                invalidated_at=t["invalidated"],
            )
        )
        shared = {"request": i, "slot": i // 2, "serial": i}
        s["events"].extend(
            (
                dict(kind="received", at=t["receive"], **shared),
                dict(
                    kind="registered",
                    start=t["register_start"],
                    at=t["register_end"],
                    version=v,
                    **shared,
                ),
            )
        )
        if i not in (2, 3):
            s["events"].append(dict(kind="setup_failed", request=i, at=t["wait_end"]))
        if i % 2:
            s["versions"].append(
                dict(version=v + 1, purpose="slot_close", submitted_at=t["invalidated"])
            )
            s["events"].append(
                dict(
                    kind="registered", request=None, version=v + 1, at=close + 180 * US
                )
            )
            row["revision"] = {
                "prior": i - 1,
                "invalidated": t["submit"],
                "blocked": None,
                "handled": None,
                "settled": None,
                "released": None,
                "input_calls": 0,
                "stage": "registered",
                "interruption": "setup_failed",
                "before_input": False,
                "in_flight": False,
                "already_complete": False,
                "intercepted": False if rows[i - 1]["code"] in ("O", "X") else None,
            }
    for i in (2, 3):
        work(s, rows[i], writer_ms)
    s["events"].sort(key=lambda item: item["at"])
    for n, event in enumerate(s["events"]):
        event["id"] = n


def work(s, row, writer_ms):
    i, v, t = row["request"], row["version"], row["times"]
    save = row["code"] == "X"
    start = t["arrival"] + (writer_ms if save else 41) * MS
    at = start + (28_800 if row["arm"] == "F" else 29_000) * US
    u = s["rows"][3]["times"]["arrival"]
    k = len(s["actions"])
    seq = k + 1
    kind = "save" if save else "open"
    row.update(
        status="in_flight" if save else "correct",
        writer_wait=start - t["register_end"],
        calls=[k],
        actions=[k],
        command_prefix=row["expected_commands"].copy(),
        prefix_complete=True,
    )
    t.update(
        work=start,
        wait_end=start,
        read_entry=start + 2 * US,
        first_capture=start + 11 * MS,
        first_signal=start + 22_300 * US,
        read=start + 23 * MS,
        proposal=start + 24_500 * US,
        issue=at,
        sent=at + 7 * MS,
    )
    if save:
        row["in_flight"] = True
        t.update(
            mutation=u + 5 * MS,
            apply=u + 6 * MS,
            handled=u + 32 * MS,
            settle_start=u + 33 * MS,
            settle_end=u + 39 * MS,
            release=u + 40 * MS,
        )
    else:
        row.update(Y=1, T_a=1, T_d=1, settle_blocks=[[2, 6 * MS]])
        old = s["rows"][2]["times"]
        row["revision"].update(
            stage="verifying",
            interruption="delivered",
            input_calls=3,
            handled=old["handled"],
            settled=old["settle_end"],
            released=old["release"],
            in_flight=True,
            intercepted=False,
        )
        t.update(
            ready=start + 26 * MS,
            open_issue=at,
            open_sent=t["sent"],
            mutation=at + 5 * MS,
            apply=at + 6 * MS,
            accept_raw=at + 32 * MS,
            accept=at + 32 * MS,
            completion=at + 33 * MS,
            handled=at + 33 * MS,
            settle_start=at + 34 * MS,
            settle_end=at + 35 * MS,
            release=at + 36 * MS,
        )

    t["first_apply"] = t["apply"]

    def event(name, when, **fields):
        s["events"].append(dict(kind=name, request=i, at=when, **fields))

    def guard(point, when, **fields):
        permission = dict(
            at=when,
            finished=when + US,
            request=i,
            owner=v,
            version=v,
            latest=i,
            close=t["close"],
            stopped=False,
            reasons=[],
        )
        event("guard", when + 2 * US, point=point, permission=permission, **fields)

    event(
        "worker_guard",
        start - US,
        checked=start - 2 * US,
        version=v,
        current=v,
        latest=i,
        reasons=[],
    )
    event("acquire", start, version=v)
    capture(s, row, k, seq)
    guard("return", t["read"] + 2 * US, call=k)
    for n, code in enumerate(row["expected_commands"]):
        begin = start + (24 + n) * MS
        guard("proposal", begin + US, call=k, command=code)
        guard("command_state", begin + 400 * US, call=k, command=code)
        proposal = 12 if save else 1
        raw = dict(event=code, proposal=proposal)
        row["proposals"].append(proposal)
        row["raw_proposals"].append({**raw, "retained": True})
        row["commands"].append(len(s["commands"]))
        s["commands"].append(
            {
                **raw,
                "purpose": {5: "pause", 4: "select", 6: "resume"}[code],
                "version": v,
                "seq": seq,
                "start": begin,
                "end": begin + 500 * US,
            }
        )
        s["delta"].append(
            {
                **raw,
                "request": i,
                "kind": "command",
                "call": k,
                "seq": seq,
                "begin": begin + 2 * US,
                "return": begin + 400 * US,
                "start": begin + 50 * US,
                "end": begin + 300 * US,
                "advance": True,
            }
        )
    guard("dispatch", at - 10 * US, action=k, frame=seq, operation=kind)
    for key in ("handled", "settle_start", "settle_end", "release"):
        event(key, t[key], version=v)
    inputs = []
    for n, name in enumerate(("Control+a", "insert", "Enter") if save else ("click",)):
        begin = at + (n + 1) * MS
        inputs.append(len(s["pages"]))
        s["pages"].append(
            dict(
                kind="input",
                id=inputs[-1],
                slot=i // 2,
                action=k,
                input=name,
                start=begin,
                end=begin + 100 * US,
            )
        )
    if save:
        value = "draft"
        proof = dict(type="keydown", field=True, focused=True, value=value)
    else:
        value = [20, 10]
        proof = dict(type="click", field=False, button=0, x=20, y=10)
    s["trusted"].append(dict(ordinal=k, trusted=True, **proof))
    s["pages"].append(
        dict(
            kind="take",
            slot=i // 2,
            action=k,
            at=prior_end(s),
            end=at + 4 * MS,
            value=value,
        )
    )
    s["pages"].append(
        dict(kind="append", slot=i // 2, action=k, at=at + 4_100 * US, ordinal=k)
    )
    s["pages"].append(
        dict(
            kind="increment",
            slot=i // 2,
            action=k,
            before=t["mutation"] - US,
            at=t["mutation"],
        )
    )
    fact = dict(
        inputs=inputs,
        applied=t["apply"],
        mutation_start=t["mutation"] - US,
        mutation=t["mutation"],
        blocked=False,
        delivery=dict(
            ordinal=k,
            interval=[begin, at + 4 * MS],
            order=["live", "live"],
            trusted=True,
        ),
    )
    s["actions"].append(
        dict(
            id=k,
            request=i,
            version=v,
            kind=kind,
            seq=seq,
            issue=at,
            sent=t["sent"],
            fact=fact,
        )
    )


def prior_end(s):
    return s["pages"][-1]["end"] + US


def capture(s, row, k, seq):
    t = row["times"]
    w = t["work"]
    a = w + MS
    entry = w + 11_100 * US
    s["frames"].append(
        dict(
            seq=seq,
            start_ns=a,
            frame_start=a,
            start=a + US,
            cdp_end=a + 8 * MS,
            decode_start=a + 8_100 * US,
            decode_end=a + 9 * MS,
            returned=a + 9_900 * US,
            frame_end=t["first_capture"],
            end_ns=t["first_capture"],
            source_read=k,
            entry=dict(entry_seq=seq, at=entry, result=seq, source=seq),
            output=dict(
                entry_seq=seq,
                entry=entry,
                seq=seq,
                source=seq,
                source_start=a,
                generation=0,
                signal_generation=0,
                signal_closing=False,
                reason="normal",
                start=w + 11_200 * US,
                worker=dict(start=w + 12 * MS, end=w + 22 * MS),
                end=w + 22_200 * US,
                published_at=t["first_signal"],
            ),
        )
    )
    s["calls"].append(
        dict(
            id=k,
            request=row["request"],
            version=row["version"],
            action=None,
            check=None,
            purpose="initial",
            minimum=0,
            first=seq,
            first_after=seq,
            first_real=seq,
            after=w + US,
            start=t["read_entry"],
            exit=t["read"],
            frame=seq,
            source=seq,
            read=k,
            returned=t["read"] + US,
            classified=t["read"] + 5 * US,
            error=None,
            use="available",
            valid=True,
            strict=True,
            used=seq,
            effective_source=seq,
            effective=t["read"],
            rejections=[],
            raw=dict(
                seq=seq,
                source=seq,
                min_seq=0,
                start=t["read_entry"],
                end=t["read"],
                after=w + US,
                boundary=w + US,
                generation=0,
            ),
        )
    )


class Report(TestCase):
    def setUp(self):
        self.data = PLAN.read_bytes()
        self.b = bundle(self.data)
        self.s = self.b["sessions"][0]
        self.x, self.u = self.s["rows"][2:4]

    def report(self):
        return diagnose(self.data, self.b)

    def test_reduced_projection_preserves_all_positions(self):
        result = self.report()
        self.assertTrue(result["artificial_fixture"])
        self.assertEqual(len(result["rows"]), 480)
        self.assertEqual(len(result["pairs"]), 240)
        self.assertEqual(result["complete_pairs"], 0)
        self.assertTrue(all(p["dispatch"]["a"] is None for p in result["pairs"]))
        c = result["arms"]["C"]
        self.assertEqual(c["assigned"], 240)
        self.assertEqual(c["d"]["crossing"], {"unverified": 240})
        self.assertIsNone(c["d"]["dispatch"]["p95_x100"])
        self.assertEqual(c["d"]["stages"]["issue"]["progress"], {"not_launched": 240})

    def test_one_paired_artificial_session(self):
        result = diagnose(self.data, bundle(self.data, ("P01F", "P01C")))
        self.assertEqual(result["complete_pairs"], 1)
        x = result["pairs"][2]
        self.assertEqual(x["dispatch"], {"a": -200 * US, "d": -200 * US})
        self.assertEqual(x["spans"]["dispatch"], -200 * US)
        self.assertEqual(x["spans"]["vision"], 0)
        self.assertIsNone(result["pairs"][4]["spans"]["vision"])
        self.assertEqual(result["arms"]["C"]["a"]["crossing"]["dispatch"], 1)

    def test_expected_counts_and_subsets(self):
        f = self.report()["arms"]["F"]
        self.assertEqual(
            f["a"]["crossing"],
            {"unverified": 220, "no_dispatch": 18, "under30": 1, "writer": 1},
        )
        self.assertEqual(f["d"]["within"]["dispatch"], {"guard": 1})
        self.assertEqual(f["a"]["within"]["writer"], {"processing": 1})
        self.assertEqual(f["a"]["stages"]["issue"]["authorized_under30"], 1)
        self.assertEqual(f["scores"]["first30_a"], 0)
        self.assertEqual(f["by"]["route:save"]["assigned"], 96)
        self.assertEqual(f["by"]["route:cross"]["assigned"], 72)
        self.assertEqual(f["by"]["position:1"]["assigned"], 120)
        self.assertEqual(f["by"]["code:U"]["assigned"], 24)

    def test_crossing_and_drain_separate(self):
        row = self.report()["rows"][3]
        self.assertEqual(row["cuts"]["a"]["writer_overlap"], [2, "processing"])
        self.assertEqual(row["wait"]["parts"]["drain"], 6 * MS)
        self.assertEqual(row["wait"]["parts"]["other"], MS)
        self.assertEqual(row["wait"]["parts"]["processing"], 31_820 * US)
        self.assertEqual(row["wait"]["before"]["parts"]["processing"], 180 * US)

    def test_signed_revision_offsets_and_delivery(self):
        x, u = self.report()["rows"][2:4]
        d = u["revision"]["offsets"]
        self.assertLess(d["arrival"]["action_0_receipt_end"], 0)
        self.assertGreater(d["arrival"]["action_0_mutation_start"], 0)
        self.assertIsNone(d["arrival"]["old_commit"])
        self.assertEqual(d["d"]["old_release"], 40_500 * US)
        self.assertEqual(d["registered"]["old_release"], 39_840 * US)
        self.assertEqual(len(x["commands"]), 2)
        self.assertEqual(x["fine"]["dispatch"]["select"], MS)
        self.assertEqual(x["actions"][0]["receipt"]["status"], "authorized")
        self.assertEqual(x["actions"][0]["mutation"]["phases"], ["registered"] * 2)

    def test_missing_session_never_supplies_latency(self):
        self.b["sessions"][1]["rows"][0].update(
            status="missing_session", times={"issue": 0}
        )
        r = self.report()["rows"][20]
        self.assertEqual(r["progress"]["a"]["stages"]["issue"], "missing")
        self.assertIsNone(r["cuts"]["a"]["elapsed"])

    def test_unverified_cannot_earn_points(self):
        self.b["sessions"][1]["rows"][0]["Y"] = 1
        with self.assertRaisesRegex(ValueError, "credit"):
            self.report()

    def test_changed_plan_bytes(self):
        with self.assertRaisesRegex(ValueError, "plan"):
            diagnose(self.data + b"\n", self.b)

    def test_cannot_mix_study(self):
        self.x["study"] = "wait01"
        with self.assertRaisesRegex(ValueError, "assignment"):
            self.report()

    def test_cannot_relabel_fixture_as_real(self):
        self.b["study"] = "force01"
        with self.assertRaisesRegex(ValueError, "evidence scope"):
            header(self.b)

    def test_unknown_payload_with_real_metadata(self):
        b = {
            "study": "force01",
            "format": "openskydive.check_forward.public.v1",
            "source": "owned_headless_relay_cpu",
            "revision": "ae2f83344f8e2e12d85d82f9698838f5a73766eb",
            "sessions": [],
            "origin": "T0",
            "unit": "ns",
        }
        with self.assertRaisesRegex(ValueError, "source bytes"):
            header(b)

    def test_unmarked_fixture(self):
        del self.s["artificial_fixture"]
        with self.assertRaisesRegex(ValueError, "unmarked"):
            self.report()

    def test_bad_time_unit(self):
        self.b["unit"] = "ms"
        with self.assertRaisesRegex(ValueError, "nanoseconds"):
            self.report()

    def test_missing_session_or_position(self):
        s = self.b["sessions"].pop()
        with self.assertRaisesRegex(ValueError, "session count"):
            self.report()
        self.b["sessions"].append(s)
        self.s["rows"].pop()
        with self.assertRaisesRegex(ValueError, "session coverage"):
            self.report()

    def test_reordered_sessions(self):
        self.b["sessions"].reverse()
        with self.assertRaisesRegex(ValueError, "session order"):
            self.report()

    def test_boolean_cannot_match_position(self):
        self.s["rows"][1]["request"] = True
        with self.assertRaisesRegex(ValueError, "assignment"):
            self.report()

    def test_shifted_actual_until(self):
        self.x["times"]["actual_until"] += 1
        with self.assertRaisesRegex(ValueError, "limits"):
            authority(self.s)

    def test_invalidated_at_registration_instead_of_submission(self):
        self.x["times"]["invalidated"] = self.u["times"]["registered"]
        with self.assertRaisesRegex(ValueError, "limits"):
            authority(self.s)

    def test_unobserved_successor(self):
        e = next(e for e in self.s["events"] if e["kind"] == "guard")
        e["permission"]["latest"] = 3
        with self.assertRaisesRegex(ValueError, "insertion"):
            authority(self.s)

    def test_wrong_owner(self):
        e = next(e for e in self.s["events"] if e["kind"] == "guard")
        e["permission"]["owner"] += 1
        with self.assertRaisesRegex(ValueError, "permission"):
            authority(self.s)

    def test_stopped_writer(self):
        e = next(e for e in self.s["events"] if e["kind"] == "guard")
        e["permission"]["stopped"] = True
        with self.assertRaisesRegex(ValueError, "permission"):
            authority(self.s)

    def test_settle_claim_differs_by_one_ns(self):
        self.u["settle_blocks"][0][1] += 1
        with self.assertRaisesRegex(ValueError, "wait or drain"):
            self.report()

    def test_sender_sequence(self):
        self.s["releases"][2]["serial"] = 3
        with self.assertRaisesRegex(ValueError, "receipt identity"):
            authority(self.s)

    def test_missing_event(self):
        del self.s["events"][1]
        with self.assertRaisesRegex(ValueError, "event sequence"):
            authority(self.s)

    def test_orphan_call(self):
        self.x["calls"] = []
        with self.assertRaisesRegex(ValueError, "reassigned calls"):
            self.report()

    def test_unexpected_command_output(self):
        self.s["delta"][0]["advance"] = False
        with self.assertRaisesRegex(ValueError, "command output"):
            self.report()

    def test_proposal_is_not_second_command_end(self):
        self.x["times"]["proposal"] = self.s["commands"][1]["end"]
        with self.assertRaisesRegex(ValueError, "first proposal"):
            self.report()

    def test_discarded_select_does_not_move_proposal(self):
        self.x["commands"].pop()
        self.x["command_prefix"].pop()
        self.x["prefix_complete"] = False
        self.x["raw_proposals"][1]["retained"] = False
        self.s["delta"][1]["advance"] = False
        g = [e for e in self.s["events"] if e["request"] == 2 and e["kind"] == "guard"]
        exchange = [e for e in g if e["point"] == "command_state"][1]
        exchange["permission"]["reasons"] = ["superseded"]
        q = self.s["calls"][0]
        steps = commands(self.s, self.x, {**q, "call": q["id"]}, g)
        self.assertIsNone(steps[1]["retained_end"])
        self.assertEqual(steps[1]["discard"], ["superseded"])
        self.assertEqual(steps[0]["retained_end"], self.x["times"]["proposal"])

    def test_displacement_reread_retains_the_original_proposal(self):
        r = self.report()["rows"][3]
        self.s["actions"][1]["seq"] = 3
        g = [e for e in self.s["events"] if e.get("point") == "dispatch"][-1]
        g["frame"] = 3
        at = self.u["times"]["proposal"]
        reads = r["calls"] + [
            dict(purpose="reread", use="available", after=at + 1, exit=at + 3, frame=3)
        ]
        _, tail = dispatches(self.s, self.u, reads, [g], r["commands"])
        self.assertEqual(tail["reread"], at + 3)
        self.assertEqual(r["commands"][0]["retained_end"], at)

    def test_dispatch_wrong_frame(self):
        self.s["actions"][0]["seq"] += 1
        with self.assertRaisesRegex(ValueError, "action ownership"):
            self.report()

    def test_invented_delivery_at_sent(self):
        a = self.s["actions"][0]
        a["fact"]["delivery"]["interval"][1] = a["sent"]
        with self.assertRaisesRegex(ValueError, "receipt interval"):
            delivery(self.s, self.x, a)

    def test_interval_straddles_replacement(self):
        a = self.s["actions"][0]
        d = a["fact"]["delivery"]
        boundary = d["interval"][1]
        self.x["times"].update(actual_until=boundary, until=boundary)
        d["order"][1] = "queued"
        self.assertEqual(delivery(self.s, self.x, a)["receipt"]["status"], "unknown")

    def test_both_ends_late(self):
        a = self.s["actions"][0]
        d = a["fact"]["delivery"]
        boundary = d["interval"][0]
        self.x["times"].update(actual_until=boundary, until=boundary)
        d["order"] = ["queued", "queued"]
        self.assertEqual(delivery(self.s, self.x, a)["receipt"]["status"], "expired")

    def test_untrusted_receipt(self):
        a = self.s["actions"][0]
        a["fact"]["delivery"]["trusted"] = False
        self.s["trusted"][0]["trusted"] = False
        self.assertEqual(delivery(self.s, self.x, a)["receipt"]["status"], "unknown")

    def test_wrong_mutation_clock(self):
        a = self.s["actions"][0]
        a["fact"]["mutation_start"] += 1
        with self.assertRaisesRegex(ValueError, "mutation"):
            delivery(self.s, self.x, a)

    def test_unearned_interception(self):
        self.u["revision"]["input_calls"] = 0
        with self.assertRaisesRegex(ValueError, "revision identity"):
            self.report()

    def test_lost_key_focus(self):
        self.s["trusted"][0]["focused"] = False
        with self.assertRaisesRegex(ValueError, "receipt interval"):
            self.report()

    def test_click_cannot_be_substituted(self):
        self.s["trusted"][1]["x"] += 1
        with self.assertRaisesRegex(ValueError, "receipt interval"):
            self.report()

    def test_ordinal_must_be_linked_to_log(self):
        self.s["actions"][0]["fact"]["delivery"]["ordinal"] = 1
        with self.assertRaisesRegex(ValueError, "ordinal"):
            self.report()

    def test_missing_increment_for_flip(self):
        a = self.s["actions"][1]
        a["kind"] = "page"
        a["fact"]["mutation"] = None
        del a["fact"]["mutation_start"]
        self.s["pages"].pop()
        result = delivery(self.s, self.u, a)
        self.assertEqual(result["kind"], "page")
        self.assertIsNone(result["mutation"])
        self.assertIsNotNone(result["applied"])

    def test_two_inputs_without_enter(self):
        a = self.s["actions"][0]
        a["fact"].update(blocked=True, mutation=None, applied=None, delivery=None)
        a["fact"]["inputs"].pop()
        self.s["pages"] = self.s["pages"][:2]
        result = delivery(self.s, self.x, a)
        self.assertEqual(len(result["inputs"]), 2)
        self.assertIsNone(result["receipt"])

    def test_old_receipt_independent_of_end_of_dispatch(self):
        a = self.s["actions"][0]
        a["sent"] = self.u["times"]["arrival"] + 1
        result = delivery(self.s, self.x, a)
        self.assertEqual(result["receipt"]["status"], "authorized")
        self.assertLess(result["receipt"]["end"], result["sent"])

    def test_first_application_is_independent(self):
        self.u["times"]["first_apply"] -= 1
        with self.assertRaisesRegex(ValueError, "application endpoint"):
            self.report()

    def test_wrong_command_purpose(self):
        self.s["commands"][1]["purpose"] = "other_role"
        with self.assertRaisesRegex(ValueError, "substituted"):
            self.report()

    def test_only_credited_completion_gets_first30(self):
        self.x["first30_a"] = 1
        with self.assertRaisesRegex(ValueError, "first-dispatch"):
            self.report()

    def test_altered_intercepted_flag(self):
        self.u["revision"]["intercepted"] = True
        with self.assertRaisesRegex(ValueError, "revision identity"):
            self.report()

    def test_o_to_v_unstarted_old_writer(self):
        old, new = self.s["rows"][16:18]
        t, u = old["times"], new["times"]
        old["status"] = "unstarted"
        t["wait_end"] = t["until"]
        old["writer_wait"] = t["until"] - t["register_end"]
        blocked = t["blocked"] = t["first_denial"] = u["register_end"] + 1
        reasons = ["superseded", "obsolete"]
        out = next(
            e
            for e in self.s["events"]
            if e["kind"] == "setup_failed" and e["request"] == 16
        )
        out.update(kind="unstarted", at=blocked + 2, checked=blocked, reasons=reasons)
        self.s["events"].append(
            dict(
                kind="worker_guard",
                request=16,
                checked=blocked,
                at=blocked + 1,
                version=old["version"],
                current=new["version"],
                latest=17,
                reasons=reasons,
            )
        )
        self.s["events"].sort(key=lambda item: item["at"])
        for n, e in enumerate(self.s["events"]):
            e["id"] = n
        new["revision"].update(
            blocked=blocked,
            intercepted=True,
            before_input=True,
            interruption="before_input",
        )
        o, v = self.report()["rows"][16:18]
        self.assertEqual(o["cuts"]["a"]["phase"], "no_dispatch")
        self.assertEqual(o["progress"]["a"]["phase"], "registered")
        self.assertEqual(o["scores"]["Y"], 0)
        self.assertTrue(v["revision"]["intercepted"])
        times = v["revision"]["offsets"]["arrival"]
        self.assertEqual(times["old_done"], 180 * US + 1)
        self.assertIsNone(times["old_release"])

    def test_partial_input_only_with_witnessed_stop(self):
        at = self.u["times"]["arrival"]
        self.x["times"]["blocked"] = at
        reason = dict(point="invoke", latest=3, at=at, reasons=["superseded"])
        x = {
            "actions": [{"inputs": [0, 1], "receipt": None}],
            "grants": {"denials": [reason]},
        }
        self.assertEqual(interruption(self.x, at, x), "partial_input")
        reason["latest"] = 4
        self.assertEqual(interruption(self.x, at, x), "other_stop")

    def test_later_stop_cannot_replace_the_first(self):
        at = self.u["times"]["arrival"]
        self.x["times"]["blocked"] = at
        old = dict(point="invoke", latest=4, at=at, reasons=["superseded"])
        later = {**old, "latest": 3}
        x = {"actions": [], "grants": {"denials": [old, later]}}
        self.assertEqual(interruption(self.x, at, x), "other_stop")

    def test_host_interval_does_not_cover_journal_edge(self):
        initial = {
            "ends": {"to_source": 10, "capture": 20},
            "host_minus_journal": [1, -1],
            "host_spans": {"cdp": 6, "decode": 2},
        }
        for clock, phase in (
            (11, "outside_host_interval"),
            (17, "cdp"),
            (18, "decode"),
            (19, "decode"),
            (20, "outside_host_interval"),
        ):
            cut = {"detail": "capture", "cutoff": clock}
            self.assertEqual(locate_capture(initial, cut), phase)

    def test_await_split_preserves_exact_boundary(self):
        initial = {
            "ends": {"await_candidate": 30},
            "after": 14,
            "await_parts": {"remaining": 9, "next_start": 7},
        }
        for at, label in ((23, "remaining"), (24, "next_start")):
            cut = {"detail": "await_candidate", "cutoff": at}
            self.assertEqual(locate_capture(initial, cut), label)

    def test_vision_crossing_in_cdp(self):
        r = diagnose(self.data, bundle(self.data, writer_ms=22))
        f = r["arms"]["F"]
        self.assertEqual(f["a"]["within"]["vision"], {"capture": 1})
        self.assertEqual(f["a"]["capture"]["capture"], {"cdp": 1})
        self.assertEqual(f["vision"]["reader"]["observed"], 2)
        self.assertEqual(f["vision"]["capture"]["p50_x100"], 1000 * MS)
        self.assertEqual(f["initial"]["strict"], 2)
        self.assertEqual(f["initial"]["first_real_unused"], 0)

    def test_vision_crossing_in_forward(self):
        r = diagnose(self.data, bundle(self.data, writer_ms=13))
        for key in ("a", "d"):
            cut = r["rows"][2]["cuts"][key]
            self.assertEqual((cut["phase"], cut["detail"]), ("vision", "reader"))
            self.assertIsNone(cut["component"])

    def test_vision_cutoff_on_candidate_start(self):
        r = diagnose(self.data, bundle(self.data, writer_ms=29))
        cut = r["rows"][2]["cuts"]["a"]
        self.assertEqual(cut["detail"], "await_candidate")
        self.assertEqual(cut["component"], "next_start")

    def test_missing_worker_guard(self):
        self.s["events"] = [e for e in self.s["events"] if e["kind"] != "worker_guard"]
        for k, e in enumerate(self.s["events"]):
            e["id"] = k
        with self.assertRaisesRegex(ValueError, "worker guard"):
            self.report()

    def test_granted_worker_cannot_be_reported_as_unstarted(self):
        e = next(e for e in self.s["events"] if e["kind"] == "acquire")
        e["kind"] = "unstarted"
        with self.assertRaisesRegex(ValueError, "writer gate result"):
            self.report()
