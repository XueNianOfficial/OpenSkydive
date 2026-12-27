"""The 15 fixed C1b preregistration synthetic controls, not C1/actual collection."""
from copy import deepcopy
from fractions import Fraction

import pytest

from openskydive.duplex.causal_ack_bounds import SCHEMA, audit_synthetic


class Fixture:
    """Explicit construction of semantic records; no browser, clock or actor."""
    run = "control"
    doc = run + "/document"
    clock = run + "/clock"
    origin = 1000.0
    action = run + "/action"
    capture = run + "/capture"
    source = run + "/source"
    consume = run + "/consume"

    def __init__(self, phase="race", schedule=(30, 32), delivery=62, race_notice_held=False):
        self.h, self.p, self.calls, self.notifications = [], [], [], []
        self.phase = phase
        self.host("frame_start", 40, "frame_start", self.capture)
        self.host("cdp_start", 45, "cdp_start", self.capture)
        self.host("cdp_end", 55, "cdp_end", self.capture)
        self.host("frame_end", 60, "frame_end", self.capture)
        self.host("publish", 61, "publication", self.source)
        self.host("consume", 65, "consume", self.consume)
        self.host("verify", 67, "verify_return", self.action)
        stale_id = self.run + "/stale_capture"
        self.host("prior_start", 15, "frame_start", stale_id)
        self.host("stale_gate", 32, "stale_gate", stale_id)
        self.host("prior_cdp_start", 33, "cdp_start", stale_id)
        self.host("prior_cdp_end", 34, "cdp_end", stale_id)
        self.host("stale_end", 35, "frame_end", stale_id)
        self.host("workers", 82, "workers_end", self.run)
        self.probe("before_layout", 1, 3)
        self.probe("initial_layout_ready", 4, 6)
        self.probe("before_click", 7, 9)
        click = self.page("click", "click", target="A")
        self.effect = self.page("effect", "effect", cause=click, outcome="applied",
                                target="A", layout=1, display=1)
        self.probe("after_click", 12, 14)

        if phase in ("early", "delivery_held"):
            times, purpose = (16, 20), "schedule_callback"
        elif phase == "callback_held":
            times, purpose = (68, 70), "release_callback"
        elif phase == "unanchored":
            times, purpose = (18, 20), "schedule_callback"
        else:
            times, purpose = schedule, "release_callback"

        schedule_id = self.call("schedule", purpose, *times)
        self.callback = self.page("callback", "callback", effect=self.effect,
                                  schedule=schedule_id, layout=1, display=1,
                                  current_layout=1, current_display=1)
        if phase in ("early", "delivery_held"):
            self.call("fence", "fence", 22, 25, witness=self.callback)
            self.probe("render_opportunity_ready", 26, 28)
            if phase == "delivery_held":
                release = self.call("release_notice", "release_notification", 68, 70)
                self.notice(72, "held", release)
            else:
                self.notice(31, "ordinary", None)
        elif phase == "callback_held":
            self.notice(72, "ordinary", None)
            self.probe("delayed_opportunity_after_verify", 73, 75)
        elif phase == "race":
            if race_notice_held:
                release = self.call("release_notice", "release_notification", 68, 70)
                self.notice(72, "held", release)
            else:
                self.notice(delivery, "ordinary", None)
        # unanchored intentionally creates no notification channel; all page
        # events, including the callback, and later drain are still present.
        self.call("drain", "drain", 76, 78, witness=self.callback)
        self.probe("after_owned_workers", 84, 86)
        self.page("complete", "complete")

        source = {"id": self.source, "run": self.run, "source": self.source,
                  "capture": self.capture, "generation": 3, "reason": "source",
                  "status": "published", "publication": self.hid("publish")}
        self.trace = {
            "schema": SCHEMA, "phase": phase, "run": self.run, "doc": self.doc,
            "clock": self.clock, "origin": self.origin, "complete": True,
            "host": self.h, "page": self.p, "calls": self.calls,
            "notifications": self.notifications, "effect": self.effect,
            "callback": self.callback, "workers_end": self.hid("workers"),
            "stale_capture": stale_id,
            "prior_acquisitions": [{"id": stale_id, "run": self.run, "doc": self.doc,
                                    "origin": self.origin, "start": self.hid("prior_start"),
                                    "gate": self.hid("stale_gate"), "cdp_start": self.hid("prior_cdp_start"),
                                    "cdp_end": self.hid("prior_cdp_end"), "end": self.hid("stale_end"),
                                    "disposition": "drained_capture_only", "observation": None}],
            "action": {"id": self.action, "run": self.run, "version": 1,
                       "click": click, "verify_return": self.hid("verify")},
            "capture": {"id": self.capture, "run": self.run, "doc": self.doc,
                        "origin": self.origin, "layout": 1, "display": 1,
                        "start": self.hid("frame_start"), "end": self.hid("frame_end"),
                        "cdp_start": self.hid("cdp_start"), "cdp_end": self.hid("cdp_end")},
            "source": source, "reading": deepcopy(source),
            "consume": {"id": self.consume, "run": self.run, "action": self.action,
                        "version": 1, "generation": 3, "capture": self.capture,
                        "source": self.source, "reading": self.source,
                        "host": self.hid("consume")},
        }
        self.resequence_host()

    def hid(self, name):
        return self.run + "/h/" + name

    def pid(self, name):
        return self.run + "/p/" + name

    def host(self, name, at, kind, ref=None, **extra):
        identity = self.hid(name)
        self.h.append({"id": identity, "at": at, "identity": self.clock, "kind": kind,
                       "ref": ref, **extra})
        return identity

    def page(self, name, kind, **extra):
        identity = self.pid(name)
        seq = len(self.p) + 1
        self.p.append({"id": identity, "at": float(seq), "seq": seq, "identity": self.doc,
                       "origin": self.origin, "kind": kind, **extra})
        return identity

    def call(self, name, purpose, send, receive, witness=None, label=None):
        op = self.run + "/rpc/" + name
        hsend = self.host(name + "_send", send, "rpc_send", op, purpose=purpose,
                          document=self.doc, origin=self.origin)
        hreceive = self.host(name + "_recv", receive, "rpc_receive", op, purpose=purpose,
                             document=self.doc, origin=self.origin)
        request = self.page(name + "_request", "request", ref=op, purpose=purpose)
        if purpose == "probe":
            witness = self.page(name + "_event", "probe", ref=op, label=label)
        elif purpose in ("schedule_callback", "release_callback"):
            witness = self.page(name + "_event", "schedule", ref=op,
                                effect=self.effect, mode=purpose)
        elif purpose == "release_notification":
            witness = self.page(name + "_event", "notice_release", ref=op, callback=self.callback)
        wseq = self.find(self.p, witness)["seq"]
        reply = self.page(name + "_reply", "reply", ref=op, purpose=purpose,
                          request=request, witness=witness, witness_seq=wseq)
        self.find(self.h, hreceive).update(reply=reply, reply_seq=self.find(self.p, reply)["seq"],
                                          witness=witness, witness_seq=wseq)
        call = {"id": op, "purpose": purpose, "send": hsend, "receive": hreceive,
                "request": request, "reply": reply, "witness": witness}
        if purpose == "probe":
            call["label"] = label
        self.calls.append(call)
        return witness

    def probe(self, label, send, receive):
        return self.call(label, "probe", send, receive, label=label)

    def notice(self, at, mode, release):
        nid = self.run + "/notice"
        event = self.page("notice", "notification", ref=nid, callback=self.callback,
                          mode=mode, release=release)
        receive = self.host("notice_recv", at, "notification_receive", nid,
                            document=self.doc, origin=self.origin, page_event=event,
                            page_seq=self.find(self.p, event)["seq"], callback=self.callback)
        self.notifications.append({"id": nid, "event": event, "receive": receive,
                                   "callback": self.callback, "mode": mode, "release": release})

    def resequence_host(self):
        # Synthetic recorder order is explicit (stable insertion for ties).
        self.h.sort(key=lambda row: row["at"])
        for seq, row in enumerate(self.h, 1):
            row["seq"] = seq

    def find(self, ledger, identity):
        return next(row for row in ledger if row["id"] == identity)

    def op(self, name):
        return next(row for row in self.calls if row["id"] == self.run + "/rpc/" + name)


def case(control):
    if control == "G01":
        return Fixture("delivery_held").trace
    if control == "G02":
        return Fixture("callback_held").trace
    if control == "G03":
        return Fixture("unanchored").trace
    if control == "G04":
        return Fixture("race", schedule=(30, 32), delivery=40).trace
    if control == "G05":
        return Fixture("race", schedule=(60, 62), delivery=66).trace
    if control == "G06":
        return Fixture("race", schedule=(30, 32), delivery=43).trace

    f = Fixture("early")
    if control == "G07":
        # Explicitly missing required completion-channel receipt, not p05.
        receive = f.op("fence")["receive"]
        f.h.remove(f.find(f.h, receive))
        f.resequence_host()
    elif control == "G08":
        f.find(f.h, f.op("fence")["receive"])["document"] = "control/other_document"
    elif control == "G09":
        f.notifications.append(deepcopy(f.notifications[0]))
    elif control == "G10":
        f.find(f.p, f.callback)["display"] = 2
    elif control == "G11":
        f.trace["consume"]["capture"] = "control/other_capture"
    elif control == "G12":
        op = f.op("fence")
        a, b = f.find(f.h, op["send"]), f.find(f.h, op["receive"])
        a["at"], b["at"] = b["at"], a["at"]
        f.resequence_host()
    elif control == "G13":
        f.find(f.p, f.callback)["at"] = 0.0
    elif control == "G14":
        # Each RPC's own send/receive interval is valid, but this late fence
        # request/reply and the earlier following page probe form a global cycle.
        op = f.op("fence")
        f.find(f.h, op["send"])["at"] = 73
        f.find(f.h, op["receive"])["at"] = 74
        f.resequence_host()
    elif control == "G15":
        # Rename all operation-purpose records, not its actual scheduling witness.
        op = f.op("schedule")
        op["purpose"] = "fence"
        for field, ledger in (("send", f.h), ("receive", f.h), ("request", f.p), ("reply", f.p)):
            f.find(ledger, op[field])["purpose"] = "fence"
    else:
        raise AssertionError(control)
    return f.trace


@pytest.mark.parametrize(("control", "expected", "extra"), [
    ("G01", "known_before", "late_delivery"),
    ("G02", "known_after", "late_callback"),
    ("G03", "valid_unresolved", "both_witnesses"),
    ("G04", "valid_unresolved", "upper_tie"),
    ("G05", "valid_unresolved", "lower_tie"),
    ("G06", "valid_unresolved", "cdp_only"),
    ("G07", "invalid", "missing rpc_receive"),
    ("G08", "invalid", "RPC receipt document"),
    ("G09", "invalid", "duplicate global evidence ID"),
    ("G10", "invalid", "callback revision"),
    ("G11", "invalid", "verification consume source mismatch"),
    ("G12", "invalid", "RPC chronology"),
    ("G13", "invalid", "page clock"),
    ("G14", "invalid", "causal graph cycle"),
    ("G15", "invalid", "wrong callback event"),
])
def test_preregistered_control(control, expected, extra):
    result = audit_synthetic(case(control))
    assert result["status"] == expected, result
    if expected == "invalid":
        assert extra in result["reason"], result
        return
    if extra == "late_delivery":
        assert result["notification_delivery"] == "known_after"
        assert result["phase_qualified"]
    elif extra == "late_callback":
        assert result["bounds"]["lower"] > 60
        assert result["phase_qualified"]
    elif extra == "both_witnesses":
        assert result["phase_qualified"] and result["notification_delivery"] is None
        event = result["callback_id"]
        assert Fraction(result["witnesses"]["before"][event]) < 40
        assert Fraction(result["witnesses"]["after"][event]) > 60
    elif extra == "upper_tie":
        assert result["bounds"]["upper"] == 40
    elif extra == "lower_tie":
        assert result["bounds"]["lower"] == 60
    elif extra == "cdp_only":
        assert result["cdp_status"] == "known_before"


# Supplemental review regressions. These are not G01-G15 or actual C1b rows.
@pytest.mark.parametrize(("kind", "when", "subject"), [
    ("consume", 66, "same_consume"),
    ("consume", 66, "new_consume"),
    ("frame_end", 60, "capture"),
    ("cdp_start", 45, "capture"),
    ("cdp_end", 55, "capture"),
    ("publication", 62, "source"),
    ("verify_return", 68, "action"),
    ("workers_end", 83, "run"),
    ("stale_gate", 32, "stale_capture"),
])
def test_review_reject_unbound_lifecycle_event(kind, when, subject):
    f = Fixture("delivery_held")
    ref = {
        "same_consume": f.consume, "new_consume": f.run + "/unregistered_consume",
        "capture": f.capture, "source": f.source, "action": f.action, "run": f.run,
        "stale_capture": f.trace["stale_capture"],
    }[subject]
    f.host("extra_" + kind, when, kind, ref)
    f.resequence_host()
    result = audit_synthetic(f.trace)
    assert result["status"] == "invalid" and "host lifecycle" in result["reason"], result


def test_review_reject_pick_later_duplicate_frame_start():
    # G06's U=43 is not before actual Frame.start=40. Keep both original
    # and forged later Frame starts; choosing the latter must not upgrade it.
    f = Fixture("race", schedule=(30, 32), delivery=43)
    assert audit_synthetic(f.trace)["status"] == "valid_unresolved"
    f.trace["capture"]["start"] = f.host("forged_frame_start", 44, "frame_start", f.capture)
    f.resequence_host()
    result = audit_synthetic(f.trace)
    assert result["status"] == "invalid" and "host lifecycle" in result["reason"], result


def test_review_reject_unmanifested_full_other_acquisition():
    f = Fixture("delivery_held")
    ref = f.run + "/unregistered_capture"
    for kind, at in (("frame_start", 36), ("stale_gate", 37), ("cdp_start", 38),
                     ("cdp_end", 39), ("frame_end", 39.5)):
        f.host("unregistered_" + kind, at, kind, ref)
    f.resequence_host()
    result = audit_synthetic(f.trace)
    assert result["status"] == "invalid" and "host lifecycle" in result["reason"], result


def test_review_retain_fully_manifested_prior_capture_and_publication():
    f = Fixture("delivery_held")
    before = audit_synthetic(f.trace)
    assert before["phase_qualified"] and before["status"] == "known_before"
    assert before["prior_acquisition_ids"] == [f.trace["stale_capture"]]
    prior = f.trace["prior_acquisitions"][0]
    oid = f.run + "/prior_observation"
    publication = f.host("prior_publication", 36, "publication", oid)
    prior.update(disposition="drained_unconsumed_published",
                 observation={"id": oid, "run": f.run, "capture": prior["id"],
                              "source": oid, "generation": 2, "reason": "source",
                              "status": "published", "publication": publication})
    f.resequence_host()
    after = audit_synthetic(f.trace)
    assert after["status"] == "known_before" and after["phase_qualified"]
    assert after["prior_acquisition_ids"] == [prior["id"]]


def test_review_race_held_notice_is_retained_as_deviation():
    f = Fixture("race", race_notice_held=True)
    result = audit_synthetic(f.trace)
    assert result["status"] == "valid_unresolved", result
    assert result["notification_delivery"] == "known_after"
    assert not result["phase_qualified"] and "unexpected held race notification" in result["phase_deviations"]
