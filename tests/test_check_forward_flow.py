"""Hand-authored control paths. No loop, model, browser or elapsed-time measurement."""

from types import SimpleNamespace

import pytest

from openskydive.check_forward.flow import Progress


class Trace:
    """Small, explicit fragments of the writer's event, call and action tables."""

    def __init__(self, save=False, proposal=0):
        self.now = 100
        self.origin = 10
        self.row = {
            "request": 0,
            "version": 4,
            "code": "D" if save else "O",
            "operation": "save" if save else "navigate",
            "times": {"work": 100},
            "calls": [],
            "attempts": [],
            "actions": [],
            "commands": [],
        }
        self.by_owner = {0: []}
        self.j = {
            k: []
            for k in ("commands", "queries", "transactions", "attempts", "actions")
        }
        self.calls = []
        self.views = {}
        self.proposal = proposal
        self.audit = SimpleNamespace(
            tl=self,
            instructions={"D": [5, 3], "O": [3]},
            vision=SimpleNamespace(calls=self.calls),
            source=self.views.__getitem__,
        )

    def advance(self):
        self.now += 1
        return self.now

    def clock(self, stamp):
        return self.origin + stamp

    def stamp(self):
        return self.advance() - self.origin

    def group(self, i, kind):
        return [e for e in self.by_owner[i] if e["kind"] == kind]

    def event(self, i, kind):
        (e,) = self.group(i, kind)
        return e

    def add(self, kind, **fields):
        events = self.by_owner[0]
        events.append({"kind": kind, "id": len(events), "at": self.advance(), **fields})
        return self

    def guard(self, point, allowed=True, **fields):
        return self.add(
            "guard",
            point=point,
            permission={
                "at": self.advance(),
                "finished": self.advance(),
                "reasons": [] if allowed else ["superseded"],
            },
            **fields,
        )

    def read(self, purpose="initial", disposition="available"):
        self.guard("start_read", purpose=purpose)
        k = len(self.calls)
        q = {
            "id": k,
            "version": 4,
            "request": 0,
            "purpose": purpose,
            "after": self.stamp(),
            "start": self.stamp(),
            "exit": self.stamp(),
            "minimum": 0,
            "disposition": disposition,
            "check": None,
            "action": None,
        }
        self.row["calls"].append(k)
        self.calls.append(q)
        if disposition == "aborted":
            q["error"] = "TimeoutError"
        else:
            q.update(frame=k + 1, read=k, classified=self.advance())
            self.view(q["frame"])
        return self

    def view(self, seq, *visible):
        scores = [0.0] * 29
        for key in visible:
            scores[key] = 0.5
        self.views[seq] = {"scores": scores}
        return self

    def command(self, code, stop=None):
        self.guard("proposal", stop != "proposal", call=0, command=code)
        if stop != "proposal":
            self.guard("command_state", stop is None, call=0, command=code)
        if stop is None:
            self.row["commands"].append(len(self.j["commands"]))
            self.j["commands"].append(
                {"version": 4, "seq": 1, "event": code, "end": self.stamp()}
            )
        return self

    def query(self):
        self.read().command(3)
        self.j["queries"].append(
            {"version": 4, "initial_seq": 1, "proposal": self.proposal}
        )
        return self

    def ready(self):
        self.j["queries"][0]["ready"] = self.stamp()
        return self

    def reread(self, disposition="available"):
        self.attempt(1, "changed_view").guard("reread").read("reread", disposition)
        if disposition == "available":
            self.j["queries"][0]["reread_seq"] = 2
        return self

    def save(self, ambiguous=False):
        self.read().command(5).command(3)
        if not ambiguous:
            self.view(1, 13)
            self.j["transactions"].append({"goal": "A", "version": 4})
        return self

    def attempt(self, seq, reason="ready"):
        self.row["attempts"].append(len(self.j["attempts"]))
        self.j["attempts"].append(
            {
                "owner": 4,
                "seq": seq,
                "kind": self.row["operation"],
                "at": self.stamp(),
                "reason": reason,
            }
        )
        return self

    def dispatch(self, seq, operation, outcome="accept"):
        if operation != "save":
            self.view(seq, 0 if operation == "open" else 12).guard("locate", frame=seq)
        self.guard("dispatch", outcome != "denied", frame=seq, operation=operation)
        if outcome == "denied":
            return self
        a = {
            "seq": seq,
            "kind": operation,
            "version": 4,
            "issue": self.stamp(),
            "sent": self.stamp(),
            "checks": [],
        }
        self.row["actions"].append(len(self.j["actions"]))
        self.j["actions"].append(a)
        if outcome == "timeout":
            a["timed_out"] = True
        elif outcome == "blocked":
            a.update(input_blocked=True, interrupted=True)
        else:
            a["checks"].append({"seq": seq + 1, "at": self.stamp(), "verdict": outcome})
        return self

    def finish(self, status="handled", reason=None):
        if self.j["queries"]:
            self.j["queries"][0]["end"] = self.stamp()
        if status == "timeout":
            self.add("timeout")
        elif status == "withdrawn":
            self.add(status, point=reason)
        elif status == "unresolved":
            self.add(status, reason=reason)
        self.row["status"] = status
        self.add("handled")
        self.row["times"]["handled"] = self.now
        return self

    def check(self):
        Progress(self.audit, self.row).check()


@pytest.mark.parametrize("status", ["setup_failed", "unstarted"])
def test_inactive_position_has_no_work(status):
    t = Trace()
    t.row.update(status=status, times={})
    t.check()
    t.read("initial", "discard")
    with pytest.raises(ValueError):
        t.check()


@pytest.mark.parametrize("purpose", ["initial", "reread"])
@pytest.mark.parametrize("stop", ["denied", "discard", "aborted"])
def test_read_stop_before_any_new_proposal(purpose, stop):
    t = Trace()
    if purpose == "reread":
        t.query().attempt(1, "changed_view").guard("reread")
    if stop == "denied":
        t.guard("start_read", False, purpose=purpose).finish("withdrawn", "start_read")
    elif stop == "discard":
        t.read(purpose, stop).finish("withdrawn", "returned after revocation")
    else:
        t.read(purpose, stop).finish("timeout")
    t.check()
    assert not t.row["actions"] and len(t.row["commands"]) == int(purpose == "reread")
    t.row["status"] = "handled"
    with pytest.raises(ValueError):
        t.check()


@pytest.mark.parametrize("step", [0, 1])
@pytest.mark.parametrize(
    "stop,reason",
    [("proposal", "proposal"), ("command_state", "superseded during command")],
)
def test_expiry_inside_the_two_command_save(step, stop, reason):
    t = Trace(save=True).read()
    if step:
        t.command(5)
    t.command((5, 3)[step], stop).finish("withdrawn", reason)
    t.check()
    assert len(t.row["commands"]) == step
    t.group(0, "withdrawn")[0]["point"] = "dispatch"
    with pytest.raises(ValueError):
        t.check()


@pytest.mark.parametrize(
    "stop",
    [
        "ambiguous",
        "obsolete",
        "changed_view",
        "denied",
        "blocked",
        "timeout",
        "accept",
        "retry",
    ],
)
def test_save_endpoints(stop):
    t = Trace(save=True).save(stop == "ambiguous")
    if stop == "ambiguous":
        t.finish("unresolved", "foreground ambiguous")
    elif stop in {"obsolete", "changed_view"}:
        t.attempt(1, stop).finish()
    else:
        t.attempt(1).dispatch(1, "save", stop)
        if stop == "denied":
            t.finish("withdrawn", "dispatch")
        else:
            t.finish("timeout" if stop == "timeout" else "handled")
    t.check()
    t.j["transactions"].append({"version": 4, "goal": "B"})
    with pytest.raises(ValueError):
        t.check()


@pytest.mark.parametrize("again", [False, True])
@pytest.mark.parametrize(
    "stop",
    [
        "wait",
        "locate",
        "unresolved",
        "denied",
        "blocked",
        "timeout",
        "accept",
        "retry",
        "page",
        "obsolete",
        "budget",
    ],
)
def test_navigation_endpoints(again, stop):
    t = Trace(proposal=12 if stop == "wait" else 0).query()
    seq = 2 if again else 1
    if again:
        t.reread()
    t.attempt(seq).ready()
    if stop == "wait":
        t.finish()
    elif stop == "locate":
        t.guard("locate", False, frame=seq).finish("withdrawn", "locate")
    elif stop == "unresolved":
        t.guard("locate", frame=seq).finish("unresolved", "no target or page button")
    elif stop in {"page", "obsolete", "retry", "budget"}:
        if stop == "retry":
            t.dispatch(seq, "open", "retry")
        else:
            t.dispatch(seq, "page")
        if stop == "obsolete":
            t.attempt(seq + 1, "obsolete")
        elif stop == "budget":
            for n in (1, 2):
                t.attempt(seq + n).dispatch(seq + n, "open", "retry")
        else:
            t.attempt(seq + 1).dispatch(seq + 1, "open")
        t.finish()
    else:
        t.dispatch(seq, "open", stop)
        if stop == "denied":
            t.finish("withdrawn", "dispatch")
        else:
            t.finish("timeout" if stop == "timeout" else "handled")
    t.check()
    assert len(t.row["commands"]) == 1
    t.attempt(seq + 10)
    with pytest.raises(ValueError):
        t.check()


def test_displacement_has_only_one_reread():
    Trace().query().attempt(1, "obsolete").guard("reread", False).finish(
        "withdrawn", "reread"
    ).check()
    t = Trace().query().reread().attempt(2, "changed_view").finish()
    t.check()
    t.guard("reread").read("reread")
    with pytest.raises(ValueError):
        t.check()


@pytest.mark.parametrize(
    "change",
    [
        "no_initial",
        "no_permission",
        "no_dispatch",
        "order",
        "command_call",
        "bad_clock",
        "no_command",
        "no_attempt",
        "wrong_attempt",
        "reread",
        "missing_query",
        "no_ready",
        "wrong_action",
        "no_action",
        "terminal_wait",
        "premature_exit",
        "unexplained_suffix",
        "orphan_transaction",
        "wrong_version",
    ],
)
def test_no_silent_termination_or_unexplained_suffix(change):
    t = Trace().query().reread().attempt(2).ready().dispatch(2, "open").finish()
    t.check()
    events = t.by_owner[0]
    if change == "no_initial":
        t.row["calls"].pop(0)
    elif change == "no_permission":
        events.pop(0)
    elif change == "no_dispatch":
        events.pop(-2)
    elif change == "order":
        events[1], events[2] = events[2], events[1]
    elif change == "command_call":
        events[1]["call"] = 1
    elif change == "bad_clock":
        t.calls[0]["start"] = t.calls[0]["exit"] + 1
    elif change == "no_command":
        t.row["commands"].clear()
    elif change == "no_attempt":
        t.row["attempts"].pop()
    elif change == "wrong_attempt":
        t.j["attempts"][-1]["owner"] = 8
    elif change == "reread":
        t.j["queries"][0]["reread_seq"] = 1
    elif change == "missing_query":
        t.j["queries"].clear()
    elif change == "no_ready":
        del t.j["queries"][0]["ready"]
    elif change == "wrong_action":
        t.j["actions"][0]["kind"] = "page"
    elif change == "no_action":
        t.row["actions"].clear()
    elif change == "terminal_wait":
        t.j["actions"][0]["checks"][0]["verdict"] = "wait"
    elif change == "premature_exit":
        t.j["queries"][0]["end"] = t.calls[0]["exit"]
    elif change == "unexplained_suffix":
        t.guard("dispatch", False, frame=3, operation="page")
    elif change == "orphan_transaction":
        t.j["transactions"].append({"version": 4})
    else:
        t.calls[1]["version"] = 5
    with pytest.raises(ValueError):
        t.check()
