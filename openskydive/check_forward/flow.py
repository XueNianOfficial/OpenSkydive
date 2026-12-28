"""Reconstruct the point where each writer stopped, including a denied next step."""

from collections import deque

from . import require

CONTROL = {"start_read", "proposal", "command_state", "reread", "locate", "dispatch"}
EXITS = {"withdrawn", "unresolved", "timeout"}


class Progress:
    """Consume the control path, separately from verification and page event joins."""

    def __init__(self, audit, row):
        tl = self.tl = audit.tl
        self.audit, self.row = audit, row
        self.i = row["request"]
        self.time = row["times"].get("work")
        self.control = deque(
            e for e in tl.group(self.i, "guard") if e["point"] in CONTROL
        )
        self.observations = deque(
            audit.vision.calls[k]
            for k in row["calls"]
            if audit.vision.calls[k]["purpose"] in ("initial", "reread")
        )
        self.permissions = deque(tl.j["attempts"][k] for k in row.get("attempts", ()))
        self.actions = deque(row["actions"])
        self.queries = [q for q in tl.j["queries"] if q["version"] == row["version"]]
        self.transactions = [
            t for t in tl.j["transactions"] if t["version"] == row["version"]
        ]
        self.navigating = False
        self.ready = False
        self.saving = False

    def advance(self, at):
        require(
            type(at) is int and self.time <= at <= self.row["times"]["handled"],
            "reordered policy path",
        )
        self.time = at

    def guard(self, point, **fields):
        require(self.control, "missing policy guard: " + point)
        g = self.control.popleft()
        require(
            g["point"] == point
            and all(g[key] == value for key, value in fields.items()),
            "unexpected policy guard or owner",
        )
        p = g["permission"]
        self.advance(p["at"])
        self.advance(p["finished"])
        self.advance(g["at"])
        return not p["reasons"]

    def read(self, purpose):
        if not self.guard("start_read", purpose=purpose):
            return None, ("withdrawn", "start_read")
        require(self.observations, "missing command observation")
        q = self.observations.popleft()
        require(
            q["purpose"] == purpose
            and q["request"] == self.i
            and q["version"] == self.row["version"]
            and q["minimum"] == 0
            and q["action"] is q["check"] is None,
            "wrong command observation",
        )
        self.advance(self.tl.origin + q["after"])
        self.advance(self.tl.origin + q["start"])
        self.advance(self.tl.origin + q["exit"])
        if q["disposition"] == "aborted":
            require(
                "read" not in q and q.get("error") == "TimeoutError",
                "non-verification read lacks its own timeout",
            )
            return None, ("timeout", None)
        require("read" in q, "no actual command observation")
        self.advance(q["classified"])
        if q["disposition"] == "discard":
            return None, ("withdrawn", "returned after revocation")
        require(q["disposition"] == "available", "cleanup used as a new observation")
        return q, None

    def eligible(self, seq):
        require(self.permissions, "lost original eligibility attempt")
        item = self.permissions.popleft()
        require(
            item["seq"] == seq
            and item["owner"] == self.row["version"]
            and item["kind"] == self.row["operation"]
            and item["reason"] in {"ready", "obsolete", "changed_view"},
            "eligibility for a different observation",
        )
        self.advance(self.tl.clock(item["at"]))
        return item["reason"] == "ready"

    def dispatch(self, seq, kind):
        if not self.guard("dispatch", frame=seq, operation=kind):
            return None
        require(self.actions, "dispatch without an action")
        a = self.tl.j["actions"][self.actions.popleft()]
        require(
            a["seq"] == seq
            and a["kind"] == kind
            and a["version"] == self.row["version"],
            "substituted dispatch",
        )
        self.advance(self.tl.clock(a["issue"]))
        self.advance(self.tl.clock(a["sent"]))
        if a["checks"]:
            self.advance(self.tl.clock(a["checks"][-1]["at"]))
        return a

    def save(self, seq):
        scores = self.audit.source(seq)["scores"]
        foreground = [chr(65 + k) for k, v in enumerate(scores[13:25]) if v >= 0.5]
        if len(foreground) != 1:
            return "unresolved", "foreground ambiguous"
        self.saving = True
        require(
            len(self.transactions) == 1
            and self.transactions[0]["goal"] == foreground[0],
            "missing or wrong save attempt",
        )
        if not self.eligible(seq):
            return "handled", None
        action = self.dispatch(seq, "save")
        if action is None:
            return "withdrawn", "dispatch"
        return ("timeout" if action.get("timed_out") else "handled"), None

    def navigate(self, seq):
        self.navigating = True
        require(
            len(self.queries) == 1 and self.queries[0]["initial_seq"] == seq,
            "no unique navigation request",
        )
        query = self.queries[0]
        if not self.eligible(seq):
            if not self.guard("reread"):
                return "withdrawn", "reread"
            q, exit_reason = self.read("reread")
            if exit_reason:
                return exit_reason
            seq = q["frame"]
            require(query.get("reread_seq") == seq, "unlinked navigation reread")
            if not self.eligible(seq):
                return "handled", None
        self.ready = True
        require("ready" in query, "navigation ready stamp absent")
        self.advance(self.tl.clock(query["ready"]))
        goal = query["proposal"]
        require(type(goal) is int and 0 <= goal <= 12, "unknown navigation proposal")
        if goal == 12:
            return "handled", None
        for n in range(3):
            if n and not self.eligible(seq):
                break
            if not self.guard("locate", frame=seq):
                return "withdrawn", "locate"
            scores = self.audit.source(seq)["scores"]
            kind = "open" if scores[goal] >= 0.5 else "page"
            if kind == "page" and scores[12] < 0.5:
                return "unresolved", "no target or page button"
            action = self.dispatch(seq, kind)
            if action is None:
                return "withdrawn", "dispatch"
            require(
                bool(action.get("input_blocked")) == bool(action.get("interrupted")),
                "navigation stopped without a blocked input",
            )
            if action.get("input_blocked"):
                break
            if action.get("timed_out"):
                return "timeout", None
            require(action["checks"], "navigation continued without a check")
            check = action["checks"][-1]
            require(
                check["verdict"] in ("retry", "accept"), "navigation ended on a wait"
            )
            if kind == "open" and check["verdict"] == "accept":
                break
            seq = check["seq"]
        return "handled", None

    def path(self):
        q, exit_reason = self.read("initial")
        if exit_reason:
            return exit_reason
        for n, code in enumerate(self.audit.instructions[self.row["code"]]):
            if not self.guard("proposal", call=q["id"], command=code):
                return "withdrawn", "proposal"
            if not self.guard("command_state", call=q["id"], command=code):
                return "withdrawn", "superseded during command"
            require(n < len(self.row["commands"]), "missing retained command")
            command = self.tl.j["commands"][self.row["commands"][n]]
            require(
                command["version"] == self.row["version"]
                and command["seq"] == q["frame"]
                and command["event"] == code,
                "wrong retained command",
            )
            self.advance(self.tl.clock(command["end"]))
        if self.row["operation"] == "save":
            return self.save(q["frame"])
        return self.navigate(q["frame"])

    def check(self):
        exits = [e for e in self.tl.by_owner[self.i] if e["kind"] in EXITS]
        if self.time is None:
            require(
                self.row["status"] in ("setup_failed", "unstarted")
                and not exits
                and not self.row["calls"]
                and not self.row["commands"],
                "activity without writer acquisition",
            )
        else:
            status, reason = self.path()
            if self.queries:
                self.advance(self.tl.clock(self.queries[0]["end"]))
            require(
                self.row["status"] == status and len(exits) == int(status != "handled"),
                "wrong writer outcome",
            )
            if exits:
                (event,) = exits
                self.advance(event["at"])
                require(
                    event["kind"] == status
                    and event.get("point", event.get("reason")) == reason
                    and event["id"] + 1 == self.tl.event(self.i, "handled")["id"],
                    "wrong reason for stopping",
                )
        require(
            not any((self.control, self.observations, self.permissions, self.actions))
            and self.saving == bool(self.transactions)
            and self.navigating == bool(self.queries)
            and self.ready == bool(self.queries and "ready" in self.queries[0]),
            "unexplained policy suffix",
        )
