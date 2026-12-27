"""Bind every proposal and receipt to an actual read and an immutable request version."""

from math import isfinite

from . import require
from .ledger import ns
from .plan import layout_at
from .timeline import fence, harm, one, ordered
from .truth import APPS


def argmax(vector, length):
    require(
        type(vector) is list
        and len(vector) == length
        and all(type(x) is float and isfinite(x) for x in vector),
        "bad raw vector",
    )
    return max(range(length), key=vector.__getitem__)


def locate(o, target):
    idx = APPS.index(target)
    idx = idx if o["scores"][idx] >= 0.5 else 12
    require(o["scores"][idx] >= 0.5, "unlocatable dispatch")
    y, x = divmod(o["cells"][idx], 30)
    return ("page" if idx == 12 else "open"), [32 * x + 16, 32 * y + 16]


def proposal_use(call, request, version, frame):
    return (
        call["request"] == request
        and call["version"] == version
        and call["purpose"] == "initial"
        and call.get("frame") == frame
        and call["disposition"] == "available"
    )


class PolicyAudit:
    """Keep actual model calls, including unsuccessful candidates and discarded commands."""

    def __init__(self, tl, vision, evidence, spec):
        self.tl, self.j, self.vision = tl, tl.j, vision
        self.models = evidence["models"]
        self.instructions = {c: cmd for c, _, cmd, _, _ in spec["requests"]}
        self.steps = []
        self.checks = []
        self.consumed = set()
        self.gates = []
        self.previous = None
        self.effects = self.receipts = 0
        self.attempts()
        self.proposals()
        self.initialization = self.check_init(spec)
        self.actions()
        self.saves()
        self.steps.sort(key=lambda step: step["start"])
        require(
            len(self.steps) == len(self.models["delta"])
            and len(self.gates) == len(self.models["gate"])
            and len(self.consumed) == len(self.j["commands"]),
            "unassigned command, gate or candidate",
        )
        for step, raw in zip(self.steps, self.models["delta"], strict=True):
            require(
                ordered(step["start"], raw["start"], raw["end"], step["end"])
                and step["logits"] == raw["logits"]
                and argmax(step["logits"], 13) == step["proposal"]
                and raw["input"]
                == self.source(step["seq"])["scores"][13:25]
                + [float(index == step["event"]) for index in range(7)],
                "wrong Delta call or hidden command",
            )
            if step["kind"] == "command":
                row = tl.rows[step["request"]]
                fence(row, f"proposal:{step['start']}", step["start"], raw["start"])

    def source(self, seq):
        o = self.vision.observations[seq]
        return self.vision.observations[o["source"]]

    def check_init(self, spec):
        layout = layout_at(spec, self.tl.data["session"][2])
        expected = [layout[k] for k in ("W", "Z", "W")]
        observed, proposals = [], []
        for k, step in enumerate(self.steps[:3]):
            foreground = self.source(step["seq"])["scores"][13:25]
            observed.append(
                [a for a, v in zip(APPS, foreground, strict=True) if v >= 0.5]
            )
            proposals.append(step["proposal"])
            scene = one(
                (
                    e
                    for e in self.tl.data["page"]
                    if e["kind"] == "after_setup" and e["slot"] == k - 3
                ),
                "initial focus",
            )
            q = self.vision.calls[k]
            v = self.j["requests"][k]
            require(
                ordered(
                    self.tl.clock(v["registered_at"]),
                    scene["at"],
                    self.tl.origin + q["after"],
                    q["classified"],
                    step["start"],
                    step["end"],
                    self.tl.clock(v["end"]),
                )
                and q["minimum"] == 0
                and q["disposition"] == "init",
                "unbound initialization command",
            )
        return {
            "expected": expected,
            "observed": observed,
            "proposals": proposals,
            "correct": observed == [[a] for a in expected]
            and proposals == [12, 12, APPS.index(layout["W"])],
        }

    def attempts(self):
        """Include original failed checks and late observations used only for cleanup."""
        prior = 0
        for index, attempt in enumerate(self.j["attempts"]):
            owner, seq = attempt["owner"], attempt["seq"]
            row = self.tl.by_version[owner]
            at = self.tl.clock(attempt["at"])
            version = max(
                v["version"]
                for v in self.j["requests"]
                if v["registered_at"] <= attempt["at"]
            )
            o = self.vision.observations[seq]
            call = one(
                (
                    self.vision.calls[k]
                    for k in row["calls"]
                    if self.vision.calls[k].get("frame") == seq
                ),
                "unbound action attempt",
            )
            gen = self.vision.generation(ns(attempt["at"]))
            changed = (
                gen != o["generation"]
                or ns(o["source_start"]) < self.vision.floors[gen]
            )
            reason = (
                "obsolete"
                if version != owner
                else ("changed_view" if changed else "ready")
            )
            require(
                ordered(max(prior, call["classified"]), at, row["times"]["handled"])
                and attempt["current"] == version
                and attempt["kind"] == row["operation"]
                and attempt["generation"] == gen
                and attempt["observation_generation"] == o["generation"]
                and reason == attempt["reason"],
                "unexplained original action decision",
            )
            prior = at
            row.setdefault("attempts", []).append(index)

    def command(self, index, q, code, purpose):
        require(index not in self.consumed, "command used twice")
        self.consumed.add(index)
        cmd = self.j["commands"][index]
        require(
            cmd["version"] == q["version"]
            and cmd["event"] == code
            and cmd["purpose"] == purpose
            and cmd["seq"] == q["frame"]
            and cmd["proposal"] == argmax(cmd["logits"], 13)
            and ordered(
                q["classified"], self.tl.clock(cmd["start"]), self.tl.clock(cmd["end"])
            ),
            "different command assignment",
        )
        return cmd

    def proposals(self):
        tl = self.tl
        for k in range(3):
            q = self.vision.calls[k]
            cmd = self.command(k, q, k + 1, "init")
            self.steps.append(
                {
                    **cmd,
                    "start": tl.clock(cmd["start"]),
                    "end": tl.clock(cmd["end"]),
                    "request": None,
                    "kind": "init",
                    "advance": True,
                }
            )
        queries = iter(self.j["queries"])
        for row in tl.rows:
            i, version = row["request"], row["version"]
            commands = self.instructions[row["code"]]
            attempts = tl.guards(i, "proposal")
            resolved = tl.group(i, "command")
            discarded = tl.group(i, "discard_command")
            outputs = iter(sorted([*resolved, *discarded], key=lambda x: x["id"]))
            require(
                [g["command"] for g in attempts] == commands[: len(attempts)],
                "command sequence differs from scheduled prefix",
            )
            for g in attempts:
                first = g["permission"]
                if first["reasons"]:
                    continue
                q = self.vision.calls[g["call"]]
                code = g["command"]
                require(
                    proposal_use(q, i, version, q.get("frame"))
                    and q["classified"] <= first["at"],
                    "stale proposal use",
                )
                final = tl.guard(i, "command_state", call=q["id"], command=code)
                event = next(outputs)
                require(
                    ordered(
                        first["at"],
                        first["finished"],
                        final["at"],
                        final["finished"],
                        event["at"],
                    )
                    and event["call"] == q["id"],
                    "unbound model state",
                )
                advance = not final["reasons"]
                if advance:
                    require(event["kind"] == "command", "lost command output")
                    purpose = {5: "pause", 6: "resume"}.get(
                        code, ("select" if row["operation"] == "save" else "other_role")
                    )
                    cmd = self.command(event["index"], q, code, purpose)
                    require(
                        ordered(
                            tl.clock(cmd["start"]),
                            first["at"],
                            final["finished"],
                            tl.clock(cmd["end"]),
                            event["at"],
                        ),
                        "command clocks",
                    )
                    row["commands"].append(event["index"])
                    row["times"].setdefault("proposal", tl.clock(cmd["end"]))
                    logits = cmd["logits"]
                else:
                    require(
                        event["kind"] == "discard_command" and event["command"] == code,
                        "expired model output advanced memory",
                    )
                    logits = event["logits"]
                self.steps.append(
                    {
                        "start": first["finished"],
                        "end": final["at"],
                        "request": i,
                        "event": code,
                        "kind": "command",
                        "advance": advance,
                        "seq": q["frame"],
                        "proposal": argmax(logits, 13),
                        "logits": logits,
                    }
                )
            require(
                next(outputs, None) is None
                and len(tl.guards(i, "command_state"))
                == len(resolved) + len(discarded),
                "unassigned command result",
            )
            row["command_prefix"] = [
                self.j["commands"][pos]["event"] for pos in row["commands"]
            ]
            row["prefix_complete"] = row["command_prefix"] == commands
            row["proposals"] = [
                self.j["commands"][pos]["proposal"] for pos in row["commands"]
            ]
            row["raw_proposals"] = [
                {
                    "event": s["event"],
                    "proposal": s["proposal"],
                    "retained": s["advance"],
                }
                for s in self.steps
                if s["request"] == i and s["kind"] == "command"
            ]
            row["wrong_proposals"] = sum(
                p["proposal"]
                != (
                    len(APPS)
                    if row["operation"] == "save"
                    else APPS.index(row["target"])
                )
                for p in row["raw_proposals"]
            )
            if row["operation"] == "navigate" and row["commands"]:
                q = next(queries)
                cmd = self.j["commands"][row["commands"][0]]
                require(
                    q["proposal"] == cmd["proposal"]
                    and q["version"] == version
                    and q["command"] == row["commands"][0]
                    and q["initial_seq"] == cmd["seq"]
                    and row["actions"]
                    == list(range(q["first_action"], q["action_end"]))
                    and tl.clock(q["end"]) <= row["times"]["handled"],
                    "different navigation",
                )
                rereads = [
                    self.vision.calls[n]
                    for n in row["calls"]
                    if self.vision.calls[n]["purpose"] == "reread"
                ]
                require(
                    len(rereads) <= 1
                    and q.get("reread_seq")
                    == (
                        rereads[0].get("frame")
                        if rereads and rereads[0]["disposition"] == "available"
                        else None
                    ),
                    "unbound displacement reread",
                )
                row["times"]["query_end"] = tl.clock(q["end"])
                if "ready" in q:
                    row["times"]["ready"] = tl.clock(q["ready"])
            elif row["actions"]:
                require(
                    row["operation"] == "save" and row["prefix_complete"],
                    "action without policy output",
                )
        require(next(queries, None) is None, "unused navigation")

    def actions(self):
        for row in self.tl.rows:
            i = row["request"]
            permitted = [
                g
                for g in self.tl.guards(i, "dispatch")
                if not g["permission"]["reasons"]
            ]
            require(
                [g["action"] for g in permitted] == row["actions"], "unmatched dispatch"
            )
            calls = [self.vision.calls[k] for k in row["calls"]]
            require(
                not calls
                or (
                    calls[0]["purpose"] == "initial"
                    and sum(c["purpose"] == "initial" for c in calls) == 1
                ),
                "wrong initial read",
            )
            for c in calls:
                if c["purpose"] in ("initial", "reread"):
                    check = self.tl.guard(i, "start_read", purpose=c["purpose"])
                    require(
                        not check["reasons"]
                        and check["finished"] <= self.tl.origin + c["after"]
                        and c["minimum"] == 0
                        and c["action"] is c["check"] is None,
                        "unauthorized initial read",
                    )
                else:
                    require(c["action"] in row["actions"], "transferred cleanup")
            previous = None
            for g, k in zip(permitted, row["actions"], strict=True):
                a = self.j["actions"][k]
                seq = a["seq"]
                if previous is None:
                    before = one(
                        (
                            c
                            for c in calls
                            if c["purpose"] in ("initial", "reread")
                            and c.get("frame") == seq
                        ),
                        "action read",
                    )
                else:
                    before = previous
                require(
                    before["disposition"] == "available"
                    and before["frame"] == seq
                    and before["classified"] <= g["permission"]["at"]
                    and g["frame"] == seq
                    and g["operation"] == a["kind"],
                    "wrong dispatch observation",
                )
                issue = self.tl.clock(a["issue"])
                fence(row, f"issue:{k}", g["permission"]["at"], issue, planned=True)
                self.eligible(row, before, g)
                action_calls = [c for c in calls if c["action"] == k]
                if a["kind"] == "save":
                    scores = self.source(seq)["scores"][13:25]
                    goal = one(
                        (app for app, p in zip(APPS, scores, strict=True) if p >= 0.5),
                        "ambiguous foreground",
                    )
                    require(
                        row["operation"] == "save"
                        and a["goal"] == goal
                        and a["input"] == f"项目进度{i // 2:02d}完成",
                        "wrong save command",
                    )
                    current = self.tl.guard(i, "save_return", action=k)
                    require(
                        bool(a.get("interrupted"))
                        == bool(a.get("input_blocked") or current["reasons"]),
                        "unrecorded post-Enter cancellation",
                    )
                    if "draft_seq" in a:
                        draft = action_calls.pop(0)
                        require(
                            draft["purpose"] == "draft"
                            and draft["minimum"] == 0
                            and draft["frame"] == a["draft_seq"] > seq
                            and ordered(
                                issue,
                                self.tl.origin + draft["after"],
                                draft["classified"],
                                self.tl.clock(a["draft_at"]),
                                self.tl.clock(a["sent"]),
                            ),
                            "missing real draft",
                        )
                else:
                    located = self.tl.guard(i, "locate", frame=seq)
                    require(
                        row["operation"] == "navigate"
                        and row["proposals"] == [APPS.index(a["goal"])]
                        and not located["reasons"]
                        and ordered(
                            before["classified"],
                            located["at"],
                            located["finished"],
                            g["permission"]["at"],
                        )
                        and locate(self.source(seq), a["goal"])
                        == (a["kind"], a["input"]),
                        "dispatch differs from policy",
                    )
                previous = self.verification(row, k, a, action_calls)
        require(
            self.effects == len(self.j["effects"]) == len(self.models["effect"])
            and self.receipts == len(self.j["receipts"]) == len(self.models["receipt"]),
            "unassigned Effect or Receipt",
        )

    def eligible(self, row, before, g):
        seq = before["frame"]
        o = self.vision.observations[seq]
        attempt = one(
            (
                item
                for item in self.j["attempts"]
                if item["owner"] == row["version"]
                and item["seq"] == seq
                and item["reason"] == "ready"
            ),
            "missing original pre-action check",
        )
        gen = self.vision.generation(ns(attempt["at"]))
        require(
            attempt["kind"] == row["operation"]
            and attempt["current"] == row["version"]
            and gen
            == attempt["generation"]
            == attempt["observation_generation"]
            == o["generation"]
            and ns(o["source_start"]) >= self.vision.floors[gen]
            and ordered(
                before["classified"],
                self.tl.clock(attempt["at"]),
                g["permission"]["at"],
            ),
            "stale action view",
        )

    def verification(self, row, k, a, calls):
        interrupted = a.get("interrupted", False)
        timed = a.get("timed_out", False)
        checks = a["checks"]
        require(
            (interrupted and not calls and not checks)
            or (
                not interrupted
                and (
                    (
                        timed
                        and len(calls) == len(checks) + 1
                        and calls[-1]["disposition"] == "aborted"
                    )
                    or (not timed and len(calls) == len(checks) > 0)
                )
            ),
            "incomplete or fabricated checks",
        )
        original = previous = a.get("draft_seq", a["seq"])
        latest = ns(a["sent"])
        for index, call in enumerate(calls):
            require(
                call["purpose"] == "verify"
                and call["check"] == index
                and call["after"] == ns(a["sent"])
                and latest <= call["start"]
                and call["minimum"] == previous,
                "changed wait boundary",
            )
            if index == len(checks):
                break
            check = checks[index]
            require(call["frame"] == check["seq"], "wrong effect frame")
            effect = self.j["effects"][self.effects]
            raw = self.models["effect"][self.effects]
            verdict = ("accept", "wait", "retry")[argmax(raw["logits"], 3)]
            require(
                verdict == effect["verdict"]
                and effect["raw"] == check["raw"]
                and raw["goal"] == APPS.index(a["goal"])
                and raw["kind"] == ("page", "open", "save").index(a["kind"])
                and ordered(
                    call["classified"],
                    self.tl.clock(effect["start"]),
                    raw["start"],
                    raw["end"],
                    self.tl.clock(effect["end"]),
                    self.tl.clock(check["at"]),
                ),
                "different Effect or timeline",
            )
            receipt = None
            if a["kind"] == "save" and verdict == "accept":
                receipt = self.receipts
                r = self.j["receipts"][receipt]
                observed = self.models["receipt"][receipt]
                require(
                    ordered(
                        self.tl.clock(effect["end"]),
                        self.tl.clock(r["start"]),
                        observed["start"],
                        observed["end"],
                        self.tl.clock(r["end"]),
                        self.tl.clock(check["at"]),
                    )
                    and check["mismatch"] == r["mismatch"],
                    "missing Receipt or timeline",
                )
                if r["mismatch"] >= 0.5:
                    verdict = "retry"
                self.receipts += 1
            else:
                require("mismatch" not in check, "unearned comparison")
            require(
                check["verdict"] == verdict
                and (verdict == "wait") == (index + 1 < len(calls)),
                "changed terminal verdict",
            )
            self.checks.append(
                {
                    "action": k,
                    "check": index,
                    "call": call["id"],
                    "effect": self.effects,
                    "receipt": receipt,
                    "before": original,
                    "after": check["seq"],
                    "verdict": verdict,
                }
            )
            self.effects += 1
            previous, latest = check["seq"], ns(check["at"])
        if checks:
            require(
                self.tl.origin + latest <= row["times"]["handled"], "check past release"
            )
        return calls[-1] if calls else None

    def saves(self):
        expected = [k for k, a in enumerate(self.j["actions"]) if a["kind"] == "save"]
        actual = []
        for tx in self.j["transactions"]:
            row = self.tl.by_version[tx["version"]]
            require(
                row["operation"] == "save" and tx["role"] == int(row["code"] == "X"),
                "wrong save identity",
            )
            k, d = tx["ordinal"], tx["delivery"]
            if k is None:
                require(d is None and not row["actions"], "unissued delivery")
                continue
            actual.append(k)
            a = self.j["actions"][k]
            require(
                row["actions"] == [k]
                and a["goal"] == tx["goal"]
                and a["seq"] == tx["seq"],
                "different transaction",
            )
            if d is None:
                require(a.get("timed_out"), "unexplained missing consumer")
                continue
            self.delivery(row, k, d)
            if a["checks"]:
                index = one(
                    (
                        index
                        for index, command in enumerate(self.j["commands"])
                        if command.get("ordinal") == k
                        and command["purpose"] == "receipt"
                    ),
                    "missing receipt command",
                )
                cmd = self.j["commands"][index]
                require(
                    cmd["version"] == row["version"]
                    and cmd["event"] == 1
                    and cmd["seq"] == a["checks"][-1]["seq"]
                    and cmd["committed"] is row["committed"]
                    and cmd["at"] == d["end"],
                    "different receipt command",
                )
                self.consumed.add(index)
        require(actual == expected, "unmatched save transaction")

    def delivery(self, row, k, trace):
        tl, i = self.tl, row["request"]
        require(
            trace["ordinal"] == k
            and trace["version"] == row["version"]
            and trace["duplicate"] == "obsolete"
            and trace["receipt_publication_schema"] == "openskydive.online.v1"
            and trace["live_producer_end"] is False
            and ordered(
                *(
                    tl.clock(trace[p])
                    for p in ("queued", "start", "end", "duplicate_end")
                ),
                row["times"]["handled"],
            ),
            "wrong delivery contract or duplicate",
        )
        if self.previous is not None:
            prev = trace["redelivery"]
            require(
                (prev["version"], prev["ordinal"]) == self.previous
                and prev["result"] == "obsolete"
                and trace["queued"] <= prev["at"] <= prev["end"] <= trace["start"],
                "redelivery admitted",
            )
        else:
            require("redelivery" not in trace, "spurious redelivery")
        self.previous = row["version"], k
        committed = trace["result"] == "committed"
        row.update(committed=committed, consumer=trace["result"])
        row["times"]["consumer_end"] = tl.clock(trace["end"])
        guards = tl.guards(i, "commit", action=k)
        checks = [e for e in tl.group(i, "validation") if e["action"] == k]
        require(
            len(checks) <= 2
            and len(guards) <= 1
            and committed == bool(guards and not guards[0]["permission"]["reasons"]),
            "missing or extra publication",
        )
        for event in checks:
            require(
                event["version"] == row["version"]
                and trace["start"] <= event["journal_at"] <= trace["end"],
                "validation outside receipt",
            )
        if "gate_logits" in trace:
            gate = self.models["gate"][len(self.gates)]
            seq = self.j["actions"][k]["checks"][-1]["seq"]
            require(
                checks
                and ordered(
                    tl.clock(checks[0]["journal_at"]),
                    tl.clock(trace["worker_start"]),
                    gate["start"],
                    gate["end"],
                    tl.clock(trace["end"]),
                )
                and trace["gate_logits"] == gate["logits"]
                and gate["input"] == self.source(seq)["scores"],
                "different gate inputs",
            )
            self.gates.append({"action": k, "seq": seq})
            admitted = argmax(gate["logits"], 2) == 1
            require(("candidate_logits" in trace) == admitted, "unearned candidate")
            if admitted:
                require(
                    ordered(
                        gate["end"],
                        tl.clock(trace["computed"]),
                        tl.clock(trace["worker_end"]),
                        tl.clock(trace["end"]),
                    ),
                    "candidate outside original worker",
                )
                self.steps.append(
                    {
                        "start": gate["end"],
                        "end": tl.clock(trace["computed"]),
                        "request": i,
                        "event": 1,
                        "kind": "candidate",
                        "advance": committed,
                        "seq": seq,
                        "logits": trace["candidate_logits"],
                        "proposal": argmax(trace["candidate_logits"], 13),
                    }
                )
        if committed:
            p = guards[0]["permission"]
            require(
                "candidate_logits" in trace
                and len(checks) == 2
                and checks[0]["revision"] == checks[1]["revision"]
                and ordered(
                    tl.clock(trace["computed"]),
                    tl.clock(trace["worker_end"]),
                    tl.clock(checks[1]["journal_at"]),
                    p["at"],
                    p["finished"],
                    tl.clock(trace["end"]),
                ),
                "unverified commit",
            )
            row["times"]["commit"] = p["finished"]
            if row["effects"][0]["write"] != [
                row["target"],
                f"项目进度{i // 2:02d}完成",
            ]:
                harm(row, f"commit:{k}", "wrong_memory")
