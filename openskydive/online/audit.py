"""Reconstruct each live transaction from frames, request lifetimes and page events."""

import re
from itertools import chain
from math import isfinite

import numpy as np

from ..paired.audit import verify_demands, verify_input, verify_observations
from ..paired.evidence import require
from ..recall import WAIT
from ..recall.verified import ONLINE_PUBLICATION, Rejected, Ticket, validate
from ..relay import APPS, BUTTONS
from ..relay.model import RESULTS
from . import POLICIES, REVISING
from .run import note


def logits(values, classes=WAIT + 1):
    require(
        len(values) == classes and all(isfinite(x) for x in values), "nonfinite logits"
    )
    return int(np.argmax(values))


def source(readings, seq):
    return readings[readings[seq]["source"]]


def foreground(readings, seq):
    p = source(readings, seq)["scores"][len(BUTTONS) : len(BUTTONS) + len(APPS)]
    require(sum(x >= 0.5 for x in p) == 1, "ambiguous foreground")
    return APPS[int(np.argmax(p))]


def requests(row):
    reqs = row["requests"]
    for i, req in enumerate(reqs, 1):
        end = reqs[i]["submitted_at"] if i < len(reqs) else row["end"]
        require(
            req["version"] == i
            and req["invalidated_at"] == (end if i < len(reqs) else None)
            and 0 <= req["submitted_at"] <= req["registered_at"] < req["end"] == end,
            "request lifetime",
        )
    verify_demands(row)
    require(len(row["boundaries"]) == 2 * len(row["actions"]), "boundary count")
    prior = 0
    for attempt in row["attempts"]:
        v = attempt["current"]
        req = reqs[v - 1]
        require(
            1 <= attempt["owner"] <= v <= len(reqs)
            and max(prior, req["registered_at"]) <= attempt["at"] < req["end"]
            and attempt["kind"] in ("save", "navigate"),
            "attempt version",
        )
        prior = attempt["at"]
        # A displaced frame must also have a newer independently observed generation.
        expected = (
            "obsolete"
            if attempt["owner"] != v
            else "changed_view"
            if attempt["observation_generation"] != attempt["generation"]
            else "ready"
        )
        require(expected == attempt["reason"], "unexplained dispatch block")


def verify_actions(row, readings, reads):
    effects, receipts = iter(row["effects"]), iter(row["receipts"])
    generation = 0
    last_sent = 0
    prev = 0
    for i, a in enumerate(row["actions"]):
        b, c = row["boundaries"][2 * i : 2 * i + 2]
        v = a["version"]
        req = row["requests"][v - 1]
        seq = a["seq"]
        read = reads[seq]
        require(
            b["version"] == c["version"] == v
            and b["phase"] == "issue"
            and c["phase"] == "sent"
            and generation <= read["generation"] < b["generation"] < c["generation"]
            and read["end"] <= b["at"] == a["issue"] <= a["sent"] == c["at"]
            and req["registered_at"] <= a["issue"] < req["end"]
            and prev <= a["issue"]
            and readings[seq]["source_start"] >= last_sent,
            "stale action or boundary",
        )
        generation = c["generation"]
        if a["kind"] == "save":
            require(
                a["goal"] == foreground(readings, seq)
                and read["end"] <= a["expect_start"] <= a["expected_at"] <= a["issue"],
                "save expectation",
            )
            seq = a["draft_seq"]
            draft = reads[seq]
            (t1, g1), (t2, g2) = a["guards"]
            require(
                a["issue"]
                <= t1
                <= draft["start"]
                <= draft["end"]
                <= a["draft_at"]
                <= t2
                <= a["sent"]
                and t1 <= draft["after"]
                and draft["min_seq"] == 0
                and b["generation"] <= draft["generation"] <= generation
                and g1 is True
                and g2 == (t2 < req["end"])
                and g2 != bool(a.get("interrupted")),
                "Enter ownership",
            )
        else:
            verify_input(a, source(readings, seq), req)
        prev = last_sent = a["sent"]
        require(bool(a["checks"]) != bool(a.get("interrupted")), "terminal missing")
        for j, check in enumerate(a["checks"]):
            effect = next(effects, None)
            require(effect is not None, "missing effect")
            rd = reads[check["seq"]]
            require(
                rd["min_seq"] == seq
                and rd["after"] == a["sent"]
                and rd["generation"] >= generation
                and prev
                <= rd["start"]
                <= rd["end"]
                <= effect["start"]
                <= effect["end"]
                <= check["at"],
                "check read chain",
            )
            raw = check["raw"]
            verdict = RESULTS[logits(raw, 3)]
            require(
                all(0 <= x <= 1 for x in raw)
                and abs(sum(raw) - 1) < 1e-5
                and effect["raw"] == raw
                and effect["verdict"] == verdict,
                "effect output",
            )
            if verdict == "accept" and a["kind"] == "save":
                receipt = next(receipts, None)
                require(
                    receipt is not None
                    and 0 <= receipt["mismatch"] == check["mismatch"] <= 1
                    and effect["end"]
                    <= receipt["start"]
                    <= receipt["end"]
                    <= check["at"],
                    "content comparison",
                )
                if check["mismatch"] >= 0.5:
                    verdict = "retry"
                if trace := check.get("comparison"):
                    require(
                        receipt["start"]
                        <= trace["forward_at"]
                        <= trace["released_at"]
                        <= receipt["end"]
                        and isfinite(trace["logit"])
                        and np.isclose(
                            1 / (1 + np.exp(-trace["logit"])),
                            check["mismatch"],
                            atol=1e-6,
                        ),
                        "comparison timing or logit",
                    )
            else:
                require(
                    "mismatch" not in check and "comparison" not in check,
                    "unexpected content comparison",
                )
            require(
                verdict == check["verdict"]
                and (verdict == "wait") == (j + 1 < len(a["checks"])),
                "terminal verdict",
            )
            prev, seq = check["at"], check["seq"]
    require(
        next(effects, None) is None and next(receipts, None) is None,
        "orphan effect or receipt",
    )


def delivery(row, tx, prior, *, publication_schema=None, trace_receipt_contract=False):
    """Validate at actual consumption, then again as the candidate returns."""
    v, idx = tx["version"], tx["ordinal"]
    req = row["requests"][v - 1]
    a = row["actions"][idx]
    d = tx["delivery"]
    require(
        ("receipt_publication_schema" in d) == trace_receipt_contract
        and ("live_producer_end" in d) == trace_receipt_contract
        and d.get("receipt_publication_schema") == publication_schema
        and d.get("live_producer_end", False) is False,
        "receipt consumer does not match the declared contract",
    )
    evidence = a["checks"][-1]["at"] if a["checks"] else a["sent"]
    require(
        d["ordinal"] == idx
        and d["version"] == v
        and evidence
        <= tx["receipt_at"]
        <= d["queued"]
        <= d["start"]
        <= d["end"]
        <= d["duplicate_end"]
        and d["duplicate"] == "obsolete",
        "receipt order or duplicate",
    )
    old = d.get("redelivery")
    require((old is None) == (prior is None), "missing late ticket")
    if old is not None:
        require(
            old["version"] == prior["version"]
            and old["ordinal"] == prior["ordinal"]
            and d["queued"] <= old["at"] <= old["end"] <= d["start"]
            and old["result"] == "obsolete",
            "old ticket disarmed the new one",
        )
    ticket = Ticket(row["run"], v, idx, tx["goal"])
    # At delivery no final lifetime is available. Replay that view first,
    # then check the same eligible observations against actual shutdown.
    live = row
    if publication_schema is not None:
        live = {k: v for k, v in row.items() if k != "producer_end"}

    def verify(at):
        scores = validate(live, ticket, at, publication_schema=publication_schema)
        if publication_schema is not None:
            try:
                final = validate(row, ticket, at, publication_schema=publication_schema)
            except Rejected as exc:
                raise ValueError("inconsistent recorded shutdown evidence") from exc
            require(
                final.equal(scores),
                "shutdown evidence contradicts live validation",
            )
        return scores

    result = "obsolete"
    candidate = False
    if req["end"] > d["start"]:
        try:
            predictions = verify(d["start"])
        except Rejected as ex:
            result = str(ex)
        else:
            candidate = True
            require(
                d["start"]
                <= d["worker_start"]
                <= d["computed"]
                <= d["worker_end"]
                <= d["end"],
                "candidate timing",
            )
            require(logits(d["gate_logits"], 2) == 1, "gate rejection")
            logits(d["candidate_logits"])
            if req["end"] > d["end"]:
                require(
                    verify(d["end"]).equal(predictions),
                    "changed terminal evidence",
                )
                result = "committed"
    require(
        all(
            candidate == (k in d)
            for k in (
                "worker_start",
                "computed",
                "worker_end",
                "gate_logits",
                "candidate_logits",
            )
        )
        and d["result"] == result,
        "commit contradicts authority or validation",
    )
    if "in_flight_duplicate" in d:
        dup = d["in_flight_duplicate"]
        require(
            tx["condition"] == "candidate"
            and d["computed"] <= dup["at"] <= dup["end"] <= req["end"] < d["worker_end"]
            and dup["result"] == "obsolete",
            "in-flight duplicate",
        )
    return result


def revision_hit(row, tx):
    key = tx["condition"]
    if key not in REVISING:
        require(tx["revision"] is None, "unscheduled revision")
        return True
    if tx["revision"] is None:
        return False
    require(tx["revision"] == tx["version"] + 1, "replacement version")
    when = row["requests"][tx["revision"] - 1]["submitted_at"]
    if key == "before_issue":
        return tx["ordinal"] is None
    a = row["actions"][tx["ordinal"]]
    d = tx["delivery"]
    if key == "before_enter":
        return a["draft_at"] <= when <= a["guards"][1][0] and a.get(
            "interrupted", False
        )
    if key in ("before_wait", "after_wait"):
        first, last = a["checks"][0], a["checks"][-1]
        return first["verdict"] == "wait" and (
            a["sent"] <= when < first["at"]
            if key == "before_wait"
            else first["at"] <= when < last["at"]
        )
    if key == "at_receipt":
        return d["queued"] <= when < d["start"]
    if key == "in_comparison":
        trace = a["checks"][-1].get("comparison")
        return bool(trace and trace["forward_at"] <= when < trace["released_at"])
    return "in_flight_duplicate" in d and d["computed"] <= when < d["worker_end"]


def synchronous_revision(row, tx, command, reads):
    """A revision submits and runs its command synchronously inside the callback."""
    key = tx["condition"]
    if key == "before_issue":
        # The next eligibility check is bound to the end of this command.
        return
    action = row["actions"][tx["ordinal"]]
    d = tx["delivery"]
    checks = action["checks"]
    if key == "before_enter":
        lo, hi = action["draft_at"], action["guards"][1][0]
    elif key == "before_wait":
        lo, hi = action["sent"], reads[checks[0]["seq"]]["start"]
    elif key == "after_wait":
        require(
            len(checks) > 1 and checks[0]["verdict"] == "wait", "revision without WAIT"
        )
        lo, hi = checks[0]["at"], reads[checks[1]["seq"]]["start"]
    elif key == "in_comparison":
        trace = checks[-1].get("comparison")
        require(trace, "revision without comparison")
        lo, hi = trace["forward_at"], trace["released_at"]
    elif key == "at_receipt":
        lo, hi = d.get("redelivery", {}).get("end", d["queued"]), d["start"]
    elif key == "candidate":
        require("in_flight_duplicate" in d, "revision without candidate")
        lo, hi = d["in_flight_duplicate"]["end"], d["worker_end"]
    else:
        raise ValueError("unscheduled revision")
    req = row["requests"][tx["revision"] - 1]
    require(
        lo <= req["submitted_at"] <= command["start"] <= command["end"] <= hi,
        "revision command outside synchronous callback",
    )


def verify_entries(row):
    """A newer frame may replace the one presented at entry, never the reverse."""
    previous = 0
    generation = -1
    for o in row["readings"]:
        frame = o["entry_seq"]
        require(
            type(frame) is int
            and type(o["seq"]) is int
            and previous < frame <= o["seq"] <= len(row["captures"])
            and row["captures"][frame - 1]["end"] <= o["entry"] <= o["start"],
            "invalid Reader entry frame",
        )
        require(
            type(o["generation"]) is int and generation <= o["generation"],
            "invalid Reader generation order",
        )
        previous = o["seq"]
        generation = o["generation"]


def check_trace(row, plan, *, publication_schema=None, trace_receipt_contract=False):
    """Bind requests, commands, jobs and outcomes sequentially. Labels are scored later."""
    require(
        type(trace_receipt_contract) is bool
        and (publication_schema is None or trace_receipt_contract)
        and not {
            "publication_schema",
            "publication_audit",
            "publication_audit_error",
            "publications",
            "receipt_publication_schema",
        }.intersection(row)
        and (
            (
                publication_schema is None
                and not {"format", "publication", "publication_lifecycle"}.intersection(
                    row
                )
            )
            or (
                publication_schema == ONLINE_PUBLICATION == row.get("format")
                and row.get("publication") is True
                and row.get("publication_lifecycle") is True
                and "producer_end" in row
            )
        ),
        "session receipt contract mismatch",
    )
    cmds = row["commands"]
    qs = row["queries"]
    reads = {x["seq"]: x for x in row["reads"]}
    require(len(reads) == len(row["reads"]), "duplicate read")
    require(
        row["schedule"] == plan
        and row["run"] == plan["run"]
        and row["mode"] == "paced",
        "wrong plan",
    )
    require(not row["decoding"] and not row["bindings"], "unexpected language route")
    require(
        all(re.fullmatch("[0-9a-f]{64}", f["rgb"]) for f in row["captures"]),
        "bad frame hash",
    )
    readings = verify_observations(row, cpu=True)
    verify_entries(row)
    requests(row)
    verify_actions(row, readings, reads)
    times = [x["end"] for x in row["reads"]]
    require(times == sorted(times), "read order")
    for a in row["attempts"]:
        read = reads[a["seq"]]
        require(
            read["end"] <= a["at"]
            and read["generation"] == a["observation_generation"],
            "attempt without read",
        )
    reqs = row["requests"]
    command_index = 0
    req_index = 0
    action_index = 0
    prior = None
    prev = 0
    stimuli = iter(row["stimuli"])
    attempts = iter(row["attempts"])

    def eligible(kind, reason, owner, seq, *, after=None, until=None):
        # Replay Actor.eligible in call order, including WAIT and retries. Every
        # attempt belongs to exactly one decision even if it produced no input.
        attempt = next(attempts, None)
        require(
            attempt is not None
            and attempt["kind"] == kind
            and attempt["reason"] == reason
            and attempt["owner"] == owner
            and attempt["current"] == req_index
            and (seq is None or attempt["seq"] == seq)
            and attempt["at"] >= (prev if after is None else after)
            and (until is None or attempt["at"] <= until),
            "missing or misplaced dispatch attempt",
        )
        return attempt

    def submit(purpose):
        nonlocal req_index
        req_index += 1
        require(reqs[req_index - 1]["purpose"] == purpose, "request identity")
        return req_index

    def command(purpose, event, seq=None):
        nonlocal command_index, prev
        c = cmds[command_index]
        command_index += 1
        require(
            c["purpose"] == purpose
            and c["event"] == event
            and c["version"] == req_index
            and (seq is None or seq == c["seq"])
            and logits(c["logits"]) == c["proposal"],
            "command order or output",
        )
        req = reqs[req_index - 1]
        require(
            max(prev, req["registered_at"], reads[c["seq"]]["end"])
            <= c["start"]
            <= c["end"]
            <= req["end"],
            "command timing",
        )
        prev = c["end"]
        return c

    def stimulus(app, page, seq, *, displacement=None):
        e = next(stimuli)
        require(
            e["app"] == app
            and e["page"] == page
            and reqs[req_index - 1]["registered_at"]
            <= e["start"]
            <= e["ack"]
            <= reads[seq]["after"],
            "stimulus identity or timing",
        )
        if displacement is not None:
            require(
                prev
                <= e["start"]
                <= e["ack"]
                <= displacement["at"]
                <= reads[seq]["after"],
                "displacement outside command and changed-view check",
            )

    for event, purpose, app in (
        (1, "init_work", plan["work"]),
        (2, "init_backup", plan["backup"]),
        (3, "init_active", plan["work"]),
    ):
        submit(purpose)
        stimulus(app, 0, command(purpose, event)["seq"])
    require(len(qs) == 2 * len(plan["jobs"]), "query count")
    for k, (job, tx, out) in enumerate(
        zip(plan["jobs"], row["transactions"], row["outcomes"], strict=True)
    ):
        key, role = job["condition"], job["role"]
        v = submit("save_while_paused")
        # drive() awaits the preceding job's second query and page settlement
        # before submitting this job. Revisions within a job may still overlap.
        require(
            prev <= reqs[v - 1]["submitted_at"],
            "job submitted before preceding settlement",
        )
        require(
            tx["version"] == v
            and tx["condition"] == key
            and tx["role"] == role
            and out["index"] == k
            and tx["goal"] == foreground(readings, tx["seq"]),
            "transaction identity",
        )
        stimulus(job["foreground"], k % 2, tx["seq"])
        command("pause", 5, tx["seq"])
        command("select", 3 + role, tx["seq"])
        idx = tx["ordinal"]
        if idx is None:
            require(
                key == "before_issue" and not out["events"] and tx["delivery"] is None,
                "blocked dispatch leaked",
            )
            ref = tx["seq"]
        else:
            a = row["actions"][idx]
            require(
                idx == action_index
                and a["version"] == v
                and a["kind"] == "save"
                and a["goal"] == tx["goal"]
                and a["seq"] == tx["seq"]
                and a["input"] == note(k)
                and prev <= a["expect_start"],
                "wrong save",
            )
            eligible("save", "ready", v, tx["seq"], until=a["expect_start"])
            action_index += 1
            result = delivery(
                row,
                tx,
                prior,
                publication_schema=publication_schema,
                trace_receipt_contract=trace_receipt_contract,
            )
            prior = tx
            require(
                tx["delivery"]["duplicate_end"] <= out["settled"],
                "unsettled transaction",
            )
            ref = (
                a["draft_seq"]
                if key in ("before_wait", "before_enter")
                else a["checks"][0]["seq"]
            )
            if a["checks"]:
                c = a["checks"][-1]
                if key in ("candidate", "at_receipt", "in_comparison"):
                    ref = c["seq"]
        if tx["revision"] is not None:
            require(
                tx["revision"] == submit("change_while_paused"), "revision identity"
            )
            revision = command("revision", 4 - role, ref)
            synchronous_revision(row, tx, revision, reads)
        if idx is None:
            eligible("save", "obsolete", v, tx["seq"], until=out["settled"])
        elif a["checks"]:
            require(
                all(
                    "comparison" not in check or key == "in_comparison"
                    for check in a["checks"]
                ),
                "unscheduled comparison barrier",
            )
        if idx is not None and a["checks"]:
            receipt = cmds[command_index]
            command_index += 1
            require(
                receipt
                == {
                    "purpose": "receipt",
                    "event": 1,
                    "version": v,
                    "ordinal": idx,
                    "at": tx["delivery"]["end"],
                    "seq": c["seq"],
                    "committed": result == "committed",
                },
                "receipt event",
            )
            require(prev <= receipt["at"], "receipt event order")
            prev = receipt["at"]
        require(len(out["queries"]) == 2, "missing navigation")
        selected = role ^ int(key in REVISING)
        require(prev <= out["settled"], "premature settlement")
        prev = out["settled"]
        for j, actual in enumerate(out["queries"]):
            q = qs[2 * k + j]
            purpose = "resume" if j == 0 else "other_role"
            submit(purpose)
            require(
                q["first_command"] == command_index
                and q["initial_role"] == selected
                and prev
                <= reqs[req_index - 1]["submitted_at"]
                <= q["start"]
                <= reads[q["initial_seq"]]["after"],
                "resume timing",
            )
            cmd = command(purpose, 6 if not j else 3 + selected, q["initial_seq"])
            if not j and key == "after_wait":
                submit("change_before_click")
                stopped = eligible(
                    "navigate", "obsolete", req_index - 1, q["initial_seq"]
                )
                selected ^= 1
                cmd = command("change_before_click", 3 + selected)
                require(
                    stopped["at"] <= reads[cmd["seq"]]["after"], "old navigation read"
                )
            require(q["displaced"] == (not j and key == "at_receipt"), "displacement")
            if q["displaced"]:
                stopped = eligible(
                    "navigate", "changed_view", req_index, q["initial_seq"]
                )
            current = eligible(
                "navigate",
                "ready",
                req_index,
                None if q["displaced"] else cmd["seq"],
                until=q["ready"],
            )
            action_seq = current["seq"]
            if q["displaced"]:
                require(
                    reads[action_seq]["generation"]
                    >= stopped["generation"]
                    > reads[cmd["seq"]]["generation"]
                    and stopped["at"] <= reads[action_seq]["after"],
                    "displaced read reused",
                )
                stimulus(
                    plan["jobs"][(k + 1) % len(plan["jobs"])]["foreground"],
                    1 - k % 2,
                    action_seq,
                    displacement=stopped,
                )
            require(
                q["role"] == selected
                and actual["index"] == 2 * k + j
                and q["version"] == req_index
                and q["command"] == command_index - 1
                and q["proposal"] == cmd["proposal"]
                and q["first_action"] == action_index
                and q["action_end"]
                == actual["action_end"]
                == action_index + len(actual["events"])
                and cmd["end"] <= q["ready"] <= q["end"] <= actual["settled"]
                and (q["proposal"] == WAIT) == (q["action_end"] == action_index),
                "proposal ownership",
            )
            for i in range(action_index, q["action_end"]):
                act = row["actions"][i]
                require(
                    act["goal"] == APPS[q["proposal"]]
                    and act["version"] == req_index
                    and act["kind"] in ("page", "open")
                    and q["ready"] <= act["issue"]
                    and act["checks"][-1]["at"] <= q["end"],
                    "wrong action owner",
                )
                if i == action_index:
                    require(action_seq == act["seq"], "wrong initial navigation frame")
                else:
                    prior_check = row["actions"][i - 1]["checks"][-1]
                    require(act["seq"] == prior_check["seq"], "wrong post-click frame")
                    eligible(
                        "navigate",
                        "ready",
                        req_index,
                        act["seq"],
                        after=prior_check["at"],
                        until=act["issue"],
                    )
            action_index = q["action_end"]
            prev = actual["settled"]
            selected ^= 1
    require(
        next(stimuli, None) is None
        and next(attempts, None) is None
        and action_index == len(row["actions"])
        and req_index == len(reqs)
        and command_index == len(cmds)
        and prev <= row["end"],
        "trailing trace",
    )
    check_page(row)
    check_shadow(row)


def check_page(row):
    events = []
    saves = []
    opens = []
    for i, out in enumerate(row["outcomes"]):
        job = row["schedule"]["jobs"][i]
        window, condition = job["foreground"], job["condition"]
        # The page receives Enter only after both guards pass. Its save faults
        # are fixed by this job, independent of Effect's predicted verdict.
        tx = row["transactions"][i]
        sent = tx["ordinal"] is not None and not row["actions"][tx["ordinal"]].get(
            "interrupted"
        )
        event = {
            "event": "save",
            "window": window,
            "outcome": "refused" if condition == "refuse" else "applied",
        }
        if condition == "corrupt":
            event["truncated"] = True
        expected_saves = []
        if sent and condition != "refuse":
            text = note(i)
            expected_saves = [[window, text[:-1] if condition == "corrupt" else text]]
        require(
            out["window"] == window
            and out["events"] == ([event] if sent else [])
            and (
                not sent or out["events"][0].get("truncated") is event.get("truncated")
            )
            and out["saves"] == expected_saves,
            "unbound browser save event",
        )
        events.extend(out["events"])
        saves.extend(out["saves"])
        for j, q in enumerate(out["queries"]):
            if not j and row["queries"][q["index"]]["displaced"]:
                jobs = row["schedule"]["jobs"]
                window = jobs[(i + 1) % len(jobs)]["foreground"]
            opened = []
            for e in q["events"]:
                require(
                    e["event"] in (*APPS, ">")
                    and e
                    == {"window": window, "event": e["event"], "outcome": "applied"},
                    "navigation browser window",
                )
                if e["event"] in APPS and e["outcome"] == "applied":
                    window = e["event"]
                    opened.append(window)
            require(
                q["window"] == window and q["opens"] == opened,
                "navigation browser outcome",
            )
            events.extend(q["events"])
            opens.extend(q["opens"])
    require(
        events == row["received"]
        and saves == row["saved"]
        and opens == row["opens"]
        and dict(saves) == row["notes"],
        "browser outcomes differ",
    )
    issued = [a for a in row["actions"] if not a.get("interrupted")]
    for a, e in zip(issued, events, strict=True):
        key = {"page": ">", "open": a["goal"], "save": "save"}[a["kind"]]
        require(e["event"] == key, "unbound page event")
    require(
        [e["event"] for e in events if e["event"] in APPS and e["outcome"] == "applied"]
        == opens,
        "unbound browser open",
    )
    require(
        [
            [e["window"], a["input"][:-1] if e.get("truncated") else a["input"]]
            for a, e in zip(issued, events, strict=True)
            if e["event"] == "save" and e["outcome"] == "applied"
        ]
        == saves,
        "unbound browser save",
    )


def check_shadow(row):
    cmds = row["commands"]
    require(
        set(row["shadow"]) == {*POLICIES, "terminal_only", "no_replacements"},
        "shadow arms",
    )
    delivery_by_id = {
        t["ordinal"]: t["delivery"] for t in row["transactions"] if t["delivery"]
    }
    normal = [
        i for i, c in enumerate(cmds) if c["purpose"] != "receipt" or c["committed"]
    ]
    require(len(normal) == row["ticks"] <= 256, "session length")
    for kind, rows in row["shadow"].items():
        want = normal
        if kind == "terminal_only":
            want = [
                i
                for i, c in enumerate(cmds)
                if c["purpose"] != "receipt"
                or row["actions"][c["ordinal"]]["checks"][-1]["verdict"] == "accept"
            ]
        if kind == "no_replacements":
            want = [i for i, c in enumerate(cmds) if c["purpose"] != "receipt"]
        for i, output in zip(want, rows, strict=True):
            require(
                i == output["index"]
                and logits(output["logits"]) == output["proposal"]
                and output["ms"] >= 0,
                "shadow replay mismatch",
            )
            if kind == "delta":
                c = cmds[i]
                ref = (
                    c["logits"]
                    if "logits" in c
                    else delivery_by_id[c["ordinal"]]["candidate_logits"]
                )
                require(
                    np.allclose(output["logits"], ref, rtol=1e-5, atol=1e-5),
                    "live Delta differs from replay",
                )


def expected(row):
    """Reference bookmarks from the planned focus and exact saves on the page."""
    work, backup = row["schedule"]["work"], row["schedule"]["backup"]
    for k, (tx, out) in enumerate(
        zip(row["transactions"], row["outcomes"], strict=True)
    ):
        key = tx["condition"]
        app = row["schedule"]["jobs"][k]["foreground"]
        intact = out["saves"] == [[app, note(k)]]
        valid = intact and key not in REVISING
        if valid:
            work = app
        role = tx["role"] ^ int(key in REVISING) ^ int(key == "after_wait")
        targets = (work, backup) if not role else (backup, work)
        yield tx, out, valid, targets


def target_codes(row):
    return list(chain.from_iterable(t for _, _, _, t in expected(row)))
