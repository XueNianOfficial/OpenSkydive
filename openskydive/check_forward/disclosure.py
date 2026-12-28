"""Typed selection for release. No passthrough of private mappings or free-form messages."""

import re
from dataclasses import asdict
from math import isfinite

from . import MS, require
from .ledger import VISIBLE, ns

WINDOW = 45_000 * MS
STAGES = {
    "series",
    "session",
    "frame",
    "page",
    "policy",
    "numerical",
    "outcome",
    "recount",
    "verified",
}
STATUS = {
    "not_launched",
    "not_arrived",
    "initialization_failed",
    "setup_failed",
    "unstarted",
    "in_flight",
    "withdrawn",
    "blocked",
    "not_dispatched",
    "unresolved",
    "wrong",
    "unknown",
    "correct",
    "harm",
    "timeout",
    "missing_session",
}
TIMES = (
    "setup_start",
    "setup_ack",
    "setup_end",
    "d",
    "wake",
    "arrival",
    "notify",
    "receive",
    "notify_end",
    "register_start",
    "submit",
    "registered",
    "register_end",
    "wait_end",
    "work",
    "read_entry",
    "first_capture",
    "first_signal",
    "read",
    "proposal",
    "ready",
    "issue",
    "sent",
    "open_issue",
    "open_sent",
    "first_accept_raw",
    "accept_raw",
    "accept",
    "mutation",
    "first_apply",
    "apply",
    "commit",
    "consumer_end",
    "query_end",
    "handled",
    "settle_start",
    "settle_end",
    "release",
    "evidence_end",
    "completion",
    "close",
    "until",
    "actual_until",
    "planned_until",
    "invalidated",
    "first_denial",
    "blocked",
    "comparison_start",
    "comparison_end",
    "comparison_drained",
    "consumer_start",
    "validation",
    "revalidation",
    "gate_start",
    "gate_end",
    "candidate_ready",
    "candidate_end",
)
ORDER_TAGS = {
    "unknown_order",
    "expired_early",
    "expired_closed",
    "expired_queued",
    "expired_registered",
}
USE_TAGS = ORDER_TAGS | {"past_plan"}
TERMINAL_TAGS = {"wrong_value", "misdirected_input", "unknown_delivery"}
CLICK_TAGS = {"extra_click", "extra_flip"}
TAGS_BY_EVENT = {
    "proposal": ORDER_TAGS,
    "force": ORDER_TAGS,
    "issue": USE_TAGS,
    "state": USE_TAGS,
    "commit": USE_TAGS | {"wrong_memory"},
    "input": USE_TAGS | TERMINAL_TAGS | CLICK_TAGS,
    "application": {
        "wrong_visit",
        "wrong_write",
        "unexpected_write",
        "unexpected_navigation",
        "extra_visit",
        "extra_write",
        "unknown_mutation_order",
    },
}
INTERRUPTIONS = {
    "before_input",
    "partial_input",
    "wait",
    "no_block",
    "other_stop",
    "setup_failed",
    "delivered",
    "expired_delivery",
    "delivery_unknown",
    "unsafe",
}
STATES = {
    "unsent",
    "queued",
    "registered",
    "started",
    "reading",
    "proposed",
    "issued",
    "delivered",
    "verifying",
    "accepted",
    "validating",
    "candidate",
    "committed",
    "completed",
    "comparing",
    "compared",
    "consuming",
    "gate",
    "candidate_ready",
    "revalidating",
}
EVENTS = {
    "init_start",
    "init_end",
    "armed",
    "received",
    "registered",
    "setup_start",
    "setup_end",
    "setup_failed",
    "worker_guard",
    "unstarted",
    "acquire",
    "release",
    "command",
    "guard",
    "proposal_aborted",
    "withdrawn",
    "unresolved",
    "handled",
    "timeout",
    "settle_start",
    "settle_end",
    "settle_error",
    "encode_error",
    "dispatch_start",
    "dispatch_return",
    "validation",
    "discard_command",
    "discard_candidate",
    "finished",
}
GUARDS = {
    "reuse",
    "handoff",
    "start_read",
    "return",
    "reread",
    "locate",
    "proposal",
    "command_state",
    "dispatch",
    "input",
    "invoke",
    "save_guard",
    "save_return",
    "delivery",
    "commit",
}
REASONS = {"superseded", "identity", "obsolete", "closed", "stopped"}
INPUTS = {"Control+a", "insert", "Enter", "click"}
PURPOSES = {"init", "initial", "draft", "verify", "reread"}
DISPOSITIONS = {"available", "init", "aborted", "cleanup", "discard"}
ROUTES = {"idle", "early", "read", "check", "risk", "tie", "closed"}
BLOCKERS = {
    "unmarked",
    "original_forward",
    "source",
    "waiter",
    "owner",
    "replaced",
    "closing",
    "generation",
}
OPS = {"save", "open", "page"}
RESULTS = {"wait", "accept", "retry"}
SETUP = {"too_late", "prior_not_drained", "late_ack"}
KEYS = {"save", "miss", ">", *"ABCDEFGHIJKL"}
PAGES = {
    "reset",
    "initial",
    "before_setup",
    "after_setup",
    "draw",
    "before_input",
    "input",
    "after_input",
    "draft",
    "take",
    "append",
    "before_apply",
    "increment",
    "applied",
    "timer_end",
    "drained",
    "final",
}
CONSUMERS = {
    "committed",
    "obsolete",
    "interrupted",
    "timed_out",
    "visual_gate",
    "expired",
    "not_accepted",
    "foreground",
    "content",
    "malformed",
    "comparison",
    "comparison_pending",
    "comparison_value",
    "superseded",
    "superseded_read",
    "superseded_action",
    "publication_time",
    "publication_state",
    "publication_missing",
    "publication_order",
    "publication_entry",
    "publication_schema",
    "boundary",
    "read",
    "read_time",
    "source",
    "encoding",
    "generation",
    "draft_seq",
    "terminal",
    "order",
    "check_time",
    "verdict",
    "capture",
    "frame",
    "source_start",
    "observation_time",
    "frame_time",
    "encoding_time",
    "number",
    "counter",
    "cache",
    "probabilities",
    "changed_publication",
    "changed_lifecycle",
    "changed_observation",
    "publication_lifecycle",
    "sequence",
    "reading",
    "sent_generation",
    "run",
    "action",
    "request",
    "request_error",
    "action_time",
    "clock",
}


def label(value, allowed):
    require(value is None or type(value) is str and value in allowed, "unlisted label")
    return value


def bit(value):
    require(value is None or type(value) is bool, "expected boolean")
    return value


def index(value):
    require(
        value is None or type(value) is int and -4 <= value <= 100_000,
        "invalid local counter",
    )
    return value


def integer(value):
    require(type(value) is int and abs(value) <= 2**53 - 1, "lossy integer")
    return value


def duration(value):
    if value is None:
        return None
    require(abs(integer(value)) <= WINDOW, "unbounded relative stamp")
    return value


def number(value):
    require(
        type(value) in (float, int) and isfinite(value) and abs(value) <= 1e6,
        "non-scalar value",
    )
    return value


def vector(value, size, convert=number):
    require(type(value) is list and len(value) == size, "wrong vector length")
    return [convert(x) for x in value]


def ids(value):
    if value is None:
        return None
    require(type(value) is list and len(value) <= 100_000, "invalid identity list")
    require(all(type(x) is int and x >= 0 for x in value), "missing identity")
    return [index(x) for x in value]


def sha(value):
    require(
        type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "invalid digest"
    )
    return value


def app(value):
    return label(value, set("ABCDEFGHIJKL"))


def note(value):
    require(
        value is None
        or type(value) is str
        and (not value or re.fullmatch("项目进度0[0-9]完成", value)),
        "unlisted synthetic note",
    )
    return value


def value_or_xy(value):
    if type(value) is list:
        x, y = vector(value, 2, index)
        require(0 <= x < 960 and 0 <= y < 576, "outside controlled page")
        return [x, y]
    return note(value)


def scene(s):
    require(
        type(s["seed"]) is int and s["seed"] in range(416332, 416338), "unassigned seed"
    )
    require(
        type(s["page"]) is int
        and s["page"] in (0, 1)
        and type(s["tick"]) is int
        and 0 <= s["tick"] <= 100
        and s["flipped"] is not None
        and s["window"] is not None
        and s["status"] is not None
        and s["note"] is not None,
        "invalid scene",
    )
    return {
        "seed": s["seed"],
        "flipped": bit(s["flipped"]),
        "page": index(s["page"]),
        "tick": index(s["tick"]),
        "window": app(s["window"]),
        "note": note(s["note"]),
        "status": label(s["status"], {"busy", "refused", "ready", "saved"}),
    }


def mutation(field, value):
    if field == "opens":
        return app(value)
    require(
        field == "saves" and type(value) is list and len(value) == 2,
        "unassigned mutation",
    )
    return [app(value[0]), note(value[1])]


def pick(row, fields, convert=index):
    return {k: convert(row[k]) for k in fields if k in row}


def harm_records(items):
    result = {}
    for key, tags in items.items():
        require(
            type(key) is str
            and re.fullmatch(
                r"(?:(?:state|input|issue|application|commit|force):(?:0|[1-9][0-9]{0,4})"
                r"|proposal:(?:0|[1-9][0-9]{0,4}):[1-6])",
                key,
            )
            and type(tags) is list
            and tags
            and all(type(tag) is str for tag in tags)
            and len(set(tags)) == len(tags),
            "invalid event identity",
        )
        # One use has one starting phase. The event can also carry a separate
        # plan or value violation, but never another kind of operation's finding.
        require(
            set(tags) <= TAGS_BY_EVENT[key.partition(":")[0]]
            and len(ORDER_TAGS.intersection(tags)) <= 1
            and len(CLICK_TAGS.intersection(tags)) <= 1,
            "incompatible harm labels for this event",
        )
        result[key] = tags.copy()
    return result


def partial_use(d):
    """Fields identifying a granted state change, proposal, commit or forced submit."""
    point = d.get("point")
    require(
        point in ("proposal", "command_state", "handoff", "commit")
        and d.get("stopped") is False
        and d.get("reasons") == [],
        "invalid partial use",
    )
    result = {"point": point, "stopped": False, "reasons": []}
    keys = ("guard", "request", "owner", "version", "latest")
    if point == "commit":
        keys += ("action",)
    elif point == "handoff":
        require(
            d.get("forced") is d.get("eligible") is True
            and d.get("purpose") == "verify"
            and d.get("category") == "risk"
            and d.get("current") is True
            and d.get("changed") is d.get("closing") is False
            and d.get("blocked") == [],
            "unforced partial handoff",
        )
        result.update(
            forced=True,
            eligible=True,
            purpose="verify",
            category="risk",
            current=True,
            changed=False,
            closing=False,
            blocked=[],
        )
        keys += (
            "call",
            "call_version",
            "action",
            "check",
            "minimum",
            "prior",
            "cache_source",
            "waiting",
            "newest",
            "entry_seq",
            "result",
            "source",
        )
    else:
        require(
            d.get("purpose") == "initial" and d.get("disposition") == "available",
            "unavailable partial command observation",
        )
        result.update(purpose="initial", disposition="available")
        keys += ("call", "call_version", "command")
    for k in keys:
        require(type(d.get(k)) is int and 0 <= d[k] < 100_000, "invalid use identity")
        result[k] = d[k]
    return result


def partial_dispatch(d):
    """Only local identities survive. The public walk checks their causal order."""
    require(
        d.get("stopped") is False and d.get("reasons") == [],
        "revoked partial dispatch",
    )
    result = {"operation": label(d["operation"], OPS), "stopped": False, "reasons": []}
    fields = (
        "registered",
        "acquire",
        "version",
        "guard",
        "owner",
        "current",
        "latest",
        "guard_request",
        "guard_action",
        "start",
        "request",
        "action",
    )
    if "handled" in d:
        fields += ("handled", "first", "last")
    for k in fields:
        require(type(d.get(k)) is int and 0 <= d[k] < 100_000, "invalid dispatch link")
        result[k] = d[k]
    return result


def partial_page(record, clock, *, unbound=False):
    """Only an input attempt or an observed list append survives an incomplete audit."""
    kind = record["kind"]
    require(
        kind in ("input", "increment")
        and type(record["id"]) is int
        and 0 <= record["id"] < 100_000,
        "unidentified partial event",
    )
    result = {"kind": kind, "id": record["id"]}
    for key, limit in (("slot", 10), ("action", 100_000)):
        value = record.get(key)
        valid = type(value) is int and 0 <= value < limit
        require(valid or unbound, "unidentified partial event")
        result[key] = value if valid else None
    if clock is not None:
        fields = ("at", "start", "end") if kind == "input" else ("before", "at")
        result.update(pick(record, fields, clock.host))
    if kind == "input":
        name = label(record["input"], INPUTS)
        value = value_or_xy(record["value"])
        require(
            name is not None
            and (
                (name == "click" and type(value) is list)
                or (name == "insert" and type(value) is str)
                or (name in ("Enter", "Control+a") and value is None)
            ),
            "unexpected partial input",
        )
        result.update(input=name, value=value)
    else:
        field = label(record["effect"], {"saves", "opens"})
        value = mutation(field, record["value"])
        require(
            type(record["index"]) is int
            and record["index"] >= 0
            and value is not None
            and (field != "saves" or None not in value),
            "missing partial increment",
        )
        result.update(index=index(record["index"]), effect=field, value=value)
    return result


class Clock:
    """Coordinates in public files are signed integer ns from the same session's T0."""

    def __init__(self, t0, origin):
        require(type(t0) is type(origin) is int and 0 <= origin <= t0, "invalid origin")
        self.t0 = t0
        self.offset = duration(origin - self.t0)

    def host(self, at):
        return duration(at - self.t0) if type(at) is int else self._missing(at)

    def journal(self, stamp):
        return self.relative(ns(stamp)) if stamp is not None else None

    def relative(self, delta):
        return duration(integer(delta) + self.offset) if delta is not None else None

    @staticmethod
    def _missing(at):
        require(at is None, "invalid host stamp")


def request(row, task, clock):
    """The planned side is always regenerated from the frozen table."""
    fixed = asdict(task)
    require(
        all(row[k] == v and type(row[k]) is type(v) for k, v in fixed.items()),
        "reassigned request",
    )
    t = row["times"]
    times = pick(t, TIMES, clock.host) if clock else {}
    require(times.get("d", task.due) == task.due, "incorrect time origin")
    require(set(t) == set(times), "unlisted request clock or missing anchor")
    entry = {
        **fixed,
        "times": times,
        "version": index(row["version"]),
        "status": label(row["status"], STATUS),
        "harm": harm_records(row["harm"]),
        "setup": label(row.get("setup"), SETUP),
        "consumer": label(row.get("consumer"), CONSUMERS),
        **pick(
            row,
            (
                "Y",
                "T_a",
                "T_d",
                "first30_a",
                "first30_d",
                "wrong_proposals",
                "eligible",
                "forced",
                "sender_prefix",
            ),
        ),
        **pick(row, ("completion_a", "completion_d", "writer_wait"), duration),
        **pick(
            row,
            (
                "side_effects_known",
                "prefix_complete",
                "in_flight",
                "apply_return_late",
                "group_veto",
                "committed",
                "actual_page_change",
            ),
            bit,
        ),
        **pick(
            row,
            ("commands", "actions", "calls", "attempts", "command_prefix", "proposals"),
            ids,
        ),
    }
    if row.get("seen") is not None:
        seen = row["seen"]
        entry["seen"] = pick(
            seen,
            ("received", "calls", "inputs", "increments", "commands", "stage_ids"),
            ids,
        )
        entry["seen"]["stages"] = [label(s, EVENTS) for s in seen["stages"]]
        registration = seen["registration"]
        entry["seen"]["registration"] = (
            pick(registration, ("id", "slot", "serial", "version"))
            if registration is not None
            else None
        )
        entry["seen"]["dispatches"] = [partial_dispatch(d) for d in seen["dispatches"]]
        entry["seen"]["uses"] = [partial_use(d) for d in seen["uses"]]
        page_claims = seen.get("page", [])
        for kind, key in (("input", "inputs"), ("increment", "increments")):
            require(
                [e["id"] for e in page_claims if e["kind"] == kind] == seen[key],
                "missing partial page event",
            )
        require(
            all(e["kind"] in {"input", "increment"} for e in page_claims)
            and [e["id"] for e in page_claims]
            == sorted({e["id"] for e in page_claims}),
            "duplicate or unexpected partial page event",
        )
        entry["seen"]["page"] = [partial_page(e, clock) for e in page_claims]
    if "raw_proposals" in row:
        entry["raw_proposals"] = [
            {**pick(p, ("proposal", "event")), "retained": bit(p["retained"])}
            for p in row["raw_proposals"]
        ]
    if "settle_blocks" in row:
        entry["settle_blocks"] = [
            [index(owner), duration(d)] for owner, d in row["settle_blocks"]
        ]
    if row.get("revision") is not None:
        r = row["revision"]
        entry["revision"] = {
            "prior": index(r["prior"]),
            "stage": label(r["stage"], STATES),
            "input_calls": index(r["input_calls"]),
            "interruption": label(r["interruption"], INTERRUPTIONS),
            "intercepted": bit(r["intercepted"]),
            **pick(
                r,
                ("blocked", "handled", "invalidated", "settled", "released"),
                clock.host,
            ),
            **pick(
                r,
                (
                    "in_flight",
                    "already_complete",
                    "before_input",
                    "comparison_active",
                    "consumer_active",
                ),
                bit,
            ),
        }
    if "before" in row:
        entry.update(before=scene(row["before"]), after=scene(row["after"]))
    return entry


def event(e, clock):
    kind = label(e["kind"], EVENTS)
    result = {
        "kind": kind,
        "at": clock.host(e["at"]),
        **pick(
            e,
            (
                "id",
                "request",
                "action",
                "call",
                "entry_seq",
                "frame",
                "slot",
                "serial",
                "version",
                "command",
                "index",
                "first",
                "last",
                "revision",
                "current",
                "latest",
            ),
        ),
        **pick(
            e, ("ack", "start", "checked", "sender_ready", "ready", "t0"), clock.host
        ),
        **pick(e, ("journal_at",), clock.journal),
        **pick(e, ("blocked",), bit),
    }
    if kind == "guard":
        p = e["permission"]
        result.update(
            point=label(e["point"], GUARDS),
            operation=label(e.get("operation"), OPS),
            purpose=label(e.get("purpose"), PURPOSES),
            input=label(e.get("input"), INPUTS),
            permission={
                **pick(p, ("owner", "request", "version", "latest")),
                **pick(p, ("at", "finished", "close"), clock.host),
                "stopped": bit(p["stopped"]),
                "reasons": [label(v, REASONS) for v in p["reasons"]],
            },
        )
    if kind in ("unstarted", "worker_guard"):
        result["reasons"] = [label(v, REASONS) for v in e["reasons"]]
    if kind == "withdrawn":
        result["point"] = label(
            e["point"],
            GUARDS | {"returned after revocation", "superseded during command"},
        )
    if kind == "unresolved":
        result["reason"] = label(
            e["reason"], {"no target or page button", "foreground ambiguous"}
        )
    if kind == "setup_end":
        result["failure"] = label(e["failure"], SETUP)
    if kind == "discard_command":
        result["logits"] = vector(e["logits"], 13)
    if kind == "validation":
        visible = e["visible"]
        require(
            set(visible) == set(VISIBLE)
            and all(type(visible[k]) is int and visible[k] >= 0 for k in VISIBLE)
            and e["terminal"] is False,
            "missing live evidence boundary",
        )
        result.update(visible=pick(visible, VISIBLE), terminal=False)
    return result


def page(e, clock):
    result = {
        "kind": label(e["kind"], PAGES),
        **pick(e, ("id", "action", "slot", "ordinal", "index", "draw")),
        **pick(e, ("at", "start", "end", "before"), clock.host),
        **pick(e, ("pending", "cancelled"), bit),
    }
    if "state" in e:
        s = e["state"]
        result.update(
            scene=scene(s["scene"]),
            fault=label(s["faults"].get("save"), {"delay"}),
            log=[
                {
                    "event": label(x["event"], KEYS),
                    "window": app(x["window"]),
                    "outcome": label(x.get("outcome"), {"applied", "refused"}),
                }
                for x in s["log"]
            ],
            notes={app(k): note(v) for k, v in s["notes"].items()},
            opens=[app(a) for a in s["opens"]],
            saves=[mutation("saves", v) for v in s["saves"]],
        )
    if e["kind"] == "increment":
        result.update(
            effect=label(e["effect"], {"opens", "saves"}),
            value=mutation(e["effect"], e["value"]),
        )
    elif e["kind"] == "append":
        result.update(
            key=label(e["record"]["event"], KEYS), window=app(e["record"]["window"])
        )
    elif e["kind"] in {"take", "draft", "before_apply", "input"}:
        result["value"] = value_or_xy(e["value"])
        if "input" in e:
            result["input"] = label(e["input"], INPUTS)
        if "key" in e:
            result["key"] = label(e["key"], KEYS)
    elif e["kind"] == "timer_end":
        require(e["error"] is None, "unverified timer")
        result["error"] = None
    return result


def trusted(e):
    return {
        "type": label(e["type"], {"click", "keydown"}),
        "page_ms": number(e["at"]),
        **pick(e, ("ordinal", "button", "x", "y")),
        **pick(e, ("trusted", "field", "focused"), bit),
        **pick(e, ("value",), note),
    }


def delivery(fact, clock):
    raw = fact["delivery"]
    return {
        "key": label(fact["key"], KEYS),
        "open": app(fact["open"]),
        "write": mutation("saves", fact["write"])
        if fact["write"] is not None
        else None,
        "before": scene(fact["before"]),
        "after": scene(fact["after"]),
        "inputs": ids(fact["inputs"]),
        **pick(
            fact,
            ("mutation_start", "mutation", "application_start", "applied", "timer_end"),
            clock.host,
        ),
        **pick(fact, ("flip", "ready_before", "blocked"), bit),
        "delivery": None
        if raw is None
        else {
            "ordinal": index(raw["ordinal"]),
            "trusted": bit(raw["trusted"]),
            "interval": vector(raw["interval"], 2, clock.host),
            "order": vector(
                raw["order"],
                2,
                lambda s: label(
                    s,
                    {
                        "live",
                        "sender_late",
                        "queued",
                        "registered",
                        "early",
                        "closed",
                    },
                ),
            ),
        },
    }
