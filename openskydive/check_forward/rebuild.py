"""Reconstruct the event joins from the public, relative clocks without an online model.

Only differences survive disclosure. Shift an entire session to the same positive origin
for the existing interval checks. The shift has no relationship to the host's uptime.
Pixels, private model reruns and Job containment still require the separate local audit.
"""

from dataclasses import asdict
from itertools import pairwise
from math import exp

from . import MS, require
from .chain import PHASES
from .cost import measure
from .detail import describe
from .disclosure import WINDOW, duration, integer
from .ledger import ns
from .outcome import adjudicate
from .paired import missing
from .plan import anchored, schedule
from .policy import PolicyAudit
from .projection import projected
from .provenance import VisionAudit
from .store import stable
from .timeline import Timeline, ordered
from .truth import reconcile
from .witness import exposures, routes, verify_rows

T0 = WINDOW + 1


def select(record, *keys):
    return {k: record[k] for k in keys if k in record}


def convert(record, fn, *keys):
    return {k: fn(record[k]) for k in keys if k in record}


def host(at):
    return None if at is None else T0 + duration(at)


def evaluations(action):
    """A cancelled Receipt still contributes two model invocations, and no verdict."""
    for check in action["checks"]:
        require(
            check["at"] is not None
            and check["verdict"] is not None
            and "drained" not in check,
            "missing terminal event for a recorded check",
        )
        yield check
    last = action["comparison_timeout"]
    if last is not None:
        require(
            action["kind"] == "save"
            and action.get("timed_out") is True
            and last["check"] == len(action["checks"])
            and last["at"] is last["verdict"] is None
            and last["receipt"] is not None
            and last["original"] == "accept"
            and last["receipt"]["return"] <= last["drained"],
            "unproven interrupted comparison",
        )
        yield last


class Rebuild:
    def __init__(self, spec, session, public):
        self.spec, self.session, self.p = spec, session, public
        self.offset = duration(public["journal_offset"])
        require(self.offset <= 0, "journal starts after T0")
        end = public["producer_end"]
        self.j = {
            **public["publication"],
            "run": public["name"],
            "origin_ns": host(self.offset),
            "origin_bounds": [host(x) for x in public["journal_bounds"]],
            "end": self.ms(public["journal_end"]),
            "producer_end": {
                **select(end, "generation", "latest", "unpublished"),
                **convert(end, self.ms, "closing_at", "drained_at"),
            },
            "readings": [],
            "rejects": [],
            "reads": [],
            "actions": [],
            "effects": [],
            "receipts": [],
        }
        self.data = {
            "t0": T0,
            "session": session,
            "name": public["name"],
            "journal": self.j,
            "entries": [],
            "calls": [],
            "events": [],
            "page": [],
        }
        self.models = {k: [] for k in ("reader", "effect", "receipt", "delta", "gate")}
        self.evidence = {"captures": [], "models": self.models, "draws": []}

    def elapsed(self, at):
        if at is not None:
            value = duration(at) - self.offset
            require(0 <= value <= WINDOW, "invalid relative journal time")
            return value

    def ms(self, at):
        """Re-enter the original six-decimal millisecond interface only if lossless."""
        if at is not None:
            value = self.elapsed(at)
            stamp = value / MS
            require(ns(stamp) == value, "journal clock not reversible")
            return stamp

    def lifecycle(self):
        p = self.p
        phases = [(s["phase"], host(s["at"])) for s in p["phases"]]
        require(tuple(k for k, _ in phases) == PHASES, "missing session phase")
        self.data["stages"] = phases
        agenda, _ = schedule(self.spec, self.session)
        releases = []
        for planned, d in zip(anchored(agenda, T0), p["releases"], strict=True):
            require(
                (planned.due, planned.slot, planned.kind)
                == (host(d["due"]), d["slot"], d["kind"]),
                "public release differs from frozen agenda",
            )
            releases.append(
                {
                    "item": asdict(planned),
                    "serial": d["serial"],
                    **convert(d, host, "wake", "inserted", "notified", "notify_end"),
                }
            )
        self.data["deliveries"] = releases
        for event in p["events"]:
            row = {
                **event,
                **convert(
                    event,
                    host,
                    "at",
                    "ack",
                    "start",
                    "checked",
                    "sender_ready",
                    "ready",
                    "t0",
                ),
                **convert(event, self.ms, "journal_at"),
            }
            if "permission" in event:
                guard = event["permission"]
                row["permission"] = {
                    **guard,
                    **convert(guard, host, "at", "finished", "close"),
                }
            self.data["events"].append(row)
        require(
            ordered(
                host(-p["cost"]["startup"]),
                *self.j["origin_bounds"],
                *(at for _, at in phases[:5]),
                self.data["events"][0]["at"],
                T0,
                T0 + 10_000 * MS,
                self.data["events"][-1]["at"],
                *(at for _, at in phases[5:]),
                host(10_000 * MS + p["cost"]["shutdown"]),
            ),
            "public lifecycle order",
        )
        self.j["demands"] = [
            [self.ms(r["at"]), r["version"], r["goal"]] for r in p["demands"]
        ]
        for out, name, fields in (
            (
                "requests",
                "versions",
                ("submitted_at", "registered_at", "invalidated_at", "end"),
            ),
            ("generations", "generations", ("start", "end", "after", "boundary")),
            ("boundaries", "boundaries", ("at",)),
            ("attempts", "attempts", ("at",)),
            ("commands", "commands", ("start", "end", "at")),
            ("queries", "queries", ("ready", "end")),
        ):
            self.j[out] = [{**r, **convert(r, self.ms, *fields)} for r in p[name]]

    def page(self):
        self.data["trusted"] = [
            {**event, "at": event["page_ms"]} for event in self.p["trusted"]
        ]
        painted = []
        for event in self.p["pages"]:
            row = {**event, **convert(event, host, "at", "start", "end", "before")}
            if "scene" in event:
                row["state"] = {
                    **select(event, "scene", "notes", "opens", "saves"),
                    "faults": {"save": event["fault"]}
                    if event["fault"] is not None
                    else {},
                    "log": [
                        {
                            k: v
                            for k, v in record.items()
                            if k != "outcome" or v is not None
                        }
                        for record in event["log"]
                    ],
                }
            if event["kind"] == "draw":
                painted.append(event["scene"])
            if event["kind"] == "append":
                row["record"] = {"event": event["key"], "window": event["window"]}
            self.data["page"].append(row)
        for draw, scene in zip(self.p["draws"], painted, strict=True):
            self.evidence["draws"].append(
                {
                    **draw,
                    "scene": scene,
                    **convert(draw, host, "start", "show", "ack", "end"),
                }
            )

    def frame(self, f):
        self.evidence["captures"].append(
            {
                **select(f, "seq", "jpeg", "rgb"),
                **convert(
                    f,
                    host,
                    "start_ns",
                    "start",
                    "cdp_end",
                    "decode_start",
                    "decode_end",
                    "returned",
                    "end_ns",
                ),
                **convert(f, self.ms, "frame_start", "frame_end"),
            }
        )
        e = f["entry"]
        if e is not None:
            cache = e["cache"]
            entry = {
                **e,
                "entry": self.elapsed(e["at"]),
                "capture_start": self.elapsed(e["capture_start"]),
                "cache": {**cache, **convert(cache, self.elapsed, "start", "boundary")},
                **convert(
                    e,
                    host,
                    "decided",
                    "dispatched",
                    "submit_start",
                    "submit_end",
                    "returned",
                ),
            }
            for point in ("reuse", "handoff"):
                if point in e:
                    entry[point] = {**e[point], "checked": host(e[point]["checked"])}
            self.data["entries"].append(entry)
        o = f["output"]
        if o is None:
            return
        self.j["readings"].append(
            {
                **o,
                **convert(
                    o, self.ms, "entry", "start", "end", "source_start", "published_at"
                ),
            }
        )
        if o["reason"] != "normal":
            return
        require(
            all(type(x) is float and 0 <= x <= 1 for x in o["scores"])
            and all(type(v) is int and 0 <= v < 540 for v in o["cells"]),
            "invalid pooled Reader evidence",
        )
        w = o["worker"]
        scope = w["scope"]
        self.models["reader"].append(
            {
                "seq": f["seq"],
                "grid": o["grid"],
                **select(w, "cycles", "before_class", "after_class", "same_processor"),
                **convert(w, host, "see_start", "worker", "start", "end", "returned"),
                "affinity": [
                    {
                        **scope,
                        **convert(
                            scope, host, "start", "end", "bound_at", "returned_at"
                        ),
                    }
                ],
            }
        )

    def read(self, q):
        row = {
            **select(
                q,
                "id",
                "purpose",
                "version",
                "request",
                "action",
                "check",
                "minimum",
                "frame",
                "source",
                "read",
            ),
            **convert(q, self.elapsed, "after", "start", "exit"),
            **convert(q, host, "returned", "classified"),
            "reject_begin": len(self.j["rejects"]),
            "disposition": q["use"],
        }
        for rejection in q["rejections"]:
            require(
                rejection["id"] == len(self.j["rejects"]), "changed rejection order"
            )
            self.j["rejects"].append(self.reading(rejection))
        row["reject_end"] = len(self.j["rejects"])
        if q["raw"] is not None:
            require(q["error"] is None, "failed read has a delivered value")
            self.j["reads"].append(self.reading(q["raw"]))
        else:
            require(q["error"] is not None, "unexplained aborted call")
            row["error"] = q["error"]
        self.data["calls"].append(row)

    def reading(self, r):
        return {
            **select(r, "seq", "source", "min_seq", "generation"),
            **convert(r, self.ms, "start", "end", "after", "boundary"),
        }

    def action(self, a):
        record = {
            **select(
                a,
                "input",
                "goal",
                "seq",
                "version",
                "kind",
                "draft_seq",
                "input_blocked",
                "interrupted",
                "timed_out",
            ),
            **convert(
                a,
                self.ms,
                "issue",
                "sent",
                "draft_at",
                "expect_start",
                "expected_at",
                "blocked_at",
            ),
            "guards": [[self.ms(at), ok] for at, ok in a["guards"]],
            "checks": [],
        }
        for c in evaluations(a):
            check = {
                "at": self.ms(c["at"]),
                "verdict": c["verdict"],
                "seq": c["after"],
                "raw": c["probabilities"],
            }
            self.j["effects"].append(
                {
                    "start": self.ms(c["begin"]),
                    "end": self.ms(c["return"]),
                    "raw": check["raw"],
                    "verdict": c["original"],
                }
            )
            self.models["effect"].append(
                {
                    **select(c, "kind", "goal", "features", "logits"),
                    **convert(c, host, "start", "end"),
                }
            )
            receipt = c["receipt"]
            if receipt is not None:
                check["mismatch"] = receipt["mismatch"]
                self.j["receipts"].append(
                    {
                        "start": self.ms(receipt["begin"]),
                        "end": self.ms(receipt["return"]),
                        "mismatch": receipt["mismatch"],
                    }
                )
                self.models["receipt"].append(
                    {
                        "logits": [receipt["logit"]],
                        "gray": receipt["gray"],
                        **convert(receipt, host, "start", "end"),
                    }
                )
            if c["at"] is not None:
                record["checks"].append(check)
            else:
                record["comparison_timeout"] = {
                    **select(c, "check", "call", "effect"),
                    "receipt": receipt["id"],
                    "drained": self.ms(c["drained"]),
                }
        self.j["actions"].append(record)

    def policy(self):
        self.j["transactions"] = []
        for tx in self.p["transactions"]:
            row = {**tx, **convert(tx, self.ms, "receipt_at")}
            d = tx["delivery"]
            if d is not None:
                trace = row["delivery"] = {
                    **d,
                    **convert(
                        d,
                        self.ms,
                        "queued",
                        "start",
                        "end",
                        "duplicate_end",
                        "worker_start",
                        "computed",
                        "worker_end",
                    ),
                }
                for field in ("gate_logits", "candidate_logits"):
                    if trace[field] is None:
                        del trace[field]
                if "redelivery" in d:
                    prev = d["redelivery"]
                    trace["redelivery"] = {
                        **prev,
                        **convert(prev, self.ms, "at", "end"),
                    }
            self.j["transactions"].append(row)
        for kind in ("delta", "gate"):
            self.models[kind] = [
                {**select(m, "input", "logits"), **convert(m, host, "start", "end")}
                for m in self.p[kind]
            ]

    def recover(self):
        self.lifecycle()
        self.page()
        for f in self.p["frames"]:
            self.frame(f)
        for q in self.p["calls"]:
            self.read(q)
        for a in self.p["actions"]:
            self.action(a)
        self.policy()
        return self.data, self.evidence


def components(cost):
    """Check the arithmetic of the disclosed cost components, without simulating a Job."""
    for total, parts in (("cpu", "cpu_parts"), ("lifetime_cpu", "lifetime_parts")):
        values = cost[parts]
        require(
            len(values) == 2
            and all(integer(v) >= 0 and v % 100 == 0 for v in values)
            and sum(values) == cost[total],
            "different CPU time components",
        )
    errors = cost["endpoint_errors"]
    require(
        all(
            x <= y
            for x, y in zip(cost["cpu_parts"], cost["lifetime_parts"], strict=True)
        )
        and cost["job_processes"] >= 2
        and cost["lifetime"] == cost["startup"] + 10_000 * MS + cost["shutdown"]
        and cost["shutdown"] >= 0
        and cost["startup"] > 0
        and len(errors) == 2
        and all(len(row) == 2 and ordered(*row) for row in errors)
        and cost["endpoints_ok"]
        is all(abs(x) <= 5 * MS for row in errors for x in row),
        "unbound CPU time or endpoints",
    )
    return select(
        cost,
        "cpu",
        "lifetime_cpu",
        "cpu_parts",
        "lifetime_parts",
        "job_processes",
        "endpoints_ok",
        "endpoint_errors",
        "lifetime",
        "startup",
        "shutdown",
    )


def agree(p, ref):
    return (
        type(p) is float
        and 0 <= p <= 1
        and abs(p - ref) <= 1e-5 + 1e-5 * abs(ref)
        and (p >= 0.5) == (ref >= 0.5)
    )


def vectors(public, policy):
    """Check inputs and activations. Only the local audit can verify weights or pixels."""
    for a in public["actions"]:
        for c in evaluations(a):
            goal = c["goal"]
            positions = (goal, 13 + goal, 25, 26, 27, 28)
            features = [
                policy.source(c[side])["scores"][idx]
                for side in ("before", "after")
                for idx in positions
            ] + [float(n == c["kind"]) for n in range(3)]
            logits = c["logits"]
            values = [exp(x - max(logits)) for x in logits]
            require(
                stable(features) == stable(c["features"])
                and all(
                    agree(p, x / sum(values))
                    for p, x in zip(c["probabilities"], values, strict=True)
                ),
                "changed Effect inputs or probabilities",
            )
            r = c["receipt"]
            if r is not None:
                x = exp(-abs(r["logit"]))
                prob = (1 if r["logit"] >= 0 else x) / (1 + x)
                require(agree(r["mismatch"], prob), "changed Receipt probability")
    frame_changes = [
        b["seq"] for a, b in pairwise(public["frames"]) if a["rgb"] != b["rgb"]
    ]
    draw_changes = [
        b["id"] for a, b in pairwise(public["draws"]) if a["rgb"] != b["rgb"]
    ]
    counts = {
        **{k: len(rows) for k, rows in policy.models.items()},
        "paints": len(public["draws"]),
        "captures": len(public["frames"]),
        "gates": sum(
            f["entry"] is not None and f["entry"]["cache"]["changed"] is not None
            for f in public["frames"]
        ),
    }
    errors = public["offline"]["errors"]
    required = {"pooled"} if counts["reader"] else set()
    if counts["effect"]:
        required.update(("effect_logits", "effect_probability"))
    if counts["receipt"]:
        required.add("mismatch")
    require(
        set(errors) == required
        and all(
            0 <= v <= (1e-4 if k == "effect_logits" else 2e-5)
            for k, v in errors.items()
        ),
        "invalid local numerical attestation",
    )
    return {
        "counts": {k: v for k, v in counts.items() if v},
        "errors": errors,
        "changed": frame_changes,
        "draw_changes": draw_changes,
        "draw_rgb": [d["rgb"] for d in public["draws"]],
    }


def partial_claims(row, task, owners):
    """Cross-check the surviving indices without granting credit for an unverified trace."""
    seen = row["seen"]
    version = row["version"]
    require(
        type(seen["stages"]) is list
        and None not in seen["stages"]
        and seen["stages"].count("received") == len(seen["received"])
        and seen["stages"].count("registered") == int(version is not None)
        and (
            version is None
            or type(version) is int
            and version == 4 + 3 * (task.request // 2) + task.request % 2
        )
        and (version is not None or not (seen["commands"] or seen["page"])),
        "unbound partial registration",
    )
    for key in ("received", "commands", "calls"):
        values = seen[key]
        require(
            type(values) is list and values == sorted(set(values)),
            "repeated partial identity",
        )
        for value in values:
            require((key, value) not in owners, "partial identity assigned twice")
            owners[key, value] = task.request
    visits = writes = 0
    for e in seen["page"]:
        action = e["action"]
        stamps = ("at", "start", "end") if e["kind"] == "input" else ("before", "at")
        require(
            (all(k in e for k in stamps) or all(k not in e for k in stamps))
            and ordered(-WINDOW, *(e[k] for k in stamps if k in e), WINDOW)
            and e["slot"] == task.request // 2
            and ("page", e["id"]) not in owners
            and owners.setdefault(("action", action), task.request) == task.request,
            "partial page event out of order, reassigned or owned twice",
        )
        owners["page", e["id"]] = task.request
        if e["kind"] != "increment":
            continue
        labels = set()
        if e["effect"] == "opens":
            visits += 1
            if task.operation == "save":
                labels.add("unexpected_navigation")
            elif e["value"] != task.target:
                labels.add("wrong_visit")
            if visits > 1 or task.code == "O":
                labels.add("extra_visit")
        elif e["effect"] == "saves":
            writes += 1
            if writes > 1:
                labels.add("extra_write")
            if task.operation != "save":
                labels.add("unexpected_write")
            elif e["value"] != [task.target, f"项目进度{task.request // 2:02d}完成"]:
                labels.add("wrong_write")
        require(
            labels <= set(row["harm"].get(f"application:{action}", ())),
            "observed adverse increment lost during disclosure",
        )


def failure(spec, session, p):
    """Salvaged observations do not bring back action credit or known absence of harm."""
    require(
        p["supervision"] is False and p["stage"] not in ("verified", None),
        "partial session claims supervision",
    )
    statuses = {r["status"] for r in p["rows"]}
    require(
        (
            not statuses.intersection(
                {"not_launched", "missing_session", "initialization_failed"}
            )
            or len(statuses) == 1
        )
        and ("not_launched" not in statuses or p["stage"] == "series")
        and not {"not_arrived", "initialization_failed"} <= statuses,
        "inconsistent session availability",
    )
    rows, owners = [], {}
    tail = False
    for r, task in zip(p["rows"], schedule(spec, session)[1], strict=True):
        status = r["status"]
        require(not tail or status == "not_arrived", "interrupted sender prefix")
        tail = status == "not_arrived"
        require(
            status
            in (
                "not_launched",
                "not_arrived",
                "initialization_failed",
                "missing_session",
                "unknown",
            )
            and r["side_effects_known"] is (status == "not_launched"),
            "unverified status or known effects",
        )
        row = missing(task, status)
        row.update(side_effects_known=r["side_effects_known"])
        if status == "unknown":
            row.update(**select(r, "seen", "version", "harm"))
            if "seen" in row:
                partial_claims(r, task, owners)
                row["seen"] = {
                    **r["seen"],
                    "page": [
                        {**e, **convert(e, host, "at", "before", "start", "end")}
                        for e in r["seen"]["page"]
                    ],
                }
            else:
                require(
                    not r["times"] and r["version"] is None and not r["harm"],
                    "partial claim without an event stream",
                )
            if r["times"]:
                t = r["times"]
                require(
                    set(t) == {"arrival", "d"}
                    and t["d"] == task.due
                    and ordered(t["d"], t["arrival"], WINDOW),
                    "partial clock",
                )
                row["times"] = convert(t, host, "arrival", "d")
        rows.append(row)
    return {
        "verified": False,
        "name": session[0] + session[3],
        "stage": p["stage"],
        "supervision": False,
        "t0": T0,
        "rows": rows,
    }


def recover(spec, session, public):
    """Re-adjudicate all 20 rows before summarizing. Require the same public bytes."""
    data = evidence = None
    if public["verified"] is False:
        summary = failure(spec, session, public)
    else:
        require(
            public["verified"] is True
            and type(public["supervision"]) is bool
            and public["stage"] == "verified",
            "unrecognized session status",
        )
        data, evidence = Rebuild(spec, session, public).recover()
        tl = Timeline(data, spec)
        vision = VisionAudit(tl, evidence)
        reconcile(tl, spec, evidence)
        policy = PolicyAudit(tl, vision, evidence, spec)
        numeric = vectors(public, policy)
        rows = adjudicate(tl, vision)
        obs = measure(tl, evidence, vision, numeric, components(public["cost"]))
        exposures(data, evidence, obs, None, numeric)
        routes(data, evidence, obs)
        verify_rows(data, evidence, rows, obs)
        summary = {
            "name": session[0] + session[3],
            "verified": True,
            "supervision": public["supervision"],
            "journal_origin": tl.origin,
            "t0": T0,
            "rows": rows,
            "initialization": policy.initialization,
            "steps": policy.steps,
            "checks": policy.checks,
            "gates": policy.gates,
            "numeric": numeric,
            "observations": obs,
            "cost": obs["cost"],
            "detail": describe(tl, vision, obs),
        }
    require(
        stable(projected(spec, session, summary, data, evidence)) == stable(public),
        "public evidence differs from the reconstructed event joins",
    )
    return summary
