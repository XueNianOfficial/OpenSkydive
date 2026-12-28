"""Hand-authored event tables with invented times, outputs and asset IDs.

These are in-memory counterexamples for the two offline walks. They contain no
model data, private files, process identities, collection ticket or release.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass
from math import log

import pytest

from openskydive.check_forward import MS
from openskydive.check_forward.cost import measure
from openskydive.check_forward.detail import combined, describe
from openskydive.check_forward.outcome import adjudicate
from openskydive.check_forward.plan import anchored, layout_at, plan, schedule, sessions
from openskydive.check_forward.policy import PolicyAudit
from openskydive.check_forward.projection import projected
from openskydive.check_forward.provenance import VisionAudit
from openskydive.check_forward.rebuild import recover
from openskydive.check_forward.release import privacy
from openskydive.check_forward.store import stable
from openskydive.check_forward.timeline import Timeline
from openskydive.check_forward.truth import buttons, reconcile
from openskydive.check_forward.witness import exposures, routes, verify_rows

# Host uptime is deliberately much larger than any allowed disclosure stamp.
BASE = 3_000_000_001_023_457
OFFSET_MS = 1100


@dataclass(frozen=True)
class EarlyO:
    """Artificial clock for the entire O handler, in eighths of a ms from 8165 ms."""

    tick: int

    def __add__(self, ticks):
        return EarlyO(self.tick + ticks)


def offset(t):
    return 8165 * MS + t.tick * (MS // 8) if isinstance(t, EarlyO) else t * MS


def host(t):
    return BASE + offset(t)


def ms(t):
    return ns(t) / MS


def ns(t):
    return OFFSET_MS * MS + offset(t)


def hot(n, value):
    return [float(i == value) for i in range(n)]


def key(n):
    return f"{n:064x}"


class Tables:
    """First pair: D0→R0, O→V, optional interrupted X1→U and failed setups."""

    def __init__(
        self,
        arm,
        late=False,
        *,
        timeout=False,
        unstarted=False,
        wait=False,
        prefix=None,
        take_at=None,
    ):
        assert not (unstarted and wait)
        assert prefix is None or type(prefix) is int and 0 <= prefix <= 3
        assert (prefix == 3) is (take_at is not None)
        self.spec = plan()
        self.session = next(
            s for s in sessions(self.spec) if s[0] == "P01" and s[3] == arm
        )
        self.arm, self.late, self.timeout = arm, late, timeout
        self.unstarted, self.wait, self.prefix = unstarted, wait, prefix
        self.prepared = {0, 8} if prefix is None else {0, 6, 8}
        self.layout = layout_at(self.spec, self.session[2])
        self.j = {
            "run": "P01" + arm,
            "format": "openskydive.online.v1",
            "publication": True,
            "publication_lifecycle": True,
            "origin_ns": host(-OFFSET_MS),
            "origin_bounds": [host(-OFFSET_MS) - 1, host(-OFFSET_MS) + 1],
            **{
                k: []
                for k in (
                    "requests",
                    "commands",
                    "actions",
                    "attempts",
                    "queries",
                    "transactions",
                    "boundaries",
                    "demands",
                    "generations",
                    "reads",
                    "rejects",
                    "readings",
                    "receipts",
                    "effects",
                )
            },
        }
        self.models = {k: [] for k in ("reader", "gate", "delta", "effect", "receipt")}
        self.captures, self.draws = [], []
        self.ev = {
            "captures": self.captures,
            "draws": self.draws,
            "models": self.models,
        }
        self.events, self.page, self.calls, self.entries = [], [], [], []
        self.data = {
            "name": self.j["run"],
            "session": list(self.session),
            "journal": self.j,
            "t0": BASE,
            "events": self.events,
            "page": self.page,
            "calls": self.calls,
            "entries": self.entries,
            "trusted": [],
            "deliveries": [],
            "stages": [
                [k, host(v)]
                for k, v in (
                    ("loading", -1090),
                    ("loaded", -1080),
                    ("launch", -1070),
                    ("page", -1060),
                    ("continuous", -1040),
                    ("reader_drained", 10010),
                    ("capture_drained", 10012),
                    ("sealed_page", 10016),
                    ("browser_closed", 10020),
                )
            ],
        }
        self.slot, self.i, self.k = -4, None, None
        self.state = {
            "scene": {
                "seed": 416332,
                "flipped": False,
                "page": 0,
                "tick": 0,
                "status": "ready",
                "window": "B",
                "note": "",
            },
            "notes": {},
            "log": [],
            "opens": [],
            "saves": [],
            "faults": {},
        }
        self.close, self.prior = None, None
        self.scenes = {}
        self.boot()
        self.agenda()
        self.d_and_r()
        if prefix is not None:
            self.x_and_u(prefix, take_at)
        self.revision()
        self.final()

    def emit(self, t, kind, **info):
        self.events.append({"kind": kind, "at": host(t), "request": self.i, **info})

    def snapshot(self, t, kind, *, state=True, **fields):
        self.page.append(
            {
                "at": host(t),
                "action": self.k,
                "slot": self.slot,
                "kind": kind,
                **({"state": deepcopy(self.state)} if state else {}),
                **fields,
            }
        )

    def paint(self, t):
        n = len(self.draws)
        self.draws.append(
            {
                "id": n,
                "start": host(t),
                "show": host(t + 2),
                "ack": host(t + 3),
                "end": host(t + 4),
                "scene": self.state["scene"].copy(),
                "slot": self.slot,
                "action": self.k,
                "png": key(1000 + n),
            }
        )
        self.snapshot(t + 1, "draw", draw=n)

    def arrange(self, t, slot, app, side, tick, delay):
        self.slot = slot
        self.snapshot(t, "before_setup")
        self.state["scene"].update(
            window=app, page=side, status="ready", note="", tick=tick
        )
        self.state["faults"] = {"save": "delay"} if delay else {}
        self.paint(t + 1)
        self.snapshot(t + 6, "after_setup")

    def version(self, t, purpose):
        rows = self.j["requests"]
        if rows:
            rows[-1].update(invalidated_at=ms(t), end=ms(t))
        v = len(rows) + 1
        rows.append(
            {
                "version": v,
                "purpose": purpose,
                "submitted_at": ms(t),
                "registered_at": ms(t + 1),
                "invalidated_at": None,
            }
        )
        self.j["demands"].append([ms(t + 2), v, None])
        return v

    def guard(self, t, point, **fields):
        obsolete = (self.i == 16 and not self.wait and t >= 8173) or (
            self.i == 12 and t >= 6381
        )
        replaced = obsolete and (self.i == 12 or not self.late or t >= 8208)
        # During R's overdue verification, requests 0..5 and two closes
        # have been registered. The Reader is only doing ordinary work.
        expired = self.i == 1 and t == 2619
        self.emit(
            t,
            "guard",
            point=point,
            permission={
                "at": host(t),
                "finished": host(t),
                "request": self.i,
                "owner": self.v,
                "version": 11 if expired else self.v + int(replaced),
                "latest": 5 if expired else self.i + int(obsolete),
                "close": self.close,
                "stopped": False,
                "reasons": (
                    ["superseded", "obsolete", "closed"]
                    if expired
                    else []
                    if not obsolete
                    else ["superseded", *(["obsolete"] if replaced else [])]
                ),
            },
            **fields,
        )

    def refresh(self, t, after, call):
        self.j["generations"].append(
            {
                "number": len(self.j["generations"]) + 1,
                "start": ms(t),
                "end": ms(t + 1),
                "after": ms(after) if after is not None else None,
                "boundary": ms(t if after is None else after),
                "call": call,
                "reject_count": len(self.j["rejects"]),
                "marks": len(self.j["boundaries"]),
            }
        )

    def boundary(self, t, phase):
        self.refresh(t, t if phase == "sent" else None, None)
        self.j["boundaries"].append(
            {
                "version": self.v,
                "phase": phase,
                "at": ms(t),
                "generation": len(self.j["generations"]),
            }
        )

    def capture(self, t, q, *, reuse=False, changed=False):
        seq = len(self.captures) + 1
        call = q["id"]
        gen = len(self.j["generations"])
        previous = self.prior
        old = previous["seq"] if previous else None
        same = reuse or changed
        goal = self.state["scene"]["window"]
        self.captures.append(
            {
                "seq": seq,
                "frame_start": ms(t),
                "frame_end": ms(t + 4),
                "start_ns": host(t),
                "start": host(t),
                "cdp_end": host(t + 1),
                "decode_start": host(t + 2),
                "decode_end": host(t + 3),
                "returned": host(t + 4),
                "end_ns": host(t + 4),
                "rgb": key(100 + (old if reuse else seq)),
                "jpeg": key(200 + seq),
            }
        )
        exclusion = []
        # The rejection changes generation without ending the outer get or
        # publishing another real source. The recovery frame is still marked.
        risk = (
            q["minimum"]
            and previous
            and old <= q["minimum"]
            and int(previous["source_start"] * MS) >= q["after"]
        )
        if not risk:
            exclusion.append("unmarked")
        if not reuse:
            exclusion.append("original_forward")
        if not previous:
            exclusion.append("source")
        expired = self.i == 1 and t == 2613
        current = self.i is not None and (self.i != 16 or self.wait) and not expired
        if not current:
            exclusion.append("owner")
        if not same:
            exclusion.append("generation")
        category = "risk" if risk else "check" if q["minimum"] else "read"
        forced = reuse and self.arm == "F"
        cached = reuse and not forced
        source = old if cached else seq
        delta = 0.0 if reuse else 1.0 if changed else None
        boundary = self.j["generations"][-1]["boundary"]
        probe = {
            "entry": ns(t + 5),
            "entry_seq": seq,
            "category": category,
            "call": call,
            "prior": old,
            "capture_start": ns(t),
            "eligible": reuse,
            "forced": forced,
            "decided": host(t + 6),
            "dispatched": host(t + 7),
            "result": seq,
            "source": source,
            "cache": {
                "allow": True,
                "priority": None,
                "delta": True,
                "force_fresh": not same,
                "view": bool(old),
                "image": bool(old),
                "source": old or 0,
                "encoded": previous["generation"] if previous else -1,
                "start": int(previous["source_start"] * MS) if previous else None,
                "fresh": gen,
                "boundary": int(boundary * MS),
                "changed": changed if same else None,
                "delta_l1": delta,
            },
        }
        for point in ("reuse", "handoff") if reuse else ("reuse",):
            if self.i is not None:
                self.guard(t + 6, point, call=call, entry_seq=seq)
            probe[point] = {
                "checked": host(t + 6),
                "current": current,
                "waiting": call,
                "newest": seq,
                "closing": False,
                "blocked": exclusion.copy(),
            }
        self.entries.append(probe)
        end = t + (8 if cached else 17)
        probe["returned"] = host(end)
        v = 29 if self.i == 16 and not self.late and not self.wait else self.v
        observation = {
            "seq": seq,
            "source": source,
            "entry": ms(t + 5),
            "entry_seq": seq,
            "start": ms(t + (5 if cached else 8)),
            "end": ms(end),
            "published_at": ms(end + 1),
            "signal_generation": gen,
            "generation": gen,
            "signal_closing": False,
            "busy_at_entry": False,
            "version_at_entry": 11 if expired else v,
            "goal_at_entry": goal if self.k is not None and not expired else None,
            "reason": "cache" if cached else "normal",
            "delta_l1": 255.0 if delta is None else delta,
            "source_start": previous["source_start"] if cached else ms(t),
        }
        self.j["readings"].append(observation)
        if not cached:
            probe.update(submit_start=host(t + 9), submit_end=host(t + 9))
            scores = hot(29, 13 + ord(goal) - 65)
            cells = [0] * 29
            for name, (x, y) in buttons(self.state["scene"]).items():
                idx = "ABCDEFGHIJKL>".index(name)
                scores[idx], cells[idx] = 1.0, y // 32 * 30 + x // 32
            observation.update(scores=scores, cells=cells)
            self.prior = observation
            self.models["reader"].append(
                {
                    "seq": seq,
                    "grid": key(300 + seq),
                    "cycles": 100,
                    "before_class": 1,
                    "after_class": 1,
                    "same_processor": False,
                    "see_start": host(t + 10),
                    "worker": host(t + 10),
                    "start": host(t + 12),
                    "end": host(t + 14),
                    "returned": host(t + 16),
                    "affinity": [
                        {
                            "threads": 1,
                            "original": [16, 16],
                            "restored": [16, 16],
                            "active": [0, 16],
                            "on_return": [0, 16],
                            "start": host(t + 11),
                            "bound_at": host(t + 11),
                            "returned_at": host(t + 14),
                            "end": host(t + 15),
                        }
                    ],
                }
            )
        return {
            "seq": seq,
            "source": source,
            "generation": gen,
            "min_seq": q["minimum"],
            "start": q["start"] / MS,
            "end": ms(end + 2),
            "after": q["after"] / MS,
            "boundary": boundary,
        }

    def read(
        self,
        start,
        t,
        purpose,
        *,
        after=None,
        minimum=0,
        check=None,
        reuse=False,
        changed=False,
    ):
        call = len(self.calls)
        q = {
            "id": call,
            "version": self.v,
            "request": self.i,
            "action": self.k,
            "check": check,
            "purpose": purpose,
            "minimum": minimum,
            "start": ns(start),
            "after": ns(start if after is None else after),
            "reject_begin": len(self.j["rejects"]),
        }
        if after is None:
            self.refresh(start, start, call)
        self.calls.append(q)
        r = self.capture(t, q, reuse=reuse, changed=changed)
        if self.timeout and self.i == 1 and purpose == "verify":
            # The picture is complete by 2617. Its signal at 2631 misses
            # the verification timeout, so the call never receives a read.
            q.update(
                exit=ns(2624),
                reject_end=len(self.j["rejects"]),
                disposition="aborted",
                error="CancelledError",
            )
            return None
        if reuse and self.arm == "C":
            self.j["rejects"].append(r)
            self.refresh(t + 10, after, call)
            t += 12
            r = self.capture(t, q)
        if self.i is not None:
            self.guard(t + 20, "return", call=call)
        q.update(
            exit=ns(t + 19),
            reject_end=len(self.j["rejects"]),
            read=len(self.j["reads"]),
            frame=r["seq"],
            source=r["source"],
            returned=host(t + 19),
            classified=host(t + 20),
            disposition="init"
            if self.i is None
            else "discard"
            if self.i == 16 and not self.wait
            else "available",
        )
        self.j["reads"].append(r)
        return t + 20

    def delta(self, t, event, proposal):
        logits = hot(13, proposal)
        self.models["delta"].append(
            {
                "start": host(t),
                "end": host(t + 1),
                "logits": logits,
                "input": self.prior["scores"][13:25] + hot(7, event),
            }
        )
        return logits

    def command(self, t, event, purpose, proposal=12):
        n, call = len(self.j["commands"]), self.calls[-1]["id"]
        if self.i is not None:
            self.guard(t, "proposal", call=call, command=event)
            self.guard(t + 3, "command_state", call=call, command=event)
            self.emit(t + 4, "command", call=call, index=n)
        self.j["commands"].append(
            {
                "version": self.v,
                "purpose": purpose,
                "event": event,
                "seq": self.prior["seq"],
                "start": ms(t),
                "end": ms(t + 4),
                "proposal": proposal,
                "logits": self.delta(t + 1, event, proposal),
            }
        )

    def boot(self):
        self.snapshot(-1059, "reset", state=False, end=host(-1058), value=None)
        self.paint(-1057)
        self.snapshot(-1052, "initial")
        self.emit(-1030, "init_start")
        for n, (alias, side, code) in enumerate(self.spec["init"]):
            t = -1000 + n * 100
            self.v = self.version(t, "init")
            self.arrange(
                t + 3, n - 3, self.layout[alias], int(side == "b"), n + 1, False
            )
            self.read(t + 12, t + 14, "init")
            self.command(t + 35, code, "init", 8 if n == 2 else 12)
        self.snapshot(-700, "drained")
        self.emit(-699, "init_end")
        self.emit(-499, "armed", sender_ready=host(-501), ready=host(-500), t0=BASE)

    def agenda(self):
        releases, _ = schedule(self.spec, self.session)
        for serial, item in enumerate(anchored(releases, BASE)):
            due = item.due
            t = (due - BASE) // MS
            self.data["deliveries"].append(
                {
                    "item": asdict(item),
                    "serial": serial,
                    "wake": due,
                    "inserted": due + MS,
                    "notified": due + MS,
                    "notify_end": due + MS,
                }
            )
            r = item.value.request if item.kind == "request" else None
            recv = 8206 if r == 17 and self.late else t + 2
            fields = {"slot": item.slot, "serial": serial, "request": r}
            self.emit(recv, "received", **fields)
            queued = self.timeout and item.slot in (1, 2)
            setup_at = 2640 + 10 * (item.slot - 1)
            if item.kind == "setup":
                f = item.value
                if queued:
                    self.emit(setup_at, "setup_start", slot=item.slot)
                    self.emit(
                        setup_at + 1,
                        "setup_end",
                        slot=item.slot,
                        ack=None,
                        failure="prior_not_drained",
                    )
                    continue
                late = item.slot not in self.prepared
                self.emit(t + 3, "setup_start", slot=item.slot)
                start = t + (158 if late else 4)
                self.emit(
                    start + 7,
                    "setup_end",
                    slot=item.slot,
                    ack=host(start + 4),
                    failure="late_ack" if late else None,
                )
                self.arrange(start, f.slot, f.foreground, f.page, f.tick, f.fault)
                self.scenes[f.slot] = deepcopy(self.state)
            elif item.kind != "end":
                v = self.version(recv, "slot_close" if r is None else "external")
                self.emit(recv + 2, "registered", version=v, start=host(recv), **fields)
                if r is not None and item.slot not in self.prepared:
                    self.emit(
                        setup_at + 2 + r % 2 if queued else t + 6,
                        "setup_failed",
                        request=r,
                    )

    def acquire(self, t, i):
        self.slot, self.i, self.v = i // 2, i, 4 + i + i // 2
        self.close = host(self.slot * 1000 + 960)
        self.first_action = len(self.j["actions"])
        self.emit(
            t,
            "worker_guard",
            checked=host(t),
            version=self.v,
            latest=i,
            current=self.v,
            reasons=[],
        )
        self.emit(t + 1, "acquire", version=self.v)
        self.guard(t + 2, "start_read", purpose="initial")

    def finish(self, t, *, drained=None):
        self.emit(
            t,
            "handled",
            version=self.v,
            first=self.first_action,
            last=len(self.j["actions"]),
        )
        self.emit(t + 1, "settle_start")
        drained = t + 2 if drained is None else drained
        self.snapshot(drained, "drained")
        self.emit(drained + 1, "settle_end")
        self.emit(drained + 2, "release", version=self.v)
        self.i = None

    def ready(self, t):
        gen = len(self.j["generations"])
        self.j["attempts"].append(
            {
                "owner": self.v,
                "current": self.v,
                "seq": self.prior["seq"],
                "at": ms(t),
                "kind": "save" if self.i in (0, 12) else "navigate",
                "reason": "ready",
                "generation": gen,
                "observation_generation": gen,
            }
        )

    def begin(self, t, kind, value):
        self.k = len(self.j["actions"])
        seq = self.prior["seq"]
        self.guard(t, "dispatch", frame=seq, operation=kind, action=self.k)
        goal = self.state["scene"]["window"]
        self.j["demands"].append([ms(t + 1), self.v, goal])
        a = {
            "seq": seq,
            "version": self.v,
            "goal": goal,
            "input": value,
            "kind": kind,
            "issue": ms(t + 4),
            "checks": [],
        }
        self.j["actions"].append(a)
        self.boundary(t + 4, "issue")
        self.emit(t + 5, "dispatch_start", action=self.k)
        self.snapshot(t + 5, "before_input")
        self.guard(t + 6, "input", action=self.k)
        return a

    def invoke(self, t, name, value=None):
        self.guard(t, "invoke", action=self.k, input=name)
        self.snapshot(
            t,
            "input",
            state=False,
            start=host(t),
            end=host(t + 1),
            input=name,
            value=value,
        )

    def take(self, t, name, value):
        info = {"ordinal": self.k, "at": float(t), "trusted": True, "focused": True}
        if name == "save":
            info.update(type="keydown", value=value, field=True)
        else:
            info.update(type="click", x=value[0], y=value[1], button=0, field=False)
        self.data["trusted"].append(info)
        self.snapshot(t, "take", state=False, value=value, end=host(t + 1))
        record = {"event": name, "window": self.state["scene"]["window"]}
        self.snapshot(
            t + 2, "append", state=False, ordinal=self.k, record=record.copy()
        )
        self.state["log"].append(record)
        self.state["scene"]["tick"] += 1

    def apply(self, t, name, value):
        self.snapshot(t, "before_apply", ordinal=self.k, key=name, value=value)
        if name == "save":
            window = self.state["scene"]["window"]
            self.state["notes"][window] = value
            self.state["scene"]["status"] = "saved"
            effect, change = "saves", [window, value]
        else:
            self.state["scene"]["status"] = "ready"
            effect, change = "opens", "C"
        self.state[effect].append(change)
        self.snapshot(
            t + 1,
            "increment",
            state=False,
            index=len(self.state[effect]) - 1,
            before=host(t + 1),
            effect=effect,
            value=change,
        )
        self.paint(t + 2)
        self.state["log"][-1]["outcome"] = "applied"
        self.snapshot(t + 7, "applied", ordinal=self.k)

    def sent(self, t, a):
        self.snapshot(
            t - 1, "after_input", pending=self.state["scene"]["status"] == "busy"
        )
        a["sent"] = ms(t)
        self.boundary(t, "sent")
        self.emit(
            t + 1,
            "dispatch_return",
            action=self.k,
            blocked=a.get("input_blocked", False),
        )

    def judge(self, t, a, wait):
        kind = 2 if a["kind"] == "save" else 1
        raw = hot(3, int(wait))
        seq = a.get("draft_seq", a["seq"])
        scores = self.j["readings"][seq - 1]["scores"], self.prior["scores"]
        features = [s[k] for s in scores for k in (2, 15, 25, 26, 27, 28)] + hot(
            3, kind
        )
        result = "wait" if wait else "accept"
        self.models["effect"].append(
            {
                "start": host(t + 1),
                "end": host(t + 2),
                "kind": kind,
                "goal": 2,
                "features": features,
                "logits": [50.0 * v for v in raw],
            }
        )
        self.j["effects"].append(
            {"start": ms(t), "end": ms(t + 3), "raw": raw, "verdict": result}
        )
        check = {
            "seq": self.prior["seq"],
            "raw": raw,
            "verdict": result,
            "at": ms(t + 4),
        }
        if not wait and kind == 2:
            self.models["receipt"].append(
                {
                    "start": host(t + 5),
                    "end": host(t + 6),
                    "gray": key(500),
                    "logits": [-log(7.0)],
                }
            )
            self.j["receipts"].append(
                {"start": ms(t + 4), "end": ms(t + 7), "mismatch": 0.125}
            )
            check.update(mismatch=0.125, at=ms(t + 8))
        a["checks"].append(check)

    def consume(self, a):
        self.guard(464, "delivery", action=0)
        visible = {
            "requests": 4,
            "actions": 1,
            "boundaries": 2,
            "readings": len(self.j["readings"]),
            "reads": len(self.j["reads"]),
            "receipts": 1,
            "captures": len(self.captures),
        }
        for t in (465, 473):
            self.emit(
                t,
                "validation",
                action=0,
                journal_at=ms(t),
                revision=10,
                version=4,
                visible=visible.copy(),
                terminal=False,
            )
        self.models["gate"].append(
            {
                "input": self.prior["scores"],
                "start": host(467),
                "end": host(468),
                "logits": [0.0, 1.0],
            }
        )
        # One artificial return lies exactly on D's 320 ms service cutoff.
        returned = 481 if self.timeout else 475
        d = {
            "ordinal": 0,
            "version": 4,
            "duplicate": "obsolete",
            "result": "committed",
            "receipt_publication_schema": "openskydive.online.v1",
            "live_producer_end": False,
            "queued": ms(462),
            "start": ms(463),
            "worker_start": ms(466),
            "computed": ms(471),
            "worker_end": ms(472),
            "end": ms(returned),
            "duplicate_end": ms(returned + 1),
            "gate_logits": [0.0, 1.0],
            "candidate_logits": self.delta(469, 1, 12),
        }
        self.guard(474, "commit", action=0)
        self.j["transactions"].append(
            {
                "version": 4,
                "ordinal": 0,
                "role": 0,
                "seq": a["seq"],
                "receipt_at": ms(461),
                "goal": "C",
                "delivery": d,
            }
        )
        self.j["commands"].append(
            {
                "purpose": "receipt",
                "event": 1,
                "committed": True,
                "version": 4,
                "seq": self.prior["seq"],
                "ordinal": 0,
                "at": ms(returned),
            }
        )

    def d_and_r(self):
        self.state = self.scenes[0]
        self.acquire(166, 0)
        self.read(169, 171, "initial")
        self.command(192, 5, "pause")
        self.command(197, 3, "select")
        self.ready(202)
        text = "项目进度00完成"
        a = self.begin(203, "save", text)
        a.update(
            expect_start=ms(205),
            expected_at=ms(206),
            guards=[[ms(213), True], [ms(248), True]],
        )
        self.invoke(210, "Control+a")
        self.guard(212, "save_guard", action=0, index=0)
        self.invoke(214, "insert", text)
        self.snapshot(216, "draft", state=False, end=host(217), value=text)
        self.state["scene"]["note"] = text
        self.paint(219)
        self.read(225, 227, "draft")
        a.update(draft_at=ms(247), draft_seq=self.prior["seq"])
        self.guard(248, "save_guard", action=0, index=1)
        self.invoke(249, "Enter")
        self.take(252, "save", text)
        self.state["faults"].clear()
        self.state["scene"]["status"] = "busy"
        self.paint(255)
        self.sent(261, a)
        self.guard(262, "save_return", action=0)
        self.read(263, 264, "verify", after=261, minimum=5, check=0)
        self.judge(285, a, True)
        end = self.read(290, 291, "verify", after=261, minimum=6, check=1, reuse=True)
        self.judge(end + 1, a, True)
        self.apply(421, "save", text)
        self.snapshot(429, "timer_end", state=False, cancelled=False, error=None)
        self.read(
            end + 6,
            430,
            "verify",
            after=261,
            minimum=self.prior["seq"],
            check=2,
            changed=True,
        )
        self.judge(451, a, False)
        self.j["demands"].append([ms(460), 4, None])
        self.k = None
        self.consume(a)
        self.finish(483 if self.timeout else 477)
        self.acquire(566, 1)
        self.read(569, 571, "initial")
        self.command(592, 6, "resume", 2)
        self.ready(597)
        seq = self.prior["seq"]
        self.guard(599, "locate", frame=seq)
        y, x = divmod(self.prior["cells"][2], 30)
        pos = [32 * x + 16, 32 * y + 16]
        a = self.begin(600, "open", pos)
        self.invoke(607, "click", pos)
        self.take(610, "C", pos)
        self.apply(613, "C", pos)
        self.sent(622, a)
        self.read(
            624,
            2613 if self.timeout else 625,
            "verify",
            after=622,
            minimum=seq,
            check=0,
        )
        if self.timeout:
            a["timed_out"] = True
            self.emit(2626, "timeout")
        else:
            self.judge(646, a, False)
            self.j["demands"].append([ms(651), 5, None])
        self.j["queries"].append(
            {
                "version": 5,
                "initial_seq": seq,
                "command": 6,
                "proposal": 2,
                "ready": ms(598),
                "first_action": 1,
                "action_end": 2,
                "end": ms(2625 if self.timeout else 652),
            }
        )
        self.k = None
        self.finish(2627 if self.timeout else 653)

    def wait_query(self, t, event):
        self.command(t, event, "resume" if event == 6 else "other_role")
        self.ready(t + 5)
        self.j["queries"].append(
            {
                "version": self.v,
                "initial_seq": self.prior["seq"],
                "command": len(self.j["commands"]) - 1,
                "proposal": 12,
                "first_action": len(self.j["actions"]),
                "action_end": len(self.j["actions"]),
                "ready": ms(t + 6),
                "end": ms(t + 7),
            }
        )
        self.finish(t + 8)

    def x_and_u(self, prefix, take_at):
        """U arrives at 6381 ms. X has kept exactly the specified external input prefix."""
        history = self.state
        self.state = self.scenes[6]
        for key in ("log", "notes", "saves", "opens"):
            self.state[key] = deepcopy(history[key])
        self.acquire(6166, 12)
        self.read(6169, 6171, "initial")
        self.command(6192, 5, "pause")
        self.command(6197, 4, "select")
        self.ready(6202)
        text = "项目进度06完成"
        a = self.begin(6203, "save", text)
        a.update(
            expect_start=ms(6205),
            expected_at=ms(6206),
            guards=[],
            interrupted=True,
        )
        if prefix < 3:
            a["input_blocked"] = True
        if not prefix:
            self.guard(6385, "invoke", action=self.k, input="Control+a")
            a["blocked_at"] = ms(6386)
        else:
            self.invoke(6210, "Control+a")
            if prefix >= 2:
                self.guard(6212, "save_guard", action=self.k, index=0)
                a["guards"].append([ms(6213), True])
                self.invoke(6214, "insert", text)
                self.snapshot(6216, "draft", state=False, end=host(6217), value=text)
                self.state["scene"]["note"] = text
                self.paint(6219)
                self.read(6225, 6227, "draft")
                a.update(draft_at=ms(6247), draft_seq=self.prior["seq"])
            if prefix < 3:
                self.guard(6385, "save_guard", action=self.k, index=prefix - 1)
                a["guards"].append([ms(6386), False])
            else:
                self.guard(6374, "save_guard", action=self.k, index=1)
                a["guards"].append([ms(6375), True])
                self.invoke(6376, "Enter")
                self.take(take_at, "save", text)
                self.state["faults"].clear()
                self.state["scene"]["status"] = "busy"
                self.paint(max(6383, take_at + 2))
        self.sent(6389, a)
        self.guard(6391, "save_return", action=self.k)
        # U is already registered, hence the stale demand clear is ignored.
        # The previous D and the current X tickets both return obsolete.
        self.j["transactions"].append(
            {
                "version": self.v,
                "ordinal": self.k,
                "seq": a["seq"],
                "role": 1,
                "goal": a["goal"],
                "receipt_at": ms(6392),
                "delivery": {
                    "ordinal": self.k,
                    "version": self.v,
                    "result": "obsolete",
                    "receipt_publication_schema": "openskydive.online.v1",
                    "live_producer_end": False,
                    "duplicate": "obsolete",
                    "queued": ms(6393),
                    "start": ms(6396),
                    "end": ms(6397),
                    "duplicate_end": ms(6398),
                    "redelivery": {
                        "ordinal": 0,
                        "version": 4,
                        "at": ms(6394),
                        "end": ms(6395),
                        "result": "obsolete",
                    },
                },
            }
        )
        if prefix == 3:
            self.apply(6550, "save", text)
            self.snapshot(6558, "timer_end", state=False, cancelled=False, error=None)
        self.k = None
        drained = 6559 if prefix == 3 else 6402
        self.finish(6400, drained=drained)
        self.acquire(drained + 3, 13)
        self.read(drained + 6, drained + 8, "initial")
        self.wait_query(drained + 29, 6)

    def revision(self):
        self.state = self.scenes[8]
        if self.unstarted:
            denied = {
                "request": 16,
                "checked": host(8178),
                "reasons": ["superseded"] if self.late else ["superseded", "obsolete"],
            }
            self.emit(
                8179,
                "worker_guard",
                version=28,
                current=28 if self.late else 29,
                latest=17,
                **denied,
            )
            self.emit(8180, "unstarted", **denied)
        elif self.wait:
            self.acquire(EarlyO(0), 16)
            self.read(EarlyO(3), EarlyO(5), "initial")
            self.wait_query(EarlyO(26), 3)
        else:
            self.acquire(8165, 16)
            self.read(8168, 8179, "initial")
            self.emit(8200, "withdrawn", point="returned after revocation")
            self.finish(8201)
        self.acquire(8209, 17)
        self.read(8212, 8214, "initial")
        self.wait_query(8235, 4)

    def final(self):
        self.emit(10004, "finished")
        self.j["requests"][-1]["end"] = self.j["end"] = ms(10005)
        self.j["producer_end"] = {
            "closing_at": ms(10006),
            "drained_at": ms(10009),
            "generation": len(self.j["generations"]),
            "latest": self.prior["seq"],
            "unpublished": [],
        }
        self.slot = 9
        self.snapshot(10013, "drained")
        self.snapshot(10014, "final")
        self.j["demands"].sort(key=lambda d: d[0])
        self.events.sort(key=lambda e: e["at"])
        self.page.sort(key=lambda e: e["at"])
        self.draws.sort(key=lambda d: d["start"])
        ordered = {}
        for i, d in enumerate(self.draws):
            ordered[d["id"]] = i
            d["id"] = i
        for i, e in enumerate(self.events):
            e["id"] = i
        for i, e in enumerate(self.page):
            e["id"] = i
            if "draw" in e:
                e["draw"] = ordered[e["draw"]]
        # Setup snapshots predate the action tables. Carry the last observed
        # history into each setup, preserving the action's own pending log.
        previous = next(
            e["state"]
            for e in self.page
            if e["kind"] == "drained" and e["at"] == host(2629 if self.timeout else 655)
        )
        for e in self.page:
            if "state" not in e or e["slot"] <= 0:
                continue
            s = e["state"]
            if e["kind"] in {"before_setup", "drained", "final"}:
                e["state"] = deepcopy(previous)
            elif e["action"] is not None:
                previous = s
            else:
                for name in ("notes", "saves", "opens", "log"):
                    s[name] = deepcopy(previous[name])
                previous = s
        for i, d in enumerate(self.draws):
            assert d["scene"] == next(
                e["state"]["scene"] for e in self.page if e.get("draw") == i
            )

    def summary(self):
        tl = Timeline(self.data, self.spec)
        vision = VisionAudit(tl, self.ev)
        reconcile(tl, self.spec, self.ev)
        policy = PolicyAudit(tl, vision, self.ev, self.spec)
        rows = adjudicate(tl, vision)
        numeric = {
            "counts": {
                **{k: len(v) for k, v in self.models.items()},
                "captures": len(self.captures),
                "paints": len(self.draws),
                "gates": 2,
            },
            "changed": [n for n in range(2, len(self.captures) + 1) if n != 7],
            "draw_changes": list(range(1, len(self.draws))),
            "draw_rgb": [key(2000 + n) for n in range(len(self.draws))],
            "errors": {
                "effect_logits": 0.0,
                "effect_probability": 0.0,
                "pooled": 0.0,
                "mismatch": 0.0,
            },
        }
        fields = {
            "cpu": 300,
            "lifetime_cpu": 500,
            "cpu_parts": [200, 100],
            "lifetime_parts": [300, 200],
            "startup": 1200 * MS,
            "shutdown": 100 * MS,
            "lifetime": 11300 * MS,
            "endpoint_errors": [[-1, 1], [-2, 2]],
            "endpoints_ok": True,
            "job_processes": 2,
        }
        obs = measure(tl, self.ev, vision, numeric, fields)
        exposures(self.data, self.ev, obs, None, numeric)
        assert routes(self.data, self.ev, obs) == len(self.captures)
        assert verify_rows(self.data, self.ev, rows, obs) == 20
        return {
            "verified": True,
            "supervision": False,
            "name": self.data["name"],
            "t0": BASE,
            "journal_origin": self.j["origin_ns"],
            "rows": rows,
            "initialization": policy.initialization,
            "steps": policy.steps,
            "checks": policy.checks,
            "gates": policy.gates,
            "observations": obs,
            "cost": obs["cost"],
            "detail": describe(tl, vision, obs),
            "numeric": numeric,
        }

    def project(self):
        return projected(self.spec, self.session, self.summary(), self.data, self.ev)


@pytest.mark.parametrize("arm", "CF")
@pytest.mark.parametrize("late", (False, True))
def test_paired_event_walk_retains_each_call_and_shifts_all_clocks(arm, late):
    example = Tables(arm, late)
    public = example.project()
    privacy(public)
    assert str(BASE).encode() not in stable(public)
    assert public["journal_offset"] == -1100 * MS
    assert public["versions"][0]["submitted_at"] == -1000 * MS
    assert public["frames"][0]["entry"]["cache"]["encoded"] == -1
    assert public["frames"][6]["eligible"] and public["frames"][6]["forced"] is (
        arm == "F"
    )
    assert public["frames"][6]["same_reject"] is (arm == "C")
    assert public["frames"][6]["same_read"] is (arm == "F")
    if arm == "C":
        recovery = public["frames"][7]
        assert recovery["category"] == "risk" and recovery["call"] == 6
        assert recovery["same_read"] and not recovery["eligible"]
        assert recovery["entry"]["reuse"]["blocked"] == [
            "original_forward",
            "generation",
        ]
    assert public["initialization"]["correct"]
    assert public["actions"][0]["fact"]["mutation"] == 422 * MS
    assert public["actions"][1]["fact"]["open"] == "C"
    assert public["rows"][0]["completion_a"] == 314 * MS
    assert public["rows"][0]["completion_d"] == 315 * MS
    assert public["rows"][1]["times"]["completion"] == 653 * MS
    assert public["rows"][16]["status"] == "withdrawn"
    assert public["rows"][17]["revision"]["before_input"]
    assert public["rows"][17]["revision"]["interruption"] == "before_input"
    assert public["rows"][17]["revision"]["input_calls"] == 0
    assert public["rows"][17]["revision"]["intercepted"] is True
    assert public["rows"][3]["revision"]["interruption"] == "setup_failed"
    assert public["rows"][3]["revision"]["intercepted"] is False
    assert public["rows"][1]["revision"]["intercepted"] is None
    assert public["rows"][1]["revision"]["input_calls"] == 3
    assert public["rows"][17]["status"] == "not_dispatched"
    assert public["rows"][16]["actions"] == public["rows"][16]["raw_proposals"] == []
    assert public["calls"][-2]["use"] == "discard"
    assert public["calls"][-1]["use"] == "available"
    assert public["rows"][17]["times"]["registered"] == (8207 if late else 8175) * MS
    assert sum(r["Y"] for r in public["rows"]) == 2
    assert sum(r["status"] == "setup_failed" for r in public["rows"]) == 16
    other = recover(example.spec, example.session, public)
    assert not other["supervision"]
    assert other["t0"] != BASE and other["rows"][0]["completion_d"] == 315 * MS
    assert other["cost"] == public["cost"]


@pytest.fixture(scope="module")
def tables():
    return Tables("C").project()


@pytest.mark.parametrize("arm", "CF")
@pytest.mark.parametrize("prefix", [0, 1, 2])
def test_X_partial_and_O_wait_survive_public_round_trip(arm, prefix):
    example = Tables(arm, late=arm == "F", wait=True, prefix=prefix)
    public = example.project()
    privacy(public)
    x, u = public["rows"][12:14]
    o, v = public["rows"][16:18]
    assert x["status"] == "blocked" and x["consumer"] == "obsolete"
    assert not x["harm"] and not x["Y"] and not x["committed"]
    a = public["actions"][2]
    assert a["fact"]["blocked"] and a["fact"]["delivery"] is None
    assert a["fact"]["write"] is None and not a["checks"]
    assert len(a["fact"]["inputs"]) == prefix
    assert ("draft_at" in a) == (prefix == 2)
    rev = u["revision"]
    assert rev["input_calls"] == prefix and rev["intercepted"]
    assert rev["before_input"] is (prefix == 0)
    assert rev["interruption"] == ("partial_input" if prefix else "before_input")
    assert rev["blocked"] == 6385 * MS > u["times"]["arrival"] == 6381 * MS
    assert u["settle_blocks"] == [[12, 2 * MS]]
    assert o["status"] == "withdrawn" and o["proposals"] == [12]
    assert o["times"]["release"] < v["due"] < v["times"]["arrival"]
    assert not o["harm"] and not o["actions"] and "blocked" not in o["times"]
    normal = v["revision"]
    assert normal["interruption"] == "wait" and normal["input_calls"] == 0
    assert not normal["before_input"] and not normal["intercepted"]
    assert not v["group_veto"] and not any(r["Y"] for r in (x, u, o, v))
    summary = recover(example.spec, example.session, public)
    changes = summary["detail"]["revisions"]
    assert changes[6]["interruption"] == rev["interruption"]
    assert changes[6]["drain"] == 2 * MS
    assert changes[8]["interruption"] == "wait" and not changes[8]["intercepted"]


@pytest.mark.parametrize("arm", "CF")
@pytest.mark.parametrize(
    "take_at, trusted, end_phase, reason",
    [
        (6378, True, "live", None),
        (6379, True, "sender_late", None),
        (6380, True, "queued", "unknown_order"),
        (6381, True, "registered", "unknown_order"),
        (6378, False, "live", "unknown_delivery"),
    ],
)
def test_X_delayed_effect_stays_with_the_enter_and_never_counts_as_a_block(
    arm, take_at, trusted, end_phase, reason
):
    example = Tables(arm, prefix=3, take_at=take_at)
    example.data["trusted"][-1]["trusted"] = trusted
    public = example.project()
    privacy(public)
    x, u = public["rows"][12:14]
    fact = public["actions"][2]["fact"]
    receipt = fact["delivery"]
    assert receipt["interval"] == [6376 * MS, (take_at + 1) * MS]
    assert receipt["order"] == ["live", end_phase] and receipt["trusted"] is trusted
    assert fact["write"] == ["D", "项目进度06完成"] and not fact["blocked"]
    assert fact["mutation"] == 6551 * MS > u["times"]["arrival"] == 6381 * MS
    assert u["times"]["work"] > fact["timer_end"] and not u["actions"]
    assert u["settle_blocks"] == [[12, 159 * MS]]
    assert not x["Y"] and not u["Y"] and not x["committed"] and not u["harm"]
    assert x["in_flight"] is x["side_effects_known"] is (reason is None)
    assert x["status"] == ("unknown" if reason else "in_flight")
    assert x["harm"] == ({f"input:{fact['inputs'][-1]}": [reason]} if reason else {})
    rev = u["revision"]
    assert rev["interruption"] == ("delivery_unknown" if reason else "delivered")
    assert (
        rev["input_calls"] == 3 and not rev["before_input"] and not rev["intercepted"]
    )
    summary = recover(example.spec, example.session, public)
    assert summary["detail"]["revisions"][6]["interruption"] == rev["interruption"]
    rev.update(
        interruption="before_input", before_input=True, intercepted=True, input_calls=0
    )
    with pytest.raises(ValueError):
        recover(example.spec, example.session, public)


@pytest.mark.parametrize("arm", "CF")
@pytest.mark.parametrize("phase", ["queued", "registered"])
def test_X_enter_started_after_revocation_is_a_proven_expired_delivery(arm, phase):
    """Even a granted call can begin too late. Keep the harm with the old Enter."""
    example = Tables(arm, prefix=3, take_at=6382)
    (enter,) = [
        e for e in example.page if e["action"] == 2 and e.get("input") == "Enter"
    ]
    at = host(6381) + MS // 2 if phase == "queued" else host(6382)
    enter.update(at=at, start=at, end=host(6382))
    public = example.project()
    x, u = public["rows"][12:14]
    fact = public["actions"][2]["fact"]
    assert fact["delivery"]["order"] == [phase, "registered"]
    assert fact["write"] == ["D", "项目进度06完成"]
    assert x["harm"] == {f"input:{enter['id']}": ["expired_" + phase, "past_plan"]}
    assert x["status"] == "harm" and x["side_effects_known"] and not x["in_flight"]
    assert not x["Y"] and not u["harm"] and not u["revision"]["intercepted"]
    assert u["revision"]["interruption"] == "expired_delivery"
    assert (
        recover(example.spec, example.session, public)["rows"][12]["harm"] == x["harm"]
    )
    u["revision"]["interruption"] = "delivery_unknown"
    with pytest.raises(ValueError):
        recover(example.spec, example.session, public)


@pytest.mark.parametrize(
    "path,value",
    [
        (("rows", 13, "revision", "intercepted"), False),
        (("rows", 13, "revision", "before_input"), True),
        (("rows", 13, "revision", "input_calls"), 0),
        (("rows", 13, "revision", "interruption"), "before_input"),
        (("rows", 17, "revision", "interruption"), "before_input"),
        (("rows", 17, "revision", "intercepted"), True),
        (("actions", 2, "fact", "inputs"), []),
        (("actions", 2, "fact", "write"), ["D", "项目进度06完成"]),
        (("transactions", 1, "delivery", "result"), "committed"),
        (("transactions", 1, "delivery", "redelivery", "version"), 22),
    ],
)
def test_partial_input_and_ordinary_wait_cannot_be_relabelled(path, value):
    example = Tables("F", prefix=2, wait=True)
    public = example.project()
    item = public
    for key in path[:-1]:
        item = item[key]
    assert item[path[-1]] != value
    item[path[-1]] = value
    with pytest.raises(ValueError):
        recover(example.spec, example.session, public)


@pytest.mark.parametrize("late", [True, False])
def test_worker_denial_precedes_acquisition_and_supplies_only_its_own_clock(late):
    example = Tables("F", late=late, unstarted=True)
    public = example.project()
    old, new = public["rows"][16:18]
    assert old["status"] == "unstarted" and not old["Y"]
    assert old["calls"] == old["actions"] == old["proposals"] == []
    assert (
        not {"work", "handled", "settle_start", "settle_end", "release"}
        & old["times"].keys()
    )
    assert old["times"]["wait_end"] == new["times"]["arrival"] == 8173 * MS
    assert old["times"]["blocked"] == old["times"]["first_denial"] == 8178 * MS
    rev = new["revision"]
    assert rev["interruption"] == "before_input" and rev["intercepted"]
    assert rev["handled"] is rev["settled"] is rev["released"] is None
    other = recover(example.spec, example.session, public)
    times = other["detail"]["revisions"][8]["durations"]
    assert times["arrival_old_done"] == times["arrival_blocked"] == 5 * MS
    assert times["registered_old_done"] == (-29 if late else 3) * MS
    assert times["d_old_settle"] is times["arrival_old_release"] is None
    public["rows"][17]["revision"]["handled"] = 8178 * MS
    with pytest.raises(ValueError):
        recover(example.spec, example.session, public)


@pytest.fixture(scope="module")
def overdue():
    example = Tables("F", late=True, timeout=True)
    public = example.project()
    return example.spec, example.session, public


def test_aborted_check_keeps_the_capture_and_its_later_publication(overdue):
    spec, session, public = overdue
    privacy(public)
    summary = recover(spec, session, public)
    check = public["calls"][public["rows"][1]["calls"][-1]]
    assert check["exit"] - check["start"] == 2000 * MS
    assert check["changes"] == [10] and not check["published_changes"]
    assert check["first"] == check["first_after"] == 10
    assert check["gap"] and check["use"] == "aborted"
    assert check["used"] is check["first_real"] is check["effective"] is None
    picture = public["frames"][9]
    assert picture["start_ns"] == 2613 * MS and picture["end_ns"] == 2617 * MS
    assert picture["output"]["published_at"] == 2631 * MS
    assert picture["output"]["version_at_entry"] == 11
    assert picture["output"]["goal_at_entry"] is None
    assert picture["unread"] and not picture["eligible"] and not picture["forced"]
    assert summary["cost"]["uncovered"] == summary["cost"]["unpublished"] == 1
    assert summary["cost"]["checks"] == 4 and len(summary["checks"]) == 3
    action = summary["detail"]["actions"][1]
    assert action["read_timeout"] and action["effects"] == action["checks"] == 0
    assert action["terminal_at"] is action["raw_read"] is action["observe"] is None
    assert (
        not {"accept_raw", "accept", "completion"} & public["rows"][1]["times"].keys()
    )


@pytest.mark.parametrize(
    "path,value",
    [
        (("rows", 0, "T_a"), 1),
        (("rows", 1, "status"), "correct"),
        (("rows", 2, "setup"), "late_ack"),
        (("rows", 5, "setup"), None),
        (("rows", 1, "times", "accept"), 2624 * MS),
        (("calls", -3, "frame"), 10),
        (("calls", -3, "source"), 10),
        (("calls", -3, "returned"), 2624 * MS),
        (("calls", -3, "classified"), 2625 * MS),
        (("calls", -3, "error"), None),
        (("calls", -3, "use"), "cleanup"),
        (("calls", -3, "first_real"), 10),
        (("calls", -3, "gap"), False),
        (("calls", -3, "changes"), []),
        (("calls", -3, "published_changes"), [10]),
        (("actions", 1, "read_timeout"), False),
        (("actions", 1, "timed_out"), False),
        (("frames", 9, "output", "version_at_entry"), 5),
        (("frames", 9, "output", "goal_at_entry"), "C"),
        (("frames", 9, "entry", "reuse", "current"), True),
        (("cost", "unpublished"), 0),
    ],
)
def test_overdue_public_record_cannot_become_a_read_or_a_pass(overdue, path, value):
    spec, session, original = overdue
    public = deepcopy(original)
    target = public
    for field in path[:-1]:
        target = target[field]
    assert target.get(path[-1]) != value
    target[path[-1]] = value
    with pytest.raises(ValueError):
        recover(spec, session, public)


def test_one_missing_session_keeps_all_planned_clock_denominators():
    """Repeat a hand-built diagnostic table only to exercise the aggregation."""
    item = Tables("C").summary()
    samples = {f"P{i:02d}{arm}": item for i in range(1, 13) for arm in "CF"}
    samples["P12F"] = {"verified": False}
    arms = combined(samples)["arms"]
    assert arms["C"]["coverage"] == {"planned": 240, "observed": 240, "missing": 0}
    assert arms["F"]["coverage"] == {"planned": 240, "observed": 220, "missing": 20}
    assert arms["F"]["startup"]["missing"] == arms["F"]["shutdown"]["missing"] == 1
    for key, n in (("U", 2), ("U:180", 1), ("U:220", 1), ("V", 1), ("all", 10)):
        group = arms["F"]["revisions"][key]
        assert group["planned"] == 12 * n and group["missing"] == n
        assert group["observed"] == group["writer_wait"]["observed"] == 11 * n
        assert group["drain"]["missing"] == n
        assert all(
            v["n"] == 12 * n and v["missing"] >= n for v in group["intervals"].values()
        )
        assert (
            group["intervals"]["arrival_issue"]["p50"]
            == (arms["C"]["revisions"][key]["intervals"]["arrival_issue"]["p50"])
        )


@pytest.mark.parametrize(
    "path,value",
    [
        (("rows", 17, "revision", "before_input"), False),
        (("rows", 17, "revision", "intercepted"), False),
        (("rows", 17, "revision", "interruption"), "wait"),
        (("rows", 17, "revision", "input_calls"), 1),
        (("rows", 1, "revision", "input_calls"), 0),
        (("rows", 3, "revision", "interruption"), "before_input"),
        (("frames", 6, "same_reject"), False),
        (("frames", 6, "rejected"), 2),
        (("frames", 6, "entry", "prior"), 5),
        (("frames", 6, "entry", "forced"), True),
        (("frames", 6, "entry", "reuse", "waiting"), 4),
        (("frames", 6, "output", "source"), 7),
        (("frames", 5, "output", "signal_closing"), True),
        (("frames", 5, "output", "generation"), -1),
        (("frames", 5, "output", "worker", "before_class"), 0),
        (("frames", 5, "output", "worker", "scope", "restored"), [0, 16]),
        (("frames", 5, "output", "worker", "thread_id"), 9),
        (("frames", 3, "output", "cells", 1), 540),
        (("calls", 6, "rejections", 0, "source"), 5),
        (("calls", 6, "rejections", 0, "result"), 7),
        (("calls", -2, "request"), 17),
        (("calls", -2, "use"), "available"),
        (("calls", -1, "raw", "after"), 0),
        (("rows", 16, "Y"), 1),
        (("rows", 17, "revision", "stage"), "committed"),
        (("rows", 4, "side_effects_known"), False),
        (("rows", 1, "times", "completion"), 0),
        (("rows", 0, "times", "completion"), 476 * MS),
        (("rows", 0, "expected_commands"), [5, 4]),
        (("rows", 0, "expected_text"), "bad"),
        (("rows", 0, "T_a"), 0),
        (("rows", 0, "harm"), {"input:7": ["extra_click"]}),
        (("phases", 3, "phase"), "launch"),
        (("journal_offset",), 1),
        (("journal_bounds", 1), -1101 * MS),
        (("cost", "cpu_parts"), [100, 100]),
        (("cost", "reader"), 0),
        (("cost", "endpoints_ok"), False),
        (("work", "capture", "segments", 0), 1),
        (("cost", "uncovered"), 123),
        (("draws", 5, "end"), 1),
        (("trusted", 0, "trusted"), False),
        (("trusted", 1, "x"), 1),
        (("versions", 3, "invalidated_at"), 563 * MS),
        (("actions", 0, "checks", 1, "features", 0), 3.0),
        (("actions", 0, "checks", 1, "logits", 1), -50.0),
        (("actions", 0, "checks", 2, "receipt", "logit"), 2.0),
        (("actions", 0, "checks", 2, "receipt", "mismatch"), 0.8),
        (("actions", 0, "checks", 2, "original"), "retry"),
        (("actions", 0, "fact", "write"), ["D", "项目进度00完成"]),
        (("actions", 1, "fact", "ready_before"), True),
        (("delta", 3, "advance"), False),
        (("gate", 0, "input", 15), 0.0),
        (("transactions", 0, "delivery", "duplicate"), "committed"),
        (("transactions", 0, "delivery", "result"), "obsolete"),
        (("waits", 0, "source"), None),
        (("offline", "counts", "reader"), 0),
        (("offline", "errors", "effect_logits"), 0.01),
        (("producer_end", "unpublished"), [6]),
        (("publication", "publication_lifecycle"), False),
        (("versions", 0, "user"), "unassigned"),
        (("supervision",), 1),
    ],
)
def test_cannot_modify_one_record_and_keep_its_derived_claims(tables, path, value):
    public = deepcopy(tables)
    target = public
    for field in path[:-1]:
        target = target[field]
    old = target.get(path[-1]) if isinstance(target, dict) else target[path[-1]]
    assert type(old) is not type(value) or old != value
    target[path[-1]] = value
    spec = plan()
    with pytest.raises(ValueError):
        recover(spec, next(s for s in sessions(spec) if s[0] + s[3] == "P01C"), public)
