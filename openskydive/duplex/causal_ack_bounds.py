"""Synthetic-only C1b ACK causal graph evaluator.

No browser/Actor adapter or production integration. The explicit receipt records
are the future adapter's contract; this module cannot certify how a real collector
obtained them. Exact C1 records are a different schema and are not accepted.
"""
from collections import deque
from fractions import Fraction
import math

SCHEMA = "openskydive.causal-ack-graph.synthetic.v1"
PHASES = ("early", "delivery_held", "callback_held", "race", "unanchored")
COMMON = ("before_layout", "initial_layout_ready", "before_click", "after_click")
EXPECTED_PROBES = {
    phase: COMMON + middle + ("after_owned_workers",)
    for phase, middle in (
        ("early", ("render_opportunity_ready",)),
        ("delivery_held", ("render_opportunity_ready",)),
        ("callback_held", ("delayed_opportunity_after_verify",)),
        ("race", ()),
        ("unanchored", ()),
    )
}


class ContractError(ValueError):
    pass


def need(condition, reason):
    if not condition:
        raise ContractError(reason)


def integer(value):
    return type(value) is int and value > 0


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def scoped(value, run):
    return type(value) is str and value.startswith(run + "/") and value != run + "/"


def order_index(rows, run, group, identity):
    """Explicit logger sequence, including actual same-tick order, never ID sort."""
    need(type(rows) is list and rows, "missing " + group + " ledger")
    out = {}
    previous = None
    for seq, row in enumerate(rows, 1):
        need(type(row) is dict and scoped(row["id"], run), group + " identity")
        need(row["id"] not in out, "duplicate " + group + " event")
        need(type(row["seq"]) is int and row["seq"] == seq, group + " sequence")
        need(row["identity"] == identity and type(row["identity"]) is str, group + " scope")
        need(number(row["at"]) and (previous is None or previous <= row["at"]), group + " clock")
        need(type(row["kind"]) is str, group + " kind")
        previous = row["at"]
        out[row["id"]] = row
    return out


def reference(rows, identity, kind, subject=None):
    if type(identity) is not str or identity not in rows:
        raise ContractError("missing " + kind + " event")
    event = rows[identity]
    need(event["kind"] == kind, "wrong " + kind + " event")
    if subject is not None:
        need(event.get("ref") == subject, "wrong " + kind + " subject")
    return event


def same(left, right, reason):
    need(type(left) is type(right) and left == right, reason)


class Graph:
    def __init__(self, host, page):
        self.host = host
        self.page = page
        self.out = {key: {} for key in (*host, *page)}
        self.inc = {key: {} for key in self.out}
        for ledger, label in ((host, "host_logger"), (page, "page_ledger")):
            for a, b in zip(ledger, tuple(ledger)[1:]):
                self.edge(a, b, label)

    def edge(self, a, b, label):
        need(a in self.out and b in self.out and a != b, "unbound causal edge")
        self.out[a].setdefault(b, set()).add(label)
        self.inc[b].setdefault(a, set()).add(label)

    def validate(self):
        """Global DAG, not merely E's neighbors. Host-order edges are included."""
        n = {k: len(v) for k, v in self.inc.items()}
        q = deque(k for k, v in n.items() if not v)
        count = 0
        while q:
            a = q.popleft()
            count += 1
            for b in self.out[a]:
                n[b] -= 1
                if not n[b]:
                    q.append(b)
        need(count == len(n), "causal graph cycle")

    def paths(self, event, reverse=False):
        links = self.inc if reverse else self.out
        q = deque([event])
        paths = {event: ()}
        while q:
            a = q.popleft()
            for b, labels in links[a].items():
                if b not in paths:
                    src, dst = (b, a) if reverse else (a, b)
                    edge = (src, dst, tuple(sorted(labels)))
                    paths[b] = (edge,) + paths[a] if reverse else paths[a] + (edge,)
                    q.append(b)
        return paths

    def bounds(self, event):
        before = self.paths(event, reverse=True)
        after = self.paths(event)
        lower = max((self.host[k]["at"] for k in before if k in self.host), default=None)
        upper = min((self.host[k]["at"] for k in after if k in self.host), default=None)
        need(lower is None or upper is None or lower <= upper, "contradictory causal bounds")
        def anchors(paths, bound):
            return [{"id": k, "path": paths[k]} for k in self.host
                    if k in paths and self.host[k]["at"] == bound]
        return {"lower": lower, "upper": upper,
                "lower_anchors": anchors(before, lower), "upper_anchors": anchors(after, upper)}

    def assignment(self, event, value):
        """Construct and verify a complete feasible host-scale assignment.

        Page stamps are ordered evidence, not mapped by a fitted clock. This
        nondecreasing embedding is a graph witness, not a physical timestamp.
        """
        values = {k: Fraction(v["at"]) for k, v in self.host.items()}
        prior = min((*values.values(), value)) - 1
        for key in self.page:
            b = self.bounds(key)
            low = max(prior, Fraction(b["lower"])) if b["lower"] is not None else prior
            chosen = value if key == event else low
            if chosen < low or b["upper"] is not None and chosen > Fraction(b["upper"]):
                return None
            values[key] = prior = chosen
        if not all(values[a] <= values[b] for a, destinations in self.out.items() for b in destinations):
            return None
        return {key: str(values[key]) for key in self.page}


def relation(bounds, start, end):
    need(number(start) and number(end) and start <= end, "invalid comparison bracket")
    lower, upper = bounds["lower"], bounds["upper"]
    need(lower is None or upper is None or lower <= upper, "contradictory causal bounds")
    if upper is not None and upper < start:
        return "known_before"
    if lower is not None and end < lower:
        return "known_after"
    return "valid_unresolved"


def before_seq(a, b):
    return a["seq"] < b["seq"]


def bind_source(trace, host, page, run):
    """Validate the synthetic source referral; no pixels or guessed IDs are used."""
    action, capture = trace["action"], trace["capture"]
    source, reading, consume = trace["source"], trace["reading"], trace["consume"]
    for row in (action, capture, source, reading, consume):
        need(scoped(row["id"], run), "source/action identity")
        need(row["run"] == run, "source/action run")
    need(len({action["id"], capture["id"], source["id"], consume["id"]}) == 4,
         "duplicated source/action identity")
    need(reading["id"] == source["id"] or reading["id"] not in
         (action["id"], capture["id"], consume["id"]), "duplicated consumed reading identity")
    need(integer(action["version"]) and integer(source["generation"]), "version/generation type")
    for row in (reading, consume):
        same(row["generation"], source["generation"], "source generation mismatch")
    same(consume["version"], action["version"], "request version mismatch")
    need(consume["action"] == action["id"] and consume["capture"] == capture["id"] and
         consume["source"] == source["id"] and consume["reading"] == reading["id"],
         "verification consume source mismatch")
    need(source["capture"] == capture["id"] and source["source"] == source["id"] and
         reading["capture"] == capture["id"] and reading["source"] == source["id"],
         "captured source identity mismatch")
    need(source["reason"] == "source" and source["status"] == "published" and
         reading["status"] == "published", "unpublished verification source")
    if reading["id"] == source["id"]:
        need(reading == source, "conflicting same reading ID")
    else:
        need(reading["reason"] == "cache", "unbound cache referral")
    start = reference(host, capture["start"], "frame_start", capture["id"])
    end = reference(host, capture["end"], "frame_end", capture["id"])
    c0 = reference(host, capture["cdp_start"], "cdp_start", capture["id"])
    c1 = reference(host, capture["cdp_end"], "cdp_end", capture["id"])
    pub0 = reference(host, source["publication"], "publication", source["id"])
    pub1 = reference(host, reading["publication"], "publication", reading["id"])
    read = reference(host, consume["host"], "consume", consume["id"])
    verify = reference(host, action["verify_return"], "verify_return", action["id"])
    need(start["seq"] < c0["seq"] < c1["seq"] < end["seq"] < pub0["seq"] <= pub1["seq"] <
         read["seq"] < verify["seq"], "capture/publication/consume chronology")
    click = reference(page, action["click"], "click")
    effect = reference(page, trace["effect"], "effect")
    callback = reference(page, trace["callback"], "callback")
    need(sum(e["kind"] == "click" for e in page.values()) == 1 and
         sum(e["kind"] == "effect" for e in page.values()) == 1, "nonunique controlled input/effect")
    need(effect["cause"] == click["id"] and effect["outcome"] == "applied" and
         click["target"] == effect["target"] == "A" and before_seq(click, effect),
         "logical effect binding")
    need(callback["effect"] == effect["id"] and before_seq(effect, callback),
         "callback effect binding")
    for key in ("layout", "display"):
        need(integer(effect[key]), "effect revision type")
        same(callback[key], effect[key], "callback revision mismatch")
        same(callback["current_" + key], effect[key], "callback current revision mismatch")
    need(sum(e["kind"] == "callback" and e.get("effect") == effect["id"] for e in page.values()) == 1,
         "duplicate matching callback")
    # Marker evidence is only a synthetic binding to the expected source revision.
    # The actual adapter must independently validate pixel/receiver/source provenance.
    for key in ("layout", "display"):
        same(capture[key], effect[key], "verification pixel revision mismatch")
    return start, end, c0, c1, verify, callback


def bind_host_lifecycle(trace, host, selected_start, run):
    """Close every non-RPC/notification host event, not just selected pointers.

    v1 models one designated consumed verification chain and explicitly registered
    earlier drained acquisitions on its same producer. Earlier unconsumed records
    are retained; unknown extra events cannot disappear into host-order edges.
    Other or terminal acquisition kinds remain unsupported in this synthetic-only
    schema and must not be discarded when a future actual adapter is reviewed.
    """
    cap, source, reading, consume, action = (trace[k] for k in
                                             ("capture", "source", "reading", "consume", "action"))
    owned = {cap[k] for k in ("start", "end", "cdp_start", "cdp_end")}
    owned.update((source["publication"], reading["publication"], consume["host"],
                  action["verify_return"], trace["workers_end"]))
    prior_rows = trace["prior_acquisitions"]
    need(type(prior_rows) is list, "missing prior acquisition manifest")
    prior_by_id = {}
    previous_end = None
    worker = reference(host, trace["workers_end"], "workers_end", run)
    for prior in prior_rows:
        pid = prior["id"]
        need(scoped(pid, run) and pid != cap["id"] and pid not in prior_by_id,
             "unbound/duplicate prior acquisition")
        need(prior["run"] == run and prior["doc"] == trace["doc"], "prior acquisition scope")
        same(prior["origin"], trace["origin"], "prior acquisition origin")
        start = reference(host, prior["start"], "frame_start", pid)
        gate = reference(host, prior["gate"], "stale_gate", pid)
        c0 = reference(host, prior["cdp_start"], "cdp_start", pid)
        c1 = reference(host, prior["cdp_end"], "cdp_end", pid)
        end = reference(host, prior["end"], "frame_end", pid)
        need(start["seq"] < gate["seq"] < c0["seq"] < c1["seq"] < end["seq"] <
             selected_start["seq"], "prior acquisition chronology")
        need(previous_end is None or previous_end["seq"] < start["seq"],
             "overlapping/out-of-order prior acquisitions")
        previous_end = end
        event_ids = {start["id"], gate["id"], c0["id"], c1["id"], end["id"]}
        obs = prior["observation"]
        if obs is None:
            need(prior["disposition"] == "drained_capture_only", "prior acquisition disposition")
        else:
            need(prior["disposition"] == "drained_unconsumed_published" and
                 scoped(obs["id"], run) and obs["run"] == run and obs["capture"] == pid and
                 obs["source"] == obs["id"] and integer(obs["generation"]) and
                 obs["reason"] == "source" and obs["status"] == "published",
                 "prior observation disposition/binding")
            publication = reference(host, obs["publication"], "publication", obs["id"])
            need(end["seq"] < publication["seq"] < worker["seq"], "prior publication chronology")
            event_ids.add(publication["id"])
        need(not (event_ids & owned), "duplicate lifecycle event ownership")
        owned.update(event_ids)
        prior_by_id[pid] = prior

    actual = {k for k, e in host.items() if e["kind"] not in
              ("rpc_send", "rpc_receive", "notification_receive")}
    need(actual == owned, "unbound/duplicate host lifecycle event")
    return prior_by_id


def complete_calls(trace, host, page, augmented, sparse, callback, run):
    calls = trace["calls"]
    need(type(calls) is list and calls, "missing call records")
    expected = EXPECTED_PROBES[trace["phase"]]
    ids, hused, pused, witness_used = set(), set(), set(), set()
    result, probes = {}, []
    for call in calls:
        cid, purpose = call["id"], call["purpose"]
        need(scoped(cid, run) and cid not in ids, "duplicate/unscoped operation ID")
        ids.add(cid)
        need(purpose in ("probe", "schedule_callback", "release_callback", "fence",
                         "drain", "release_notification"), "unknown operation purpose")
        send = reference(host, call["send"], "rpc_send", cid)
        recv = reference(host, call["receive"], "rpc_receive", cid)
        req = reference(page, call["request"], "request", cid)
        rep = reference(page, call["reply"], "reply", cid)
        for e in (send, recv, req, rep):
            need(e.get("purpose") == purpose, "operation purpose/receipt semantics mismatch")
        need(before_seq(send, recv) and before_seq(req, rep), "RPC chronology")
        need(send.get("document") == recv.get("document") == trace["doc"], "RPC receipt document")
        same(send.get("origin"), trace["origin"], "RPC send origin")
        same(recv.get("origin"), trace["origin"], "RPC receive origin")
        need(rep.get("request") == req["id"] and recv.get("reply") == rep["id"],
             "RPC response identity mismatch")
        same(recv.get("reply_seq"), rep["seq"], "RPC response sequence mismatch")
        need(not ({send["id"], recv["id"]} & hused) and not ({req["id"], rep["id"]} & pused),
             "duplicate operation receipt")
        hused.update((send["id"], recv["id"]))
        pused.update((req["id"], rep["id"]))
        wid = call["witness"]
        need(rep.get("witness") == recv.get("witness") == wid, "reply witness mismatch")
        if purpose == "probe":
            w = reference(page, wid, "probe", cid)
            need(call["label"] == w["label"] and type(w["label"]) is str and
                 before_seq(req, w) and before_seq(w, rep), "probe witness semantics")
            need(wid not in witness_used, "duplicate probe")
            witness_used.add(wid)
            probes.append((w, send, recv))
        elif purpose in ("schedule_callback", "release_callback"):
            w = reference(page, wid, "schedule", cid)
            need(before_seq(req, w) and before_seq(w, rep) and before_seq(w, callback) and
                 before_seq(page[callback["effect"]], w) and callback["schedule"] == wid and w["effect"] == callback["effect"] and
                 w["mode"] == purpose, "callback scheduling provenance")
            need(wid not in witness_used, "duplicate schedule")
            witness_used.add(wid)
        elif purpose in ("fence", "drain"):
            w = reference(page, wid, "callback")
            need(wid == callback["id"] and before_seq(w, rep), "completion not witnessed by reply")
        else:
            w = reference(page, wid, "notice_release", cid)
            need(w["callback"] == callback["id"] and before_seq(req, w) and before_seq(w, rep),
                 "notification release provenance")
            need(wid not in witness_used, "duplicate notification release")
            witness_used.add(wid)
        same(rep.get("witness_seq"), w["seq"], "page witness sequence mismatch")
        same(recv.get("witness_seq"), w["seq"], "host witness sequence mismatch")
        augmented.edge(send["id"], req["id"], "rpc_send:" + cid)
        augmented.edge(rep["id"], recv["id"], "rpc_reply:" + cid)
        result.setdefault(purpose, []).append((call, send, recv, w))
    need(hused == {k for k, e in host.items() if e["kind"] in ("rpc_send", "rpc_receive")},
         "unbound host operation record")
    need(pused == {k for k, e in page.items() if e["kind"] in ("request", "reply")},
         "unbound page operation record")
    need(witness_used == {k for k, e in page.items()
                          if e["kind"] in ("probe", "schedule", "notice_release")},
         "unbound page witness")
    need(len(result.get("schedule_callback", [])) + len(result.get("release_callback", [])) == 1,
         "matching schedule not unique")
    need(len(result.get("drain", [])) == 1, "matching final drain not unique")
    if trace["phase"] in ("early", "delivery_held"):
        need(result.get("fence"), "required early fence missing")
    probes.sort(key=lambda x: x[0]["seq"])  # actual page sequence, not host timestamp/ID
    observed = [w["label"] for w, _, _ in probes]
    # Exact predeclared old-style subset is required; additional actual anchors
    # remain in the augmented graph and are reported as deviations, not discarded.
    for label in expected:
        need(observed.count(label) == 1, "fixed sparse probe missing or duplicated")
    need([label for label in observed if label in expected] == list(expected), "fixed probe order")
    for w, send, recv in probes:
        if w["label"] in expected:
            sparse.edge(send["id"], w["id"], "sparse_send:" + w["label"])
            sparse.edge(w["id"], recv["id"], "sparse_reply:" + w["label"])
    return result, observed, probes


def bind_notification(trace, host, page, graph, calls, callback, run):
    notifications = trace["notifications"]
    need(type(notifications) is list and len(notifications) <= 1, "duplicate notification")
    if trace["phase"] != "unanchored":
        need(len(notifications) == 1, "required notification receipt missing")
    page_notices = [e for e in page.values() if e["kind"] == "notification"]
    host_notices = [e for e in host.values() if e["kind"] == "notification_receive"]
    need(len(notifications) == len(page_notices) == len(host_notices), "unbound notification record")
    if not notifications:
        need(not calls.get("release_notification"), "unused notification release")
        return None
    n = notifications[0]
    need(scoped(n["id"], run), "notification identity")
    event = reference(page, n["event"], "notification", n["id"])
    receive = reference(host, n["receive"], "notification_receive", n["id"])
    need(receive.get("document") == trace["doc"], "notification receipt document")
    same(receive.get("origin"), trace["origin"], "notification receipt origin")
    need(receive.get("page_event") == event["id"] and receive.get("callback") == callback["id"],
         "notification receipt identity")
    same(receive.get("page_seq"), event["seq"], "notification receipt sequence")
    need(n["callback"] == event["callback"] == callback["id"] and
         before_seq(callback, event), "notification callback provenance")
    need(n["mode"] == event["mode"] and n["mode"] in ("ordinary", "held"),
         "notification mode")
    release = calls.get("release_notification", [])
    if n["mode"] == "held":
        need(len(release) == 1 and n["release"] == event["release"] == release[0][3]["id"]
             and before_seq(release[0][3], event), "notification latch provenance")
    else:
        need(not release and n["release"] is None and event["release"] is None,
             "unexpected notification latch")
    graph.edge(event["id"], receive["id"], "notification:" + n["id"])
    return n, receive


def qualify_phase(trace, host, calls, probes, notification, start, end, verify, callback_bounds,
                  primary, witnesses, priors):
    phase = trace["phase"]
    deviations = []
    def check(predicate, reason):
        if not predicate:
            deviations.append(reason)
    check(probes == list(EXPECTED_PROBES[phase]), "extra observed probe")
    drain = calls["drain"][0]
    check(before_seq(verify, drain[1]), "final drain before verify return")
    schedule = (calls.get("release_callback") or calls.get("schedule_callback") or [])[0]
    if phase in ("early", "delivery_held"):
        fences = calls.get("fence", [])
        check(len(fences) == 1, "early fence missing or duplicate")
        need(trace["stale_capture"] in priors, "required stale acquisition not manifested")
        prior = priors[trace["stale_capture"]]
        # The prior drain really is a separately registered Frame lifecycle.
        gate = reference(host, prior["gate"], "stale_gate", prior["id"])
        stale = reference(host, prior["end"], "frame_end", prior["id"])
        if len(fences) == 1:
            check(before_seq(fences[0][2], gate) and before_seq(gate, stale) and
                  before_seq(stale, start) and fences[0][2]["at"] < start["at"],
                  "early fence not before actual new source")
        check(primary == "known_before", "early order not established")
        if notification is not None:
            n, receive = notification
            if phase == "delivery_held":
                latch = calls.get("release_notification", [])
                check(n["mode"] == "held" and len(latch) == 1 and
                      before_seq(verify, latch[0][1]) and end["at"] < receive["at"],
                      "notification was not independently held")
            else:
                check(n["mode"] == "ordinary", "unexpected held notification")
    elif phase == "callback_held":
        check(schedule[0]["purpose"] == "release_callback" and before_seq(verify, schedule[1]) and
              end["at"] < schedule[1]["at"] and primary == "known_after",
              "callback release not strictly after original source")
        check(notification is not None and notification[0]["mode"] == "ordinary" and
              not calls.get("release_notification"), "unexpected held post-release notification")
    elif phase == "race":
        check(not calls.get("fence"), "unexpected serialized race fence")
        check(notification is not None and notification[0]["mode"] == "ordinary" and
              not calls.get("release_notification"), "unexpected held race notification")
    else:
        check(notification is None and not calls.get("fence"), "unanchored phase gained an anchor")
        check(schedule[0]["purpose"] == "schedule_callback" and
              before_seq(schedule[2], start), "page-local schedule not before source")
        check(callback_bounds["lower"] is not None and callback_bounds["upper"] is not None and
              callback_bounds["lower"] < start["at"] and end["at"] < callback_bounds["upper"] and
              primary == "valid_unresolved" and all(witnesses.values()),
              "unanchored two-order proof unavailable")
    return deviations


def _audit(trace):
    need(trace["schema"] == SCHEMA and trace["phase"] in PHASES, "synthetic graph schema/phase")
    run, doc, clock = trace["run"], trace["doc"], trace["clock"]
    need(type(run) is str and bool(run) and scoped(doc, run) and scoped(clock, run),
         "run/document/clock identity")
    need(number(trace["origin"]), "page origin")
    host = order_index(trace["host"], run, "host", clock)
    page = order_index(trace["page"], run, "page", doc)
    need(not (host.keys() & page.keys()), "cross-clock event ID collision")
    need(doc != clock, "clock/document identity collision")
    entity_ids = [trace[k]["id"] for k in ("action", "capture", "source", "consume")]
    need(type(trace["prior_acquisitions"]) is list, "missing prior acquisition manifest")
    for prior in trace["prior_acquisitions"]:
        entity_ids.append(prior["id"])
        if prior["observation"] is not None:
            entity_ids.append(prior["observation"]["id"])
    if trace["reading"]["id"] != trace["source"]["id"]:
        entity_ids.append(trace["reading"]["id"])
    operation_ids = [c["id"] for c in trace["calls"]]
    notification_ids = [n["id"] for n in trace["notifications"]]
    all_ids = [*host, *page, *entity_ids, *operation_ids, *notification_ids, doc, clock]
    need(len(all_ids) == len(set(all_ids)), "duplicate global evidence ID")
    need(trace["capture"]["doc"] == doc, "captured document mismatch")
    same(trace["capture"]["origin"], trace["origin"], "captured page origin mismatch")
    need(all(e["kind"] in ("rpc_send", "rpc_receive", "frame_start", "frame_end", "cdp_start",
                          "cdp_end", "publication", "consume", "verify_return", "workers_end",
                          "stale_gate", "notification_receive") for e in host.values()),
         "unknown host event kind")
    need(all(e["kind"] in ("request", "reply", "probe", "click", "effect", "schedule",
                          "callback", "notice_release", "notification", "complete") for e in page.values()),
         "unknown page event kind")
    for e in page.values():
        same(e["origin"], trace["origin"], "page origin mismatch")
    need(trace["complete"] is True and tuple(page.values())[-1]["kind"] == "complete" and
         sum(e["kind"] == "complete" for e in page.values()) == 1, "incomplete page ledger")
    start, end, c0, c1, verify, callback = bind_source(trace, host, page, run)
    priors = bind_host_lifecycle(trace, host, start, run)
    augmented, sparse = Graph(host, page), Graph(host, page)
    calls, observed, probes = complete_calls(trace, host, page, augmented, sparse, callback, run)
    final = next(x for x in probes if x[0]["label"] == "after_owned_workers")
    worker = reference(host, trace["workers_end"], "workers_end", run)
    need(before_seq(verify, worker) and before_seq(worker, final[1]), "worker/probe closure")
    notification = bind_notification(trace, host, page, augmented, calls, callback, run)
    augmented.validate()
    sparse.validate()
    b = augmented.bounds(callback["id"])
    old = sparse.bounds(callback["id"])
    primary = relation(b, start["at"], end["at"])
    old_primary = relation(old, start["at"], end["at"])
    need(old_primary == "valid_unresolved" or old_primary == primary,
         "augmented bound reversed sparse proof")
    witnesses = {"before": None, "after": None}
    if trace["phase"] == "unanchored" and b["lower"] is not None and b["upper"] is not None:
        if b["lower"] < start["at"]:
            value = (Fraction(b["lower"]) + Fraction(start["at"])) / 2
            witnesses["before"] = augmented.assignment(callback["id"], value)
        if end["at"] < b["upper"]:
            value = (Fraction(end["at"]) + Fraction(b["upper"])) / 2
            witnesses["after"] = augmented.assignment(callback["id"], value)
    deviations = qualify_phase(trace, host, calls, observed, notification, start, end, verify,
                               b, primary, witnesses, priors)
    return {"status": primary, "sparse_status": old_primary,
            "cdp_status": relation(b, c0["at"], c1["at"]),
            "notification_delivery": (None if notification is None else
                                      relation({"lower": notification[1]["at"], "upper": notification[1]["at"]},
                                               start["at"], end["at"])),
            "bounds": b, "sparse_bounds": old, "witnesses": witnesses,
            "phase_deviations": deviations, "phase_qualified": not deviations,
            "source_id": trace["capture"]["id"], "callback_id": callback["id"],
            "prior_acquisition_ids": list(priors)}


def audit_synthetic(trace):
    """Audit only explicit synthetic C1b records. Never infer unavailable edges."""
    if trace is None:
        return {"status": "missing", "reason": "no planned row"}
    try:
        return _audit(trace)
    except (ContractError, KeyError, TypeError, IndexError, OverflowError, AttributeError) as exc:
        return {"status": "invalid", "reason": str(exc)}
